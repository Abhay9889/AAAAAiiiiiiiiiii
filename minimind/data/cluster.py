"""Unsupervised module: self-trained contrastive document encoder + clustering.

What it is for
--------------
Phase 1's "unsupervised" stage gives the system a *map of its own corpus*:

1. a **contrastive encoder** trained from scratch on your documents (no
   pretrained weights) learns vectors where two augmented views of the same
   document land close together and unrelated documents land apart;
2. **k-means** over those vectors partitions the corpus into topic clusters;
3. clusters + quality scores are written to ``clusters.jsonl`` so the
   dashboard can inspect, toggle and exclude them before training.

The encoder is deliberately tiny (~1–3M params) and bidirectional — it is a
*retrieval/embedding* model, not the LLM. Phase 6 reuses it for RAG.
"""
from __future__ import annotations

import json
import logging
import pathlib
import random
import typing as T

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

__all__ = [
    "ContrastiveEncoder",
    "augment",
    "train_contrastive",
    "embed_documents",
    "cluster_embeddings",
    "cluster_summary",
    "save_clusters",
    "load_encoder",
]


# --------------------------------------------------------------------------- #
# Augmentations — all rule-based, no LLM involved
# --------------------------------------------------------------------------- #
def _sentences(text: str) -> list[str]:
    parts = [p.strip() for p in text.replace("\n", " ").split(". ") if p.strip()]
    return parts if len(parts) >= 2 else [text]


def augment(text: str, rng: random.Random) -> str:
    """Create a second view of ``text`` using one of four cheap perturbations.

    Positive pairs must differ *enough* that the model can't win by copying
    tokens, but not so much that the topic changes.
    """
    words = text.split()
    if len(words) < 20:
        return text
    op = rng.choice(("truncate", "word_dropout", "mask", "shuffle"))

    if op == "truncate":                     # keep a random contiguous span
        lo = int(len(words) * 0.6)
        hi = int(len(words) * 0.9)
        span = rng.randint(lo, hi)
        start = rng.randint(0, len(words) - span)
        return " ".join(words[start : start + span])

    if op == "word_dropout":                 # drop 10% of words
        keep = [w for w in words if rng.random() > 0.10]
        return " ".join(keep) if keep else text

    if op == "mask":                         # replace 15% of words with <|mask|>
        out = ["<|mask|>" if rng.random() < 0.15 else w for w in words]
        return " ".join(out)

    # shuffle: permute sentence order (topic preserved, surface broken)
    sents = _sentences(text)
    if len(sents) >= 3:
        rng.shuffle(sents)
        return ". ".join(sents)
    return text


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class EncoderBlock(nn.Module):
    """Pre-norm bidirectional block using SDPA (no causal mask)."""

    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden),
            nn.GELU(),
            nn.Linear(ffn_hidden, d_model),
        )
        self.dropout = nn.Dropout(dropout)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None) -> torch.Tensor:
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)

        def reshape(t: torch.Tensor) -> torch.Tensor:
            b, s, _ = t.shape
            return t.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)

        # SDPA has no key_padding_mask argument (that belongs to
        # nn.MultiheadAttention) — convert to a broadcastable additive mask
        # of shape (B, 1, 1, S): -inf at padded key positions.
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = torch.zeros(
                x.shape[0], 1, 1, x.shape[1], dtype=x.dtype, device=x.device
            ).masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
            all_padded = key_padding_mask.all(dim=1)
            if all_padded.any():            # avoid an all -inf row -> NaN
                attn_mask[all_padded, ..., 0] = 0.0

        attn = F.scaled_dot_product_attention(
            reshape(q), reshape(k), reshape(v), attn_mask=attn_mask
        )
        b, _, s, _ = attn.shape
        x = x + self.dropout(self.proj(attn.transpose(1, 2).reshape(b, s, -1)))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


class ContrastiveEncoder(nn.Module):
    """Small transformer encoder -> L2-normalised projection."""

    def __init__(
        self,
        vocab_size: int,
        *,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        ffn_hidden: int = 512,
        max_len: int = 512,
        proj_dim: int = 128,
        pad_id: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.cfg = dict(
            vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            ffn_hidden=ffn_hidden, max_len=max_len, proj_dim=proj_dim, pad_id=pad_id,
            dropout=dropout,
        )
        self.pad_id = pad_id
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            EncoderBlock(d_model, n_heads, ffn_hidden, dropout) for _ in range(n_layers)
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, proj_dim)
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, s = input_ids.shape
        if s > self.max_len:
            input_ids = input_ids[:, : self.max_len]
            attention_mask = None if attention_mask is None else attention_mask[:, : self.max_len]
            s = self.max_len
        pos = torch.arange(s, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)

        key_padding = None
        if attention_mask is not None:
            key_padding = attention_mask == 0        # True where padded
        for blk in self.blocks:
            x = blk(x, key_padding)
        x = self.ln_f(x)

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(x.dtype)
            pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = x.mean(dim=1)
        return F.normalize(self.head(pooled), dim=-1)


# --------------------------------------------------------------------------- #
# Training (InfoNCE with in-batch negatives)
# --------------------------------------------------------------------------- #
def _encode_batch(
    tokenizer,
    texts: list[str],
    max_len: int,
    pad_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenise + pad a batch, returning ``(ids, attention_mask)``.

    Padding must use the tokenizer's ``<pad>`` id — not 0 — otherwise padded
    positions get a real token id and the encoder pools over garbage.
    """
    if pad_id is None:
        pad_id = tokenizer.token_to_id("<pad>") or 0
    ids = [tokenizer.encode(t)[:max_len] for t in texts]
    max_n = max(len(i) for i in ids)
    batch = torch.full((len(ids), max_n), pad_id, dtype=torch.long)
    mask = torch.zeros(len(ids), max_n, dtype=torch.long)
    for i, seq in enumerate(ids):
        if seq:
            batch[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
    return batch, mask


def train_contrastive(
    docs: T.Iterable,
    tokenizer,
    cfg,
    *,
    device: str | torch.device | None = None,
    log_fn: T.Callable[[dict], None] | None = None,
) -> tuple[ContrastiveEncoder, list[dict]]:
    """Train the encoder with two augmented views per document (InfoNCE).

    Returns ``(model, history)`` where ``history`` holds per-epoch
    ``{"epoch", "loss", "positives_cosine", "docs"}`` for TensorBoard.
    """
    ccfg = cfg.data.cluster
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(cfg.project.seed)

    texts = [d.text for d in docs]
    if len(texts) < 8:
        raise ValueError(f"need >= 8 documents to train the contrastive encoder, got {len(texts)}")
    log.info("contrastive encoder: training on %d documents", len(texts))

    model = ContrastiveEncoder(
        tokenizer.vocab_size,
        d_model=ccfg.dim,
        n_layers=2,
        n_heads=4,
        ffn_hidden=ccfg.dim * 4,
        max_len=512,
        proj_dim=ccfg.dim,
        pad_id=tokenizer.token_to_id("<pad>") or 0,
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    temperature = ccfg.temperature
    batch_size = max(2, min(ccfg.batch_size, len(texts)))
    pad_id = tokenizer.token_to_id("<pad>") or 0
    history: list[dict] = []

    for epoch in range(ccfg.epochs):
        rng.shuffle(texts)
        model.train()
        epoch_loss, epoch_cos, n_batches = 0.0, 0.0, 0
        for start in range(0, len(texts), batch_size):  # include the last partial batch
            chunk = texts[start : start + batch_size]
            view_a = [t for t in chunk]
            view_b = [augment(t, rng) for t in chunk]

            ids_a, mask_a = _encode_batch(tokenizer, view_a, 512, pad_id)
            ids_b, mask_b = _encode_batch(tokenizer, view_b, 512, pad_id)
            ids_a, mask_a = ids_a.to(device), mask_a.to(device)
            ids_b, mask_b = ids_b.to(device), mask_b.to(device)

            z1 = model(ids_a, mask_a)
            z2 = model(ids_b, mask_b)
            logits = z1 @ z2.T / temperature              # (B, B)
            labels = torch.arange(len(chunk), device=device)
            loss_a = F.cross_entropy(logits, labels)
            loss_b = F.cross_entropy(logits.T, labels)    # symmetric
            loss = 0.5 * (loss_a + loss_b)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            with torch.no_grad():
                pos_cos = (z1 * z2).sum(dim=1).mean().item()
            epoch_loss += loss.item()
            epoch_cos += pos_cos
            n_batches += 1

        entry = {
            "epoch": epoch,
            "loss": round(epoch_loss / max(n_batches, 1), 4),
            "positives_cosine": round(epoch_cos / max(n_batches, 1), 4),
            "docs": len(texts),
        }
        history.append(entry)
        log.info("contrastive epoch %d: %s", epoch, entry)
        if log_fn:
            log_fn(entry)

    model.eval()
    return model, history


# --------------------------------------------------------------------------- #
# Embedding + clustering
# --------------------------------------------------------------------------- #
@torch.no_grad()
def embed_documents(
    model: ContrastiveEncoder,
    docs: T.Sequence,
    tokenizer,
    *,
    batch_size: int = 64,
    device: str | torch.device | None = None,
    max_len: int = 512,
) -> np.ndarray:
    """Encode documents to an ``(N, proj_dim)`` L2-normalised matrix."""
    device = device or model.device
    model.eval()
    out: list[np.ndarray] = []
    texts = [d.text for d in docs]
    pad_id = tokenizer.token_to_id("<pad>") or 0
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        ids, mask = _encode_batch(tokenizer, chunk, max_len, pad_id)
        z = model(ids.to(device), mask.to(device))
        out.append(z.cpu().numpy())
    if not out:
        return np.zeros((0, model.cfg["proj_dim"]), dtype=np.float32)
    return np.concatenate(out, axis=0).astype(np.float32)


def cluster_embeddings(
    vectors: np.ndarray, k: int = 64, *, seed: int = 1337, niter: int = 25
) -> np.ndarray:
    """k-means over L2-normalised embeddings (faiss, with a torch fallback)."""
    if len(vectors) < 2:
        return np.zeros(len(vectors), dtype=np.int64)
    k = max(1, min(k, len(vectors)))
    try:
        import faiss  # type: ignore

        km = faiss.Kmeans(vectors.shape[1], k, niter=niter, seed=seed, verbose=False)
        km.train(np.ascontiguousarray(vectors))
        _, labels = km.index.search(np.ascontiguousarray(vectors), 1)
        return labels.ravel().astype(np.int64)
    except ImportError:  # pragma: no cover - faiss optional
        log.warning("faiss not installed — using torch k-means (slower)")
        return _torch_kmeans(torch.from_numpy(vectors), k, seed=seed, niter=niter).numpy()


def _torch_kmeans(x: torch.Tensor, k: int, *, seed: int = 1337, niter: int = 25) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(x), generator=g)[:k]
    centroids = x[idx].clone()
    labels = torch.zeros(len(x), dtype=torch.long)
    for _ in range(niter):
        dist = torch.cdist(x, centroids)          # (N, k)
        labels = dist.argmin(dim=1)
        for c in range(k):
            members = x[labels == c]
            if len(members):
                centroids[c] = members.mean(dim=0)
    return labels


def cluster_summary(
    labels: np.ndarray, docs: T.Sequence, *, max_samples: int = 5
) -> dict:
    """Per-cluster stats for the dashboard: size, sources, quality, examples."""
    summary: dict[str, dict] = {}
    for i, doc in enumerate(docs):
        c = int(labels[i]) if i < len(labels) else -1
        entry = summary.setdefault(
            str(c), {"size": 0, "sources": {}, "quality_sum": 0.0, "samples": []}
        )
        entry["size"] += 1
        entry["sources"][doc.source] = entry["sources"].get(doc.source, 0) + 1
        entry["quality_sum"] += float(getattr(doc, "quality", 0.0))
        if len(entry["samples"]) < max_samples:
            entry["samples"].append({"title": doc.title or doc.url, "quality": doc.quality})
    for entry in summary.values():
        entry["mean_quality"] = round(entry["quality_sum"] / max(entry["size"], 1), 4)
        del entry["quality_sum"]
        entry["sources"] = dict(sorted(entry["sources"].items(), key=lambda kv: -kv[1]))
    return dict(sorted(summary.items(), key=lambda kv: -kv[1]["size"]))


def save_clusters(
    out_dir: str | pathlib.Path,
    labels: np.ndarray,
    docs: T.Sequence,
    vectors: np.ndarray | None = None,
    *,
    summary: dict | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Write ``clusters.jsonl`` (one row per doc) + ``cluster_summary.json``."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / "clusters.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for i, doc in enumerate(docs):
            fh.write(
                json.dumps(
                    {
                        "id": (doc.sha256 or "")[:16],
                        "cluster": int(labels[i]) if i < len(labels) else -1,
                        "source": doc.source,
                        "title": doc.title,
                        "url": doc.url,
                        "quality": doc.quality,
                        "tokens": len(doc.text.split()),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = summary or cluster_summary(labels, docs)
    summary_path = out_dir / "cluster_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump({"n_clusters": int(len(set(labels.tolist()))) if len(labels) else 0,
                   "n_docs": len(docs), "clusters": summary}, fh, indent=2)

    if vectors is not None:
        np.save(out_dir / "embeddings.npy", vectors)
    log.info("wrote %s and %s", jsonl_path.name, summary_path.name)
    return jsonl_path, summary_path


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_encoder(model: ContrastiveEncoder, path: str | pathlib.Path) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": model.cfg}, path)


def load_encoder(path: str | pathlib.Path, map_location: str = "cpu") -> ContrastiveEncoder:
    blob = torch.load(path, map_location=map_location, weights_only=False)
    model = ContrastiveEncoder(**blob["cfg"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model
