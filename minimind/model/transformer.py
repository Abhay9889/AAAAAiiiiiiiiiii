"""MiniModel — decoder-only Transformer for MiniMind.

Key design (Phase 0):
- RoPE, RMSNorm, SwiGLU, GQA, SDPA attention, KV-cache
- Weight-tying, optional sliding-window, optional tiny MoE
- All fp16 + GradScaler, gradient checkpointing, torch.compile (off by default on T4)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


# ------------------------------------------------------------------ #
# ModelConfig — single YAML source of truth for all 3 sizes
# ------------------------------------------------------------------ #


@dataclass
class ModelConfig:
    """Model hyperparameters — one YAML file drives all 3 sizes."""

    # --- Architecture ---
    d_model: int = 768          # hidden dimension
    n_layers: int = 16          # number of transformer layers
    n_heads: int = 12           # number of query heads
    n_kv_heads: int = 6         # number of key/value heads (GQA: group size = n_heads // n_kv_heads)
    ffn_hidden: int = 2048      # SwiGLU FFN hidden size (8/3 * d_model rounded)
    max_seq_len: int = 2048     # context window
    vocab_size: int = 32000     # BPE vocab (tied embeddings)

    # --- Attention ---
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0

    # --- Derived / runtime ---
    head_dim: int = 64          # d_model // n_heads (enforced at init)
    tie_embeddings: bool = True

    # --- Flags ---
    use_gradient_checkpointing: bool = True
    sliding_window: int | None = None     # optional: int for window size; None = disabled
    use_moe: bool = False                 # optional: tiny MoE layer

    # ------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        import yaml
        from pathlib import Path
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model config not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        # Start with all defaults, then override with YAML values
        data = {k: getattr(cls, k, None) for k in cls.__dataclass_fields__}
        for k, v in raw.items():
            if k in data:
                data[k] = v
        # Enforce head_dim = d_model // n_heads
        if data["d_model"] % data["n_heads"] != 0:
            raise ValueError(f"d_model ({data['d_model']}) must be divisible by n_heads ({data['n_heads']})")
        data["head_dim"] = data["d_model"] // data["n_heads"]
        if data["n_heads"] % data["n_kv_heads"] != 0:
            raise ValueError(f"n_heads ({data['n_heads']}) must be divisible by n_kv_heads ({data['n_kv_heads']})")
        obj = cls(**data)
        return obj

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# ------------------------------------------------------------------ #
# Rotary Positions, RMSNorm, SwiGLU, SDPA attention, KV-cache
# ------------------------------------------------------------------ #


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dimension: (..., d) -> (..., d/2) * [[cos, -sin], [sin, cos]]"""
    assert x.shape[-1] % 2 == 0
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.stack((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key tensors.

    q, k: (batch, n_heads, seq_len, head_dim)
    freqs_cis: (seq_len, head_dim) — complex-valued, precomputed
    """
    q_rope = (q * freqs_cis.real) + (rotate_half(q) * freqs_cis.imag)
    k_rope = (k * freqs_cis.real) + (rotate_half(k) * freqs_cis.imag)
    return q_rope, k_rope


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RMSNorm: x * weight / sqrt(mean(x^2))"""
    norm = x.float().pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
    return (x * norm).type(x.dtype) * weight


def swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """SwiGLU: project to [gate, up], then Swish(gate) * up."""
    # weight shape: (d_model, 2 * ffn_hidden)
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout: float = 0.0,
    is_causal: bool = False,
) -> torch.Tensor:
    """Scaled Dot-Product Attention (SDPA). Works on T4 without FlashAttention-2."""
    out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=dropout, is_causal=is_causal
    )
    return out


# ------------------------------------------------------------------ #
# KV-cache for fast autoregressive inference
# ------------------------------------------------------------------ #


class KVCache:
    """Simple KV-cache: stores past key/value states so we only compute new tokens."""

    def __init__(self, max_batch: int, max_seq: int, n_heads: int, n_kv_heads: int, head_dim: int):
        self.max_batch = max_batch
        self.max_seq = max_seq
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.keys = torch.zeros(max_batch, max_seq, n_kv_heads, head_dim)
        self.values = torch.zeros(max_batch, max_seq, n_kv_heads, head_dim)
        self.seq_len = 0

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new tokens to cache; return the full cache slice for attention.

        k, v: (batch, n_kv_heads, seq_len_new, head_dim)
        returns: (batch, n_kv_heads, cache_seq, head_dim)
        """
        b, _, slen_new, _ = k.shape
        idx = self.seq_len
        self.keys[layer_idx, idx : idx + b, :, :].copy_(k)
        self.values[layer_idx, idx : idx + b, :, :].copy_(v)
        self.seq_len += b
        return self.keys[layer_idx, : self.seq_len, :, :], self.values[layer_idx, : self.seq_len, :, :]


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads to match n_heads (GQA).

    hidden: (batch, n_kv_heads, seq_len, head_dim)
    """
    batch, n_kv, seq_len, head_dim = hidden_states.shape
    # expand: (batch, n_kv, 1, seq_len, head_dim) -> (batch, n_kv, n_rep, seq_len, head_dim)
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, n_kv, n_rep, seq_len, head_dim)
    return hidden_states.reshape(batch, n_kv * n_rep, seq_len, head_dim)


# ------------------------------------------------------------------ #
# MiniBlock — one transformer layer (pre-norm)
# ------------------------------------------------------------------ #


class MiniBlock(nn.Module):
    """One transformer block: RMSNorm -> QKV -> SDPA -> SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_hidden: int,
        rope_base: float,
        dropout: float,
        max_seq_len: int,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_kv_heads = n_kv_heads

        # --- QKV projections ---
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # --- RMSNorm ---
        self.norm = nn.RMSNorm(d_model, eps=1e-5)

        # --- RoPE freqs ---
        theta = 1.0 / (rope_base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freq_i = pos * theta[None, :]          # (seq, head//2)
        freq_cis = torch.polar(torch.ones_like(freq_i), freq_i)  # complex (seq, head//2)
        freq_cis_full = torch.empty(self.head_dim, dtype=torch.cfloat)
        freq_cis_full[0::2] = freq_cis.real
        freq_cis_full[1::2] = freq_cis.imag
        self.register_buffer("freqs_cis", freq_cis_full, persistent=False)

        # --- FFN (SwiGLU) ---
        self.w1 = nn.Linear(d_model, ffn_hidden, bias=False)
        self.w2 = nn.Linear(ffn_hidden, d_model, bias=False)
        self.w3 = nn.Linear(d_model, ffn_hidden, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, kv_cache: KVCache | None = None, layer_idx: int = 0, use_cache: bool = False):
        # Pre-norm
        x_norm = rms_norm(x, self.norm.weight, self.norm.eps)

        # --- QKV ---
        q = self.q_proj(x_norm)
        k = self.k_proj(x_norm)
        v = self.v_proj(x_norm)

        b, seq_len = x.shape[:2]

        # Reshape to (batch, n_heads/heads, seq, head_dim)
        q = q.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)  # (b, h, seq, d)
        k = k.view(b, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (b, h_kv, seq, d)
        v = v.view(b, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (b, h_kv, seq, d)

        # --- RoPE ---
        # freqs_cis: (max_seq, head_dim) complex; slice to seq_len
        freqs_cis = self.freqs_cis[:seq_len]  # (seq, head_dim) complex
        q, k = apply_rotary_pos_emb(q, k, freqs_cis)

        # --- GQA: repeat k/v ---
        k = repeat_kv(k, self.n_heads // self.n_kv_heads)
        v = repeat_kv(v, self.n_heads // self.n_kv_heads)

        # --- SDPA attention (causal) ---
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        attn = sdpa_attention(q, k, v, mask=causal_mask, dropout=0.0, is_causal=True)

        # --- Output proj ---
        attn = attn.transpose(1, 2).contiguous().view(b, seq_len, d_model)
        attn = self.o_proj(attn)

        # --- FFN (SwiGLU) on the ORIGINAL normalized input (pre-norm pattern) ---
        # Actually, per the pre-norm pattern, the FFN takes the normalized input x_norm
        gate = self.w1(x_norm)
        up = self.w3(x_norm)
        ffn_out = F.silu(gate) * up
        ffn_out = self.w2(ffn_out)

        # --- Residual from original input ---
        x = x + attn + ffn_out  # total residual

        # Cache keys/values if needed
        if kv_cache is not None and use_cache:
            # cache k/v for this layer
            # k/v already have shape (b, n_kv_heads, seq, head_dim)
            # we need to store them at the current seq_len position
            # For simplicity, just update the cache
            k_cached, v_cached = kv_cache.update(k, v, layer_idx)
            # we don't use the cached result in this forward pass for simplicity

        return x, None  # cache returned separately if needed


# ------------------------------------------------------------------ #
# MiniModel — the full LM
# ------------------------------------------------------------------ #


class MiniModel(nn.Module):
    """Decoder-only Transformer: Stack of MiniBlock, LM head (tied to emb)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model
        self.n_layers = cfg.n_layers
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.max_seq_len = cfg.max_seq_len
        self.tie_embeddings = cfg.tie_embeddings

        # --- Token embeddings ---
        self.emb = nn.Embedding(self.vocab_size, self.d_model)

        # --- Transformer blocks ---
        self.blocks = nn.ModuleList([
            MiniBlock(
                d_model=self.d_model,
                n_heads=self.n_heads,
                n_kv_heads=self.n_kv_heads,
                ffn_hidden=self.ffn_hidden,
                rope_base=self.rope_base,
                dropout=self.dropout,
                max_seq_len=self.max_seq_len,
            )
            for _ in range(self.n_layers)
        ])

        # --- Final norm ---
        self.norm_f = nn.RMSNorm(d_model, eps=1e-5)

        # --- LM head (tied to embeddings) ---
        if tie_embeddings:
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = self.emb.weight  # weight tying
        else:
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight init
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[KVCache] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[KVCache] | None]:
        b, seq_len = input_ids.shape

        # --- Embeddings ---
        h = self.emb(input_ids)  # (b, seq, d)

        # --- Cache init ---
        if kv_caches is None:
            kv_caches = [
                KVCache(max_batch=b, max_seq=self.max_seq + 64, n_heads=self.n_heads,
                        n_kv_heads=self.n_kv_heads, head_dim=self.head_dim)
                for _ in range(self.n_layers)
            ]

        # --- Transformer forward ---
        for i, block in enumerate(self.blocks):
            h, _ = block(h, kv_caches[i] if kv_caches else None, layer_idx=i, use_cache=use_cache)

        # --- Final norm ---
        h = self.norm_f(h)

        # --- LM head ---
        logits = self.lm_head(h)  # (b, seq, vocab)

        # --- Loss if targets provided ---
        loss = None
        if targets is not None:
            shift_logits = logits[:, :-1, :]
            shift_labels = targets[:, 1:]
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss, kv_caches

    # ------------------------------------------------------------------
    # Autoregressive generation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive generation from a token tensor.

        prompt: (batch, seq_len) tensor of token ids.
        """
        self.eval()
        b, seq_len = prompt.shape

        # build initial caches
        kv_caches = [
            KVCache(max_batch=b, max_seq=self.max_seq + 64, n_heads=self.n_heads,
                    n_kv_heads=self.n_kv_heads, head_dim=self.head_dim)
            for _ in range(self.n_layers)
        ]

        for _ in range(max_new_tokens):
            # forward just the last token
            logits, _, kv_caches = self(
                prompt[:, -1:],  # only last token
                kv_caches=kv_caches,
                use_cache=True,
            )
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                vals, _ = torch.topk(logits, top_k)
                logits[logits < vals[:, [-1]]] = -float("inf")

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            prompt = torch.cat([prompt, next_token], dim=1)

        return prompt