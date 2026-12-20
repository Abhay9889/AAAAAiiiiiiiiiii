"""Memory-mapped binary token shards — the packing stage.

Why binary shards
-----------------
Tokenising on the fly in the training loop wastes CPU and makes *resume*
fragile (where was the dataloader?). Instead we tokenise **once**, append
``uint16`` token ids to ``{split}_{index:05d}.bin`` files, record document
boundaries in a companion ``.idx``, and describe everything in
``manifest.json``. A ``np.memmap`` then gives O(1) random access with no RAM
cost, and the dataloader only has to remember ``(shard, offset)`` to resume.

Train/val split is **deterministic on document content** (sha256), so a
re-run over the same corpus produces the same split and results stay
comparable across sessions.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import time
import typing as T

import numpy as np

log = logging.getLogger(__name__)

__all__ = [
    "assign_split",
    "ShardWriter",
    "ShardReader",
    "load_manifest",
    "save_manifest",
    "build_shards",
    "MANIFEST_NAME",
]

MANIFEST_NAME = "manifest.json"


def assign_split(text: str, val_fraction: float = 0.01) -> str:
    """Deterministic train/val assignment from document content."""
    if val_fraction <= 0:
        return "train"
    h = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 10_000) < int(val_fraction * 10_000) else "train"


def _dtype_for_vocab(vocab_size: int) -> np.dtype:
    if vocab_size <= 65535:
        return np.dtype(np.uint16)
    log.warning("vocab %d > 65535 — shards will use uint32 (2x disk)", vocab_size)
    return np.dtype(np.uint32)


def _sha256_file(path: pathlib.Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
class ShardWriter:
    """Append token ids to rotating binary shards.

    Usage::

        w = ShardWriter("data/processed", split="train", shard_tokens=10_000_000)
        w.add(token_ids)          # one document
        shards = w.close()
    """

    def __init__(
        self,
        out_dir: str | pathlib.Path,
        *,
        split: str,
        shard_tokens: int = 100_000_000,
        vocab_size: int = 32000,
        hash_files: bool = True,
    ) -> None:
        self.out_dir = pathlib.Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.shard_tokens = shard_tokens
        self.dtype = _dtype_for_vocab(vocab_size)
        self.hash_files = hash_files

        self._index = 0
        self._fh: T.IO[bytes] | None = None
        self._idx_fh: T.IO[bytes] | None = None
        self._tokens_in_shard = 0
        self._docs_in_shard = 0
        self._offset_in_shard = 0
        self._total_tokens = 0
        self._total_docs = 0
        self.shards: list[dict] = []

    # -- internals -------------------------------------------------------- #
    @property
    def current_path(self) -> pathlib.Path:
        return self.out_dir / f"{self.split}_{self._index:05d}.bin"

    @property
    def tokens_written(self) -> int:
        return self._total_tokens

    @property
    def docs_written(self) -> int:
        return self._total_docs

    def _open_new(self) -> None:
        self._fh = self.current_path.open("wb")
        self._idx_fh = (self.out_dir / f"{self.split}_{self._index:05d}.idx").open("wb")
        self._tokens_in_shard = 0
        self._docs_in_shard = 0
        self._offset_in_shard = 0

    def _close_current(self) -> None:
        if self._fh is None:
            return
        self._fh.close()
        self._idx_fh.close()  # type: ignore[union-attr]
        bin_path = self.current_path
        idx_path = bin_path.with_suffix(".idx")
        entry = {
            "name": bin_path.name,
            "idx_name": idx_path.name,
            "split": self.split,
            "tokens": self._tokens_in_shard,
            "docs": self._docs_in_shard,
            "dtype": self.dtype.name,
        }
        if self.hash_files and self._tokens_in_shard:
            entry["sha256"] = _sha256_file(bin_path)
        self.shards.append(entry)
        log.info(
            "wrote shard %s (%d tokens, %d docs)", entry["name"], entry["tokens"], entry["docs"]
        )
        self._index += 1
        self._fh = None
        self._idx_fh = None

    # -- public ----------------------------------------------------------- #
    def add(self, ids: T.Sequence[int]) -> None:
        """Append one document's token ids (already including bos/eos)."""
        if not ids:
            return
        if self._fh is None:
            self._open_new()
        arr = np.asarray(ids, dtype=self.dtype)
        assert self._fh is not None
        self._fh.write(arr.tobytes())
        self._idx_fh.write(np.uint64(self._offset_in_shard).tobytes())  # type: ignore[union-attr]
        self._offset_in_shard += len(arr)
        self._tokens_in_shard += len(arr)
        self._total_tokens += len(arr)
        self._docs_in_shard += 1
        self._total_docs += 1
        if self._tokens_in_shard >= self.shard_tokens:
            self._close_current()

    def close(self) -> list[dict]:
        """Flush and return the shard entries written by this writer."""
        self._close_current()
        return self.shards


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
class ShardReader:
    """Random access over a split's shards via ``np.memmap`` (no RAM copy)."""

    def __init__(self, manifest_path: str | pathlib.Path) -> None:
        self.manifest_path = pathlib.Path(manifest_path)
        self.manifest = load_manifest(self.manifest_path)
        self.base = self.manifest_path.parent
        self.dtype = np.dtype(self.manifest["dtype"])

        self._by_split: dict[str, list[dict]] = {}
        for entry in self.manifest["shards"]:
            self._by_split.setdefault(entry["split"], []).append(entry)

        self._maps: dict[str, list[np.memmap]] = {}
        self._cumulative: dict[str, np.ndarray] = {}
        for split, entries in self._by_split.items():
            maps, cum, total = [], [], 0
            for e in entries:
                path = self.base / e["name"]
                if not path.exists():
                    raise FileNotFoundError(f"shard missing: {path} (incomplete run?)")
                maps.append(np.memmap(path, dtype=self.dtype, mode="r"))
                total += int(e["tokens"])
                cum.append(total)
            self._maps[split] = maps
            self._cumulative[split] = np.asarray(cum, dtype=np.int64)

    # -- queries ----------------------------------------------------------- #
    def splits(self) -> list[str]:
        return sorted(self._by_split)

    def shards(self, split: str) -> list[dict]:
        return self._by_split.get(split, [])

    def total_tokens(self, split: str) -> int:
        cum = self._cumulative.get(split)
        return 0 if cum is None or len(cum) == 0 else int(cum[-1])

    def total_docs(self, split: str) -> int:
        return sum(int(e["docs"]) for e in self._by_split.get(split, []))

    # -- reads -------------------------------------------------------------- #
    def _locate(self, split: str, offset: int) -> tuple[int, int]:
        cum = self._cumulative[split]
        shard_idx = int(np.searchsorted(cum, offset, side="right"))
        before = 0 if shard_idx == 0 else int(cum[shard_idx - 1])
        return shard_idx, offset - before

    def read(self, split: str, offset: int, length: int) -> np.ndarray:
        """Read ``length`` tokens starting at ``offset``, wrapping within the split.

        Wrapping keeps every training window valid even at the tail of the
        corpus (the alternative — dropping the last partial window — silently
        loses data every epoch).
        """
        if split not in self._cumulative:
            raise KeyError(f"no shards for split {split!r}; have {self.splits()}")
        total = self.total_tokens(split)
        if total <= 0:
            raise ValueError(f"split {split!r} is empty")
        offset %= total

        out = np.empty(length, dtype=self.dtype)
        filled = 0
        maps = self._maps[split]
        guard = 0
        while filled < length:
            guard += 1
            if guard > 2 * len(maps) + 8:  # pragma: no cover - corrupt manifest
                raise RuntimeError(f"read loop failed for split {split!r} (empty shards?)")
            shard_idx, local = self._locate(split, offset)
            arr = maps[shard_idx]
            take = min(length - filled, len(arr) - local)
            if take <= 0:  # zero-length shard: step past it
                offset = (offset + 1) % total
                continue
            out[filled : filled + take] = arr[local : local + take]
            filled += take
            offset = (offset + take) % total
        return out

    def doc_boundaries(self, split: str, shard_index: int = 0) -> np.ndarray:
        """Document start offsets (in tokens) for one shard."""
        entry = self._by_split[split][shard_index]
        idx_path = self.base / entry["idx_name"]
        if not idx_path.exists():
            return np.zeros(0, dtype=np.uint64)
        return np.fromfile(idx_path, dtype=np.uint64)


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def save_manifest(path: str | pathlib.Path, manifest: dict) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=False)
    tmp.replace(path)  # atomic — a crash never leaves a half-written manifest


def load_manifest(path: str | pathlib.Path) -> dict:
    path = pathlib.Path(path)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Convenience: corpus -> shards
# --------------------------------------------------------------------------- #
def build_shards(
    docs: T.Iterable,
    tokenizer,
    out_dir: str | pathlib.Path,
    *,
    val_fraction: float = 0.01,
    shard_tokens: int = 100_000_000,
    min_doc_tokens: int = 16,
    max_docs: int | None = None,
    wrap: bool = True,
    hash_files: bool = True,
) -> dict:
    """Tokenise cleaned documents into train/val binary shards + manifest.

    Each document becomes ``<s> ... </s>`` (when ``wrap=True``) so the model
    learns document boundaries as first-class tokens.
    """
    from .tokenizer import format_pretrain_doc

    out_dir = pathlib.Path(out_dir)
    writers: dict[str, ShardWriter] = {}
    stats = {
        "docs_seen": 0,
        "docs_written": 0,
        "docs_too_short": 0,
        "tokens": {"train": 0, "val": 0},
        "by_source": {},
    }
    docs_meta_path = out_dir / "docs.jsonl"
    # "w" (not "a"): re-running stage_shards must not duplicate metadata rows
    # while manifest.json is overwritten with the new shard set.
    docs_meta = docs_meta_path.open("w", encoding="utf-8")

    def _writer(split: str) -> ShardWriter:
        if split not in writers:
            writers[split] = ShardWriter(
                out_dir, split=split, shard_tokens=shard_tokens,
                vocab_size=tokenizer.vocab_size, hash_files=hash_files,
            )
        return writers[split]

    try:
        for doc in docs:
            stats["docs_seen"] += 1
            text = format_pretrain_doc(doc.text) if wrap else doc.text
            ids = tokenizer.encode(text)
            if len(ids) < min_doc_tokens:
                stats["docs_too_short"] += 1
                continue
            split = assign_split(doc.text, val_fraction)
            _writer(split).add(ids)
            stats["docs_written"] += 1
            stats["by_source"][doc.source] = stats["by_source"].get(doc.source, 0) + 1
            docs_meta.write(
                json.dumps(
                    {
                        "id": doc.sha256[:16],
                        "source": doc.source,
                        "url": doc.url,
                        "title": doc.title,
                        "license": doc.license,
                        "lang": doc.lang,
                        "quality": doc.quality,
                        "tokens": len(ids),
                        "split": split,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if max_docs is not None and stats["docs_written"] >= max_docs:
                break
            if stats["docs_seen"] % 10_000 == 0:
                train_tok = writers["train"].tokens_written if "train" in writers else 0
                val_tok = writers["val"].tokens_written if "val" in writers else 0
                log.info(
                    "packed %d docs (%d written) — train %dM / val %dM tokens",
                    stats["docs_seen"],
                    stats["docs_written"],
                    train_tok // 1_000_000,
                    val_tok // 1_000_000,
                )
    finally:
        docs_meta.close()

    shards: list[dict] = []
    for split, w in writers.items():
        shards.extend(w.close())
        stats["tokens"][split] = w.tokens_written

    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dtype": shards[0]["dtype"] if shards else "uint16",
        "vocab_size": tokenizer.vocab_size,
        "val_fraction": val_fraction,
        "shard_tokens": shard_tokens,
        "stats": stats,
        "shards": shards,
        "totals": {
            "train_tokens": stats["tokens"]["train"],
            "val_tokens": stats["tokens"]["val"],
            "docs": stats["docs_written"],
        },
    }
    save_manifest(out_dir / MANIFEST_NAME, manifest)
    log.info(
        "shards complete: %d docs, %d train tokens, %d val tokens",
        stats["docs_written"],
        stats["tokens"]["train"],
        stats["tokens"]["val"],
    )
    return manifest
