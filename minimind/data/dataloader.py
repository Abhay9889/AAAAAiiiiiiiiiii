"""Resume-capable token dataloader over memory-mapped shards.

Design
------
The dataset is **index based**: block ``i`` is always the window starting at
token ``i * seq_len`` of the split. That makes

* ``__getitem__`` deterministic and parallel-worker safe (no shared state),
* resume trivial: remember ``(epoch, sampler position)`` and you get bit-exact
  continuation — no need to replay the dataloader,
* shuffling a pure function of ``(seed, epoch)`` so re-running an epoch gives
  the same order (reproducible debugging) while epochs differ from each other.

Each item is ``(x, y)`` with ``y[t] == x[t+1]`` — the standard next-token
supervision — drawn from a *continuous* token stream that includes the
``<s> ... </s>`` document separators.
"""
from __future__ import annotations

import logging
import pathlib
import typing as T

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .shards import ShardReader, load_manifest

log = logging.getLogger(__name__)

__all__ = ["TokenBlockDataset", "ResumableRandomSampler", "make_dataloader", "state_dict"]


class TokenBlockDataset(Dataset):
    """Fixed-length next-token windows over one split of binary shards."""

    def __init__(self, manifest_path: str | pathlib.Path, split: str = "train", seq_len: int = 2048):
        self.reader = ShardReader(manifest_path)
        if split not in self.reader.splits():
            raise KeyError(
                f"split {split!r} not found in {manifest_path}; available: {self.reader.splits()}"
            )
        self.split = split
        self.seq_len = seq_len
        total = self.reader.total_tokens(split)
        if total <= seq_len + 1:
            raise ValueError(
                f"split {split!r} has only {total} tokens — need > seq_len+1 ({seq_len + 1}). "
                "Download more data or lower model.max_seq_len."
            )
        self.n_blocks = (total - 1) // seq_len

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self.n_blocks
        if not 0 <= idx < self.n_blocks:
            raise IndexError(idx)
        offset = idx * self.seq_len
        window = self.reader.read(self.split, offset, self.seq_len + 1)
        ids = torch.from_numpy(np.asarray(window, dtype=np.int64))
        return ids[:-1], ids[1:]


class ResumableRandomSampler(Sampler[int]):
    """Shuffle deterministically per epoch, and be able to resume mid-epoch.

    ``state_dict()`` returns ``{"epoch": e, "position": p, "seed": s}``;
    ``load_state_dict`` rewinds the generator to exactly that point.
    """

    def __init__(self, data_source: T.Sized | int, *, seed: int = 1337) -> None:
        self.n = len(data_source) if not isinstance(data_source, int) else data_source
        self.seed = seed
        self.epoch = 0
        self.position = 0
        self._order: np.ndarray | None = None

    # -- internals -------------------------------------------------------- #
    def _build_order(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng((self.seed, epoch))
        return rng.permutation(self.n)

    @property
    def order(self) -> np.ndarray:
        if self._order is None:
            self._order = self._build_order(self.epoch)
        return self._order

    # -- iteration -------------------------------------------------------- #
    def __iter__(self) -> T.Iterator[int]:
        order = self.order
        start = self.position
        for i in range(start, self.n):
            self.position = i + 1
            yield int(order[i])
        # epoch finished: roll over so the next iteration reshuffles
        self.epoch += 1
        self.position = 0
        self._order = None

    def __len__(self) -> int:
        return max(self.n - self.position, 0)

    # -- persistence ------------------------------------------------------- #
    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "position": self.position, "seed": self.seed}

    def load_state_dict(self, state: dict) -> None:
        self.epoch = int(state.get("epoch", 0))
        self.position = int(state.get("position", 0))
        self.seed = int(state.get("seed", self.seed))
        self._order = None  # rebuilt lazily from (seed, epoch) => deterministic


def make_dataloader(
    manifest_path: str | pathlib.Path,
    *,
    split: str = "train",
    seq_len: int = 2048,
    batch_size: int = 16,
    shuffle: bool = True,
    seed: int = 1337,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = True,
    persistent_workers: bool = False,
) -> tuple[DataLoader, ResumableRandomSampler, TokenBlockDataset]:
    """Build ``(dataloader, sampler, dataset)`` with resume bookkeeping.

    ``num_workers=0`` is the safe default on Colab: worker processes each need
    their own memmap handles and resume state, which is only worth it when the
    tokenizer (not the IO) is the bottleneck.
    """
    dataset = TokenBlockDataset(manifest_path, split=split, seq_len=seq_len)
    sampler: ResumableRandomSampler | None = None
    if shuffle:
        sampler = ResumableRandomSampler(len(dataset), seed=seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=persistent_workers and num_workers > 0,
    )
    log.info(
        "dataloader[%s]: %d blocks x %d tokens (%.1fM tokens/epoch), batch %d",
        split,
        len(dataset),
        seq_len,
        len(dataset) * seq_len / 1e6,
        batch_size,
    )
    return loader, sampler, dataset


def state_dict(sampler: ResumableRandomSampler | None) -> dict:
    """Tiny helper so training code can checkpoint sampler position uniformly."""
    return sampler.state_dict() if sampler is not None else {}


def validate_manifest(manifest_path: str | pathlib.Path) -> dict:
    """Sanity-check shards exist and match the manifest (cheap pre-flight)."""
    path = pathlib.Path(manifest_path)
    manifest = load_manifest(path)
    missing = [s["name"] for s in manifest["shards"] if not (path.parent / s["name"]).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} shard file(s) missing (first: {missing[0]}) — "
            "the previous run was interrupted; re-run the packing stage"
        )
    return manifest
