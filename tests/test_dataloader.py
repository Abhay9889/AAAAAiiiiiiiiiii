"""Dataloader: shapes, next-token alignment, cross-shard reads, resume."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from minimind.data.cleaning import Document
from minimind.data.dataloader import (
    ResumableRandomSampler,
    TokenBlockDataset,
    make_dataloader,
    validate_manifest,
)
from minimind.data.shards import MANIFEST_NAME, ShardWriter, save_manifest
from minimind.data.tokenizer import MiniTokenizer, train_bpe_fast

CORPUS = [
    "the telescope collects light from distant stars and forms an image of the sky "
    "which astronomers study every night with great care and patience for many years",
    "the history of science is full of careful measurements made over many years by "
    "researchers working in laboratories and observatories around the whole world",
    "a lens bends light and a mirror reflects it toward the eye of the observer so "
    "that distant objects appear closer and brighter than they really are today",
]


@pytest.fixture(scope="module")
def manifest_path(tmp_path_factory):
    """Two train shards of 400 tokens each, plus a small val shard."""
    tmp = tmp_path_factory.mktemp("shards")
    w_train = ShardWriter(tmp, split="train", shard_tokens=400, vocab_size=800,
                          hash_files=False)
    for d in range(8):
        w_train.add(list(range(d * 100, d * 100 + 100)))   # 0..799 contiguous
    train_shards = w_train.close()

    w_val = ShardWriter(tmp, split="val", shard_tokens=1000, vocab_size=800,
                        hash_files=False)
    w_val.add(list(range(100, 250)))
    val_shards = w_val.close()

    save_manifest(tmp / MANIFEST_NAME, {
        "dtype": "uint16", "vocab_size": 800, "shards": train_shards + val_shards,
    })
    return tmp / MANIFEST_NAME


@pytest.fixture(scope="module")
def tokenizer():
    return MiniTokenizer(train_bpe_fast(CORPUS * 40, vocab_size=800, show_progress=False))


def test_dataset_length(manifest_path):
    ds = TokenBlockDataset(manifest_path, split="train", seq_len=64)
    # 800 tokens -> (800 - 1) // 64 = 12 blocks
    assert len(ds) == 12


def test_dataset_shapes_and_alignment(manifest_path):
    ds = TokenBlockDataset(manifest_path, split="train", seq_len=64)
    x, y = ds[0]
    assert x.shape == (64,) and y.shape == (64,)
    assert x.dtype == torch.int64
    assert torch.equal(y[:-1], x[1:])          # y is x shifted by one
    assert x[0].item() == 0                    # starts at token 0


def test_dataset_crosses_shard_boundary(manifest_path):
    """Block 6 starts at 384, inside shard 0 (400 tokens) -> must span both."""
    ds = TokenBlockDataset(manifest_path, split="train", seq_len=64)
    x, _ = ds[6]
    assert x[0].item() == 384
    assert x[39].item() == 423                 # still in shard 0 (ends at 399)
    assert x[16].item() == 400                 # position 400 = start of shard 1
    # raw check against concatenated arrays
    a = np.arange(400)
    b = np.arange(400, 800)
    expected = np.concatenate([a, b])[384 : 384 + 64]
    assert x.numpy().tolist() == expected.tolist()


def test_dataset_index_error(manifest_path):
    ds = TokenBlockDataset(manifest_path, split="train", seq_len=64)
    with pytest.raises(IndexError):
        _ = ds[len(ds)]


def test_val_split_available(manifest_path):
    ds = TokenBlockDataset(manifest_path, split="val", seq_len=32)
    assert len(ds) >= 4
    x, y = ds[0]
    assert x.shape == (32,)


def test_unknown_split_raises(manifest_path):
    with pytest.raises(KeyError, match="not found"):
        TokenBlockDataset(manifest_path, split="test", seq_len=64)


def test_sampler_is_full_permutation():
    s = ResumableRandomSampler(50, seed=7)
    order = list(s)
    assert sorted(order) == list(range(50))


def test_sampler_epoch_reshuffles_but_is_deterministic():
    a = list(ResumableRandomSampler(50, seed=7))
    b = list(ResumableRandomSampler(50, seed=7))
    assert a == b                                   # same seed -> same order
    s = ResumableRandomSampler(50, seed=7)
    first_epoch = list(s)
    second_epoch = list(s)
    assert first_epoch != second_epoch              # epochs differ


def test_sampler_resume_continues_exactly():
    full = list(ResumableRandomSampler(40, seed=11))

    s = ResumableRandomSampler(40, seed=11)
    it = iter(s)
    first = [next(it) for _ in range(15)]
    state = s.state_dict()                          # snapshot mid-epoch

    # "crash" and restore into a fresh sampler
    s2 = ResumableRandomSampler(40, seed=11)
    s2.load_state_dict(state)
    rest = list(s2)

    assert first + rest == full


def test_dataloader_batches(manifest_path):
    loader, sampler, ds = make_dataloader(
        manifest_path, split="train", seq_len=64, batch_size=4, shuffle=True, seed=3
    )
    x, y = next(iter(loader))
    assert x.shape == (4, 64)
    assert y.shape == (4, 64)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert len(ds) == 12


def test_dataloader_no_shuffle_is_sequential(manifest_path):
    loader, sampler, _ = make_dataloader(
        manifest_path, split="train", seq_len=64, batch_size=2, shuffle=False
    )
    assert sampler is None
    x, _ = next(iter(loader))
    assert x[0, 0].item() == 0
    assert x[1, 0].item() == 64


def test_sampler_state_round_trip():
    full = list(ResumableRandomSampler(100, seed=5))     # reference epoch order
    s = ResumableRandomSampler(100, seed=5)
    it = iter(s)
    for _ in range(30):
        next(it)
    state = s.state_dict()
    assert state["position"] == 30
    assert state["epoch"] == 0

    s2 = ResumableRandomSampler(100, seed=5)
    s2.load_state_dict(state)
    assert s2.state_dict() == state
    assert list(s2) == full[30:]


def test_validate_manifest_detects_missing_files(manifest_path):
    manifest = validate_manifest(manifest_path)
    assert manifest["shards"]
    victim = manifest_path.parent / manifest["shards"][0]["name"]
    victim.unlink()
    with pytest.raises(FileNotFoundError, match="re-run the packing stage"):
        validate_manifest(manifest_path)


def test_pack_then_load_roundtrip(tmp_path, tokenizer):
    """Docs -> build_shards -> dataset blocks decode back to readable text."""
    from minimind.data.shards import build_shards

    docs = [
        Document(text=txt * 4, source="wikipedia", quality=0.9) for txt in CORPUS * 20
    ]
    manifest = build_shards(
        docs, tokenizer, tmp_path, val_fraction=0.2, shard_tokens=2000, hash_files=False
    )
    ds = TokenBlockDataset(tmp_path / MANIFEST_NAME, split="train", seq_len=64)
    x, y = ds[0]
    text = tokenizer.decode(x.tolist())
    assert len(text) > 20
    assert manifest["totals"]["train_tokens"] > 0
