"""Binary shard packing: writer, reader, wrapping, manifest, build_shards."""
from __future__ import annotations

import numpy as np
import pytest

from minimind.data.cleaning import Document
from minimind.data.shards import (
    MANIFEST_NAME,
    ShardReader,
    ShardWriter,
    assign_split,
    build_shards,
    load_manifest,
)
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
def tokenizer():
    texts = CORPUS * 60
    return MiniTokenizer(train_bpe_fast(texts, vocab_size=800, show_progress=False))


def test_assign_split_is_deterministic():
    assert assign_split("hello", 0.5) == assign_split("hello", 0.5)


def test_assign_split_zero_fraction_always_train():
    assert assign_split("anything", 0.0) == "train"


def test_assign_split_splits_sometimes():
    results = {assign_split(f"doc {i}", 0.5) for i in range(200)}
    assert results == {"train", "val"}


def test_writer_produces_shards_and_manifest(tmp_path):
    w = ShardWriter(tmp_path, split="train", shard_tokens=1000, vocab_size=800, hash_files=False)
    for d in range(50):
        w.add(list(range(d, d + 60)))
    shards = w.close()
    assert len(shards) >= 3                      # 50 * 60 = 3000 tokens / 1000
    total = sum(s["tokens"] for s in shards)
    assert total == 50 * 60
    assert sum(s["docs"] for s in shards) == 50
    for s in shards:
        assert (tmp_path / s["name"]).exists()
        assert (tmp_path / s["idx_name"]).exists()


def test_reader_reads_exact_values(tmp_path):
    w = ShardWriter(tmp_path, split="train", shard_tokens=500, vocab_size=800, hash_files=False)
    for d in range(10):
        w.add(list(range(d * 100, d * 100 + 100)))   # 0..999 contiguous
    shards = w.close()
    assert len(shards) >= 2

    # minimal manifest for the reader
    from minimind.data.shards import save_manifest

    save_manifest(tmp_path / MANIFEST_NAME, {
        "dtype": "uint16", "vocab_size": 800, "shards": shards,
    })
    reader = ShardReader(tmp_path / MANIFEST_NAME)
    assert reader.total_tokens("train") == 1000
    assert reader.total_docs("train") == 10

    window = reader.read("train", 0, 10)
    assert window.tolist() == list(range(10))
    # read across a shard boundary
    boundary = shards[0]["tokens"] - 3
    window = reader.read("train", boundary, 6)
    assert window.tolist() == list(range(boundary, boundary + 6))


def test_reader_wraps_at_end(tmp_path):
    w = ShardWriter(tmp_path, split="train", shard_tokens=10_000, vocab_size=800,
                    hash_files=False)
    w.add(list(range(500)))
    w.close()
    from minimind.data.shards import save_manifest

    save_manifest(tmp_path / MANIFEST_NAME, {
        "dtype": "uint16", "vocab_size": 800, "shards": w.shards,
    })
    reader = ShardReader(tmp_path / MANIFEST_NAME)
    window = reader.read("train", 495, 10)
    assert window.tolist() == list(range(495, 500)) + list(range(0, 5))


def test_dtype_is_uint16_for_32k_vocab(tmp_path):
    w = ShardWriter(tmp_path, split="train", shard_tokens=10_000, vocab_size=32000)
    w.add([1, 2, 3])
    w.close()
    assert w.dtype == np.dtype(np.uint16)


def test_build_shards_end_to_end(tmp_path, tokenizer):
    docs = [
        Document(text=f"{txt} variant {i}.", source="wikipedia", url="u", title="t",
                 license="CC", quality=0.9)
        for i, txt in enumerate(CORPUS * 30)      # distinct texts -> both splits
    ]
    manifest = build_shards(
        docs, tokenizer, tmp_path, val_fraction=0.5, shard_tokens=5000, hash_files=False
    )
    assert manifest["totals"]["docs"] == len(docs)
    assert manifest["totals"]["train_tokens"] > 0
    assert manifest["totals"]["val_tokens"] > 0
    assert (tmp_path / MANIFEST_NAME).exists()
    assert (tmp_path / "docs.jsonl").exists()

    reader = ShardReader(tmp_path / MANIFEST_NAME)
    assert reader.total_tokens("train") + reader.total_tokens("val") == sum(
        s["tokens"] for s in manifest["shards"]
    )


def test_build_shards_skips_tiny_docs(tmp_path, tokenizer):
    docs = [Document(text="hi", source="x") for _ in range(5)]
    manifest = build_shards(docs, tokenizer, tmp_path, val_fraction=0.0,
                            min_doc_tokens=16, hash_files=False)
    assert manifest["stats"]["docs_written"] == 0
    assert manifest["totals"]["docs"] == 0


def test_build_shards_rerun_does_not_duplicate_docs_metadata(tmp_path, tokenizer):
    docs = [Document(text=f"{t} variant {i}", source="x") for i, t in enumerate(CORPUS * 5)]
    kwargs = dict(val_fraction=0.2, shard_tokens=2000, hash_files=False)
    build_shards(docs, tokenizer, tmp_path, **kwargs)
    first = (tmp_path / "docs.jsonl").read_text(encoding="utf-8").splitlines()
    build_shards(docs, tokenizer, tmp_path, **kwargs)
    second = (tmp_path / "docs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(first) == len(second) == len(docs)


def test_missing_shard_raises_helpful_error(tmp_path, tokenizer):
    docs = [Document(text=CORPUS[0] * 3, source="x") for _ in range(5)]
    manifest = build_shards(docs, tokenizer, tmp_path, val_fraction=0.0,
                            shard_tokens=10_000, hash_files=False)
    # delete a shard file to simulate an interrupted run
    victim = tmp_path / manifest["shards"][0]["name"]
    victim.unlink()
    with pytest.raises(FileNotFoundError, match="incomplete run"):
        ShardReader(tmp_path / MANIFEST_NAME)
