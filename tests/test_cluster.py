"""Unsupervised module: contrastive encoder, augmentations, clustering."""
from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from minimind.config import Config
from minimind.data.cleaning import Document
from minimind.data.cluster import (
    ContrastiveEncoder,
    augment,
    cluster_embeddings,
    cluster_summary,
    embed_documents,
    load_encoder,
    save_clusters,
    save_encoder,
    train_contrastive,
)
from minimind.data.tokenizer import MiniTokenizer, train_bpe_fast

TOPIC_A = (
    "The telescope collects light from distant stars and forms an image of the night "
    "sky which astronomers study with great care and patience. Larger mirrors gather "
    "more light and reveal faint objects that smaller instruments cannot resolve at "
    "all during a long observation run. Every measurement is recorded in a notebook "
    "and checked again against the readings taken by another observer nearby."
)
TOPIC_B = (
    "The recipe calls for flour, butter, sugar and a little salt mixed together in a "
    "bowl until the dough becomes smooth and easy to roll out on the table. Bake the "
    "pastry in a warm oven for twenty minutes and let it cool before adding the fruit "
    "filling. Serve the pie with cream if you like, and keep the leftovers in a box "
    "on the counter for the next day when everybody is hungry again."
)

DOCS = [
    Document(text=(TOPIC_A if i % 2 == 0 else TOPIC_B) + f" variant number {i}.",
             source="test", quality=0.9)
    for i in range(16)
]


@pytest.fixture(scope="module")
def tokenizer():
    corpus = [TOPIC_A, TOPIC_B] * 40
    return MiniTokenizer(train_bpe_fast(corpus, vocab_size=1200, show_progress=False))


@pytest.fixture(scope="module")
def cfg():
    c = Config()
    c.data.cluster.epochs = 1
    c.data.cluster.batch_size = 8
    c.data.cluster.dim = 64
    c.data.cluster.k = 3
    return c


def test_augment_produces_different_view():
    rng = random.Random(0)
    out = augment(TOPIC_A, rng)
    assert isinstance(out, str)
    assert out.strip()
    assert out != TOPIC_A or len(TOPIC_A.split()) < 20


def test_augment_short_text_is_untouched():
    assert augment("short text", random.Random(0)) == "short text"


def test_encoder_output_is_normalised():
    model = ContrastiveEncoder(1200, d_model=64, n_layers=1, n_heads=4,
                               ffn_hidden=128, proj_dim=32, pad_id=0)
    ids = torch.randint(0, 1200, (4, 10))
    z = model(ids)
    assert z.shape == (4, 32)
    norms = z.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_encoder_respects_padding_mask():
    model = ContrastiveEncoder(1200, d_model=64, n_layers=1, n_heads=4,
                               ffn_hidden=128, proj_dim=32, pad_id=0)
    ids = torch.randint(0, 1200, (2, 8))
    mask = torch.ones(2, 8, dtype=torch.long)
    mask[0, 5:] = 0
    z_masked = model(ids, mask)
    ids2 = ids.clone()
    ids2[0, 5:] = 0
    z_padded = model(ids2, mask)
    # padding content must not change the pooled vector
    assert torch.allclose(z_masked, z_padded, atol=1e-4)


def test_train_contrastive_runs(cfg, tokenizer):
    model, history = train_contrastive(DOCS, tokenizer, cfg, device="cpu")
    assert len(history) == cfg.data.cluster.epochs
    assert np.isfinite(history[-1]["loss"])
    assert -1.0 <= history[-1]["positives_cosine"] <= 1.0


def test_embed_and_cluster(cfg, tokenizer):
    model, _ = train_contrastive(DOCS, tokenizer, cfg, device="cpu")
    vectors = embed_documents(model, DOCS, tokenizer, batch_size=8)
    assert vectors.shape == (16, cfg.data.cluster.dim)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)

    labels = cluster_embeddings(vectors, cfg.data.cluster.k, seed=0)
    assert labels.shape == (16,)
    assert 2 <= len(set(labels.tolist())) <= cfg.data.cluster.k


def test_cluster_summary_and_files(cfg, tokenizer, tmp_path):
    model, _ = train_contrastive(DOCS, tokenizer, cfg, device="cpu")
    vectors = embed_documents(model, DOCS, tokenizer, batch_size=8)
    labels = cluster_embeddings(vectors, 3, seed=0)

    jsonl, summary_path = save_clusters(tmp_path, labels, DOCS, vectors)
    assert jsonl.exists() and summary_path.exists()
    assert (tmp_path / "embeddings.npy").exists()

    rows = [line for line in jsonl.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == len(DOCS)
    assert '"cluster"' in rows[0]

    summary = cluster_summary(labels, DOCS)
    assert summary
    total = sum(v["size"] for v in summary.values())
    assert total == len(DOCS)


def test_encoder_save_load_roundtrip(cfg, tokenizer, tmp_path):
    model, _ = train_contrastive(DOCS, tokenizer, cfg, device="cpu")
    path = tmp_path / "enc.pt"
    save_encoder(model, path)
    reloaded = load_encoder(path)
    ids = torch.randint(0, tokenizer.vocab_size, (2, 6))
    with torch.no_grad():
        a, b = model(ids), reloaded(ids)
    assert torch.allclose(a, b, atol=1e-5)


def test_contrastive_needs_enough_docs(cfg, tokenizer):
    with pytest.raises(ValueError, match=">= 8 documents"):
        train_contrastive(DOCS[:3], tokenizer, cfg, device="cpu")
