"""BPE tokenizer: from-scratch trainer, fast trainer, round trips, special tokens."""
from __future__ import annotations

import itertools
import random

import pytest

from minimind.data.tokenizer import (
    SPECIAL_TOKENS,
    MiniTokenizer,
    format_pretrain_doc,
    load_tokenizer,
    train_bpe_fast,
    train_bpe_from_scratch,
    train_tokenizer,
)

# A small synthetic corpus with enough repeated structure for BPE to learn.
_SENTENCES = [
    "the telescope collects light from distant stars and forms an image of the sky",
    "astronomers built larger mirrors to gather more light from faint objects",
    "the history of science is full of careful measurements made over many years",
    "a lens bends light and a mirror reflects it toward the eye of the observer",
    "the report was written by a team of researchers working in the laboratory",
    "data were collected during the winter and analysed again in the spring",
]
# Richer filler: synthetic words built from syllables give the trainer enough
# distinct word types (and therefore enough distinct byte pairs) to actually
# reach the requested vocabulary size — a 90-word lexicon converges way below it.
_PREFIXES = (
    "tele scope astro photo micro macro data code lens mirror star light wave "
    "meas record report lab winter spring team watch night sky glass metal "
).split()
_SUFFIXES = (
    "ing ed er ion able ist s ment tion al ic en ce ly tion ing".split()
)


def _filler_sentences(n: int = 600) -> list[str]:
    rng = random.Random(1337)
    words = [f"{rng.choice(_PREFIXES)}{rng.choice(_SUFFIXES)}{rng.randint(0, 99)}"
             for _ in range(4000)]
    return [" ".join(rng.choice(words) for _ in range(16)) for _ in range(n)]


CORPUS = _filler_sentences() + [f"{s}. {s}." for s in itertools.islice(itertools.cycle(_SENTENCES), 400)]


@pytest.fixture(scope="module")
def scratch_parts():
    return train_bpe_from_scratch(CORPUS, vocab_size=600)


@pytest.fixture(scope="module")
def scratch_tok(scratch_parts):
    from minimind.data.tokenizer import build_tokenizer

    vocab, merges = scratch_parts
    return MiniTokenizer(build_tokenizer(vocab, merges))


@pytest.fixture(scope="module")
def fast_tok():
    return MiniTokenizer(train_bpe_fast(CORPUS, vocab_size=600, show_progress=False))


# --------------------------------------------------------------------------- #
def test_from_scratch_reaches_requested_vocab(scratch_parts):
    vocab, merges = scratch_parts
    # 17 special tokens + 256 byte symbols + merges == 600
    assert len(vocab) == 600
    assert len(merges) == 600 - len(SPECIAL_TOKENS) - 256


def test_from_scratch_special_tokens_have_low_ids(scratch_parts):
    vocab, _ = scratch_parts
    for tok in ("<s>", "</s>", "<pad>", "<search>", "<|mask|>", "<|assistant|>"):
        assert tok in vocab
        assert vocab[tok] < len(SPECIAL_TOKENS)


def test_from_scratch_deterministic():
    a = train_bpe_from_scratch(CORPUS, vocab_size=400)
    b = train_bpe_from_scratch(CORPUS, vocab_size=400)
    assert a[0] == b[0]
    assert a[1] == b[1]


def test_vocab_too_small_raises():
    with pytest.raises(ValueError, match="too small"):
        train_bpe_from_scratch(CORPUS, vocab_size=100)


def test_encode_decode_roundtrip(scratch_tok):
    text = "the telescope collects light from distant stars"
    ids = scratch_tok.encode(text)
    assert all(isinstance(i, int) for i in ids)
    assert scratch_tok.decode(ids) == text


def test_tool_tokens_are_atomic(scratch_tok):
    for token in ("<search>", "</search>", "<ocr>", "<retrieve>", "<citation>"):
        ids = scratch_tok.encode(token)
        assert ids == [scratch_tok.token_to_id(token)], f"{token} was split into {ids}"


def test_roles_are_atomic(scratch_tok):
    for token in ("<|user|>", "<|assistant|>", "<|system|>"):
        assert scratch_tok.encode(token) == [scratch_tok.token_to_id(token)]


def test_bos_eos_wrapping(scratch_tok):
    ids = scratch_tok.encode("hello", add_bos=True, add_eos=True)
    assert ids[0] == scratch_tok.bos_id
    assert ids[-1] == scratch_tok.eos_id


def test_format_pretrain_doc_wraps_with_specials(scratch_tok):
    text = format_pretrain_doc("some document text")
    ids = scratch_tok.encode(text)
    assert ids[0] == scratch_tok.bos_id
    assert ids[-1] == scratch_tok.eos_id


def test_fast_trainer_produces_usable_tokenizer(fast_tok):
    assert 400 <= fast_tok.vocab_size <= 600
    text = "the history of science is full of careful measurements"
    assert fast_tok.decode(fast_tok.encode(text)) == text


def test_fertility_is_reasonable(fast_tok):
    text = " ".join(_SENTENCES[:3])
    fertility = fast_tok.fertility(text)
    # tiny test vocab, so allow a generous ceiling; production 32k targets < 1.4
    assert 0.5 < fertility < 4.0


def test_save_load_roundtrip(tmp_path, scratch_tok):
    path = scratch_tok.save(tmp_path / "tok.json")
    reloaded = load_tokenizer(path)
    text = "the telescope collects light"
    assert reloaded.encode(text) == scratch_tok.encode(text)
    assert reloaded.decode(reloaded.encode(text)) == text
    # special tokens must still be atomic after reload
    assert reloaded.encode("<search>") == [reloaded.token_to_id("<search>")]


def test_train_tokenizer_dispatch(tmp_path):
    tok = train_tokenizer(CORPUS, vocab_size=500, fast=True, save_path=tmp_path / "t.json")
    assert (tmp_path / "t.json").exists()
    assert tok.vocab_size >= 400


def test_empty_corpus_raises():
    with pytest.raises(ValueError, match="no text"):
        train_bpe_from_scratch([], vocab_size=500)


def test_underscores_are_not_dropped(scratch_tok):
    """GPT-2's 'symbol' regex must include `_` (snake_case / code identifiers)."""
    from minimind.data.tokenizer import _PRETOKEN_RE

    pieces = _PRETOKEN_RE.findall("snake_case and camelCase")
    assert any("_" in p for p in pieces)
    text = "snake_case and camelCase"
    assert scratch_tok.decode(scratch_tok.encode(text)) == text
