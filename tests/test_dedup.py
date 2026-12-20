"""MinHash / LSH deduplication behaviour."""
from __future__ import annotations

from minimind.data.dedup import MinHashDedup, content_hash, jaccard, minhash_signature, shingles

BASE = (
    "A telescope is an optical instrument that makes distant objects appear closer. "
    "It works by collecting and focusing light or other forms of electromagnetic "
    "radiation. The first practical telescopes were built in the Netherlands around "
    "1608, though the idea of using lenses to see distant things is much older. "
    "Astronomers soon realized that a larger mirror would gather more light, and "
    "they began to build instruments of impressive size. Each improvement in glass "
    "or metal allowed observers to see fainter stars and to map the heavens with "
    "ever greater precision over many long nights of careful measurement."
)


def test_shingles_are_word_ngrams():
    s = shingles("one two three four five six", n=3)
    assert "one two three" in s
    assert "four five six" in s
    assert len(s) == 4


def test_shingles_degrade_for_short_text():
    assert len(shingles("hi there", n=5)) >= 1


def test_identical_text_is_duplicate():
    d = MinHashDedup(threshold=0.8)
    assert d.is_duplicate(BASE) is False      # first insert
    assert d.is_duplicate(BASE) is True       # exact copy
    assert d.n_duplicates == 1
    assert d.duplicate_rate == 0.5


def test_near_duplicate_is_caught():
    d = MinHashDedup(threshold=0.8)
    d.is_duplicate(BASE)
    # a single-word edit keeps Jaccard above the 0.8 threshold
    paraphrase = BASE.replace("impressive size", "remarkable size")
    assert d.is_duplicate(paraphrase) is True


def test_heavily_rewritten_text_is_not_flagged():
    """Below-threshold rewrites must NOT be dropped — threshold is a knob."""
    d = MinHashDedup(threshold=0.8)
    d.is_duplicate(BASE)
    rewritten = BASE.replace("impressive size", "remarkable size").replace(
        "many long nights", "several long nights"
    )
    assert d.is_duplicate(rewritten) is False


def test_unrelated_text_is_kept():
    d = MinHashDedup(threshold=0.8)
    d.is_duplicate(BASE)
    other = (
        "Cooking pasta requires boiling water with salt before adding the dried "
        "noodles. The sauce should simmer gently while the pasta finishes, so that "
        "both parts of the meal are ready at the same moment for serving. Stir the "
        "sauce often and taste it before you add any more salt or pepper to the pan."
    )
    assert d.is_duplicate(other) is False


def test_jaccard_identical_signatures_is_one():
    sig = minhash_signature(shingles(BASE))
    assert jaccard(sig, sig) == 1.0


def test_empty_text_signature_is_stable():
    a = minhash_signature([])
    b = minhash_signature([])
    assert a.shape == b.shape
    assert jaccard(a, b) == 1.0


def test_content_hash_is_deterministic():
    assert content_hash("x") == content_hash("x")
    assert content_hash("x") != content_hash("y")


def test_stats_reported_for_dashboard():
    d = MinHashDedup(threshold=0.8)
    d.is_duplicate(BASE)
    d.is_duplicate(BASE)
    d.is_duplicate(BASE.replace("telescope", "microscope"))
    s = d.stats()
    assert s["seen"] == 3
    assert s["duplicates"] >= 1
    assert 0.0 <= s["duplicate_rate"] <= 1.0
    assert s["threshold"] == 0.8
