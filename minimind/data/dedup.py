"""MinHash + LSH near-duplicate detection.

Why this shape
--------------
Exact dedup (sha256 of normalised text) catches copy-paste; MinHash catches
*paraphrases and boilerplate variants* — the same Wikipedia paragraph with a
different header, mirrored articles, nav-menu templates. Without it, repeated
text inflates the effective epoch count and the model memorises templates.

Implementation notes
-------------------
* Shingles = word 5-grams (lowercased), capped per document so a 100k-char
  page can't blow up memory.
* Signatures are computed with a **vectorised numpy** universal-hash family
  ``h_i(x) = a_i * x + b_i mod 2^64`` (a_i odd => bijective => valid hash),
  which is ~50x faster than a Python loop over permutations.
* LSH banding (``bands x rows``) proposes candidate pairs; the full-signature
  Jaccard estimate then *verifies* them against ``threshold`` — banding alone
  would report false positives.
"""
from __future__ import annotations

import hashlib
import logging
import re
import typing as T

import numpy as np

log = logging.getLogger(__name__)

__all__ = ["shingles", "minhash_signature", "jaccard", "MinHashDedup", "content_hash"]

_WORD_RE = re.compile(r"\S+")
_MAX_SHINGLES = 50_000          # hard cap per document
_UINT64_MAX = np.iinfo(np.uint64).max


def content_hash(text: str) -> str:
    """Exact-dedup key: sha256 of the normalised text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shingles(text: str, n: int = 5) -> set[str]:
    """Word n-grams of ``text`` (lowercased), capped at ``_MAX_SHINGLES``.

    Short documents degrade gracefully: with fewer than ``n`` words we fall
    back to character 5-grams so they still get a usable fingerprint.
    """
    words = _WORD_RE.findall(text.lower())
    if len(words) >= n:
        out = {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}
    else:
        chars = re.sub(r"\s+", " ", text.lower())
        out = {chars[i : i + n] for i in range(max(len(chars) - n + 1, 1))}
    if len(out) > _MAX_SHINGLES:
        # deterministic subsample so results stay reproducible
        out = set(sorted(out)[:: len(out) // _MAX_SHINGLES + 1])
    return out


def _perm_constants(num_perm: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2**63, size=num_perm, dtype=np.uint64) | np.uint64(1)  # odd => bijective
    b = rng.integers(0, 2**63, size=num_perm, dtype=np.uint64)
    return a, b


def minhash_signature(
    shingle_set: T.Iterable[str],
    *,
    num_perm: int = 128,
    seed: int = 1337,
    _constants: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """MinHash signature (uint64, length ``num_perm``) for a shingle set."""
    if isinstance(shingle_set, (set, frozenset)):
        items = list(shingle_set)
    else:
        items = list(shingle_set)
    if not items:
        return np.full(num_perm, _UINT64_MAX, dtype=np.uint64)

    h = np.fromiter(
        (int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")
         for s in items),
        dtype=np.uint64,
        count=len(items),
    )
    a, b = _constants or _perm_constants(num_perm, seed)
    # uint64 overflow wraps by definition -> modular arithmetic for free
    with np.errstate(over="ignore"):
        candidates = h[:, None] * a[None, :] + b[None, :]
    return candidates.min(axis=0)


def jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Estimated Jaccard similarity from two MinHash signatures."""
    if len(sig_a) != len(sig_b) or len(sig_a) == 0:
        return 0.0
    return float(np.count_nonzero(sig_a == sig_b)) / len(sig_a)


class MinHashDedup:
    """Streaming near-duplicate detector with LSH banding.

    Usage::

        dedup = MinHashDedup(threshold=0.8)
        for doc in docs:
            if dedup.is_duplicate(doc.text):
                stats.duplicates += 1
                continue
            keep(doc)

    ``add`` returns ``True`` when the document is a *new* unique item,
    ``False`` when it duplicates something already stored.
    """

    def __init__(
        self,
        *,
        num_perm: int = 128,
        bands: int = 32,
        rows: int = 4,
        threshold: float = 0.8,
        ngrams: int = 5,
        seed: int = 1337,
    ) -> None:
        if num_perm % bands:
            raise ValueError(f"num_perm ({num_perm}) must be divisible by bands ({bands})")
        if rows != num_perm // bands:
            raise ValueError("rows must equal num_perm / bands")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = rows
        self.threshold = threshold
        self.ngrams = ngrams
        self.seed = seed
        self._constants = _perm_constants(num_perm, seed)
        self._exact: set[str] = set()                 # sha256 -> already seen
        self._index: list[dict[bytes, set[str]]] = [dict() for _ in range(bands)]
        self._signatures: dict[str, np.ndarray] = {}
        self.n_seen = 0
        self.n_duplicates = 0

    # ------------------------------------------------------------------ #
    def signature(self, text: str) -> np.ndarray:
        return minhash_signature(
            shingles(text, self.ngrams),
            num_perm=self.num_perm,
            seed=self.seed,
            _constants=self._constants,
        )

    def candidates(self, sig: np.ndarray) -> set[str]:
        """Document ids sharing at least one LSH band with ``sig``."""
        out: set[str] = set()
        for band_idx in range(self.bands):
            start = band_idx * self.rows
            key = sig[start : start + self.rows].tobytes()
            out |= self._index[band_idx].get(key, set())
        return out

    def is_duplicate(self, text: str, *, doc_id: str | None = None) -> bool:
        """True when ``text`` duplicates something already in the index.

        Documents that pass are inserted, so the call doubles as ``add``.
        """
        self.n_seen += 1
        h = content_hash(text)
        if h in self._exact:
            self.n_duplicates += 1
            return True

        sig = self.signature(text)
        for cand in self.candidates(sig):
            other = self._signatures.get(cand)
            if other is None:
                continue
            if jaccard(sig, other) >= self.threshold:
                self.n_duplicates += 1
                return True

        doc_id = doc_id or h
        self._exact.add(h)
        self._signatures[doc_id] = sig
        for band_idx in range(self.bands):
            start = band_idx * self.rows
            key = sig[start : start + self.rows].tobytes()
            self._index[band_idx].setdefault(key, set()).add(doc_id)
        return False

    def add(self, text: str, doc_id: str | None = None) -> bool:
        """Alias of :meth:`is_duplicate` — returns True when *unique*.

        Named ``add`` for call sites that think in terms of "insert if new";
        the boolean is True on success (kept), False (duplicate, dropped).
        """
        return not self.is_duplicate(text, doc_id=doc_id)

    # ------------------------------------------------------------------ #
    @property
    def duplicate_rate(self) -> float:
        return 0.0 if self.n_seen == 0 else self.n_duplicates / self.n_seen

    def stats(self) -> dict:
        return {
            "seen": self.n_seen,
            "duplicates": self.n_duplicates,
            "unique": self.n_seen - self.n_duplicates,
            "duplicate_rate": round(self.duplicate_rate, 4),
            "num_perm": self.num_perm,
            "bands": self.bands,
            "rows": self.rows,
            "threshold": self.threshold,
        }
