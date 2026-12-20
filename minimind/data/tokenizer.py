"""BPE tokenizer trained *from your own corpus* — no pretrained vocabularies.

Two trainers, one interface
---------------------------
* :func:`train_bpe_from_scratch` — a real BPE learner written here (byte-level
  symbols, pair-frequency heap, incremental updates so only words containing
  the winning pair are re-scanned). Slower than the library version, so it is
  meant for tests, samples and *understanding the algorithm*.
* :func:`train_bpe_fast` — the same byte-level BPE via the ``tokenizers``
  library. Still trained from scratch on your text; just C-speed. This is what
  the 32k production run uses.

Both produce a ``tokenizers.Tokenizer`` wrapped in :class:`MiniTokenizer`, so
encode/decode/fertility behave identically regardless of trainer.

Special tokens
--------------
Roles (chat template), tool calls (Phase 6) and citation markers are *atomic*
tokens the model can learn to emit as single units.
"""
from __future__ import annotations

import heapq
import logging
import pathlib
import re
import typing as T
from collections import Counter

log = logging.getLogger(__name__)

__all__ = [
    "SPECIAL_TOKENS",
    "ROLE_TOKENS",
    "TOOL_TOKENS",
    "GPT2_PATTERN",
    "MiniTokenizer",
    "train_bpe_from_scratch",
    "train_bpe_fast",
    "load_tokenizer",
    "format_pretrain_doc",
]

# --------------------------------------------------------------------------- #
# Special tokens
# --------------------------------------------------------------------------- #
ROLE_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>"]
TOOL_TOKENS = [
    "<search>",
    "</search>",
    "<ocr>",
    "</ocr>",
    "<retrieve>",
    "</retrieve>",
    "<tool_result>",
    "<citation>",
]
SPECIAL_TOKENS = [
    "<unk>",
    "<s>",
    "</s>",
    "<pad>",
    *ROLE_TOKENS,
    *TOOL_TOKENS,
    "<|mask|>",   # span-corruption objective (Phase 2 auxiliary loss)
    "<|sep|>",
]

# GPT-2 / Llama-style pre-tokenisation regex — MUST match the tokenizers
# library's ByteLevel default so both trainers learn compatible merges.
GPT2_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"
)
_PRETOKEN_RE = re.compile(GPT2_PATTERN, re.UNICODE)


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte <-> unicode bijection so every byte has a printable symbol."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_B2U = bytes_to_unicode()


def _symbol_str(symbol_bytes: bytes) -> str:
    """Map a raw byte-string to its GPT-2 unicode symbol string."""
    return "".join(_B2U[b] for b in symbol_bytes)


# --------------------------------------------------------------------------- #
# From-scratch BPE trainer
# --------------------------------------------------------------------------- #
def _merge_word(word: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Apply one merge rule to a word (all non-overlapping occurrences)."""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(word)
    while i < n:
        if i + 1 < n and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def _push(heap: list, pair: tuple[int, int], counts: dict) -> None:
    heapq.heappush(heap, (-counts[pair], pair))


def _best_pair(heap: list, counts: dict) -> tuple[int, int] | None:
    """Pop stale heap entries until the top reflects a live count."""
    while heap:
        neg, pair = heap[0]
        live = counts.get(pair)
        if live is None:
            heapq.heappop(heap)
            continue
        if -neg != live:            # stale entry (count changed since push)
            heapq.heappop(heap)
            continue
        return pair
    return None


def train_bpe_from_scratch(
    texts: T.Iterable[str],
    *,
    vocab_size: int = 32000,
    special_tokens: T.Sequence[str] = SPECIAL_TOKENS,
    min_pair_count: int = 2,
) -> tuple[dict[str, int], list[str]]:
    """Learn byte-level BPE merges from scratch.

    Parameters
    ----------
    texts:
        Iterable of training strings (streaming-friendly — never materialised).
    vocab_size:
        Total vocabulary including special tokens and the 256 base byte symbols.
    min_pair_count:
        Stop when the best pair occurs fewer times than this (prevents learning
        noise merges on tiny corpora).

    Returns
    -------
    ``(vocab, merges)`` where ``vocab`` maps unicode symbol -> id and ``merges``
    is an ordered list of ``"left right"`` strings, ready for
    ``tokenizers.models.BPE(vocab=..., merges=...)``.
    """
    specials = list(dict.fromkeys(special_tokens))
    n_special = len(specials)
    target_merges = vocab_size - n_special - 256
    if target_merges <= 0:
        raise ValueError(
            f"vocab_size {vocab_size} too small: need > {n_special + 256} "
            f"({n_special} special + 256 byte symbols)"
        )

    # -- 1. word-type frequencies -------------------------------------- #
    counts: dict[tuple[int, ...], int] = {}
    for text in texts:
        if not text:
            continue
        for piece in _PRETOKEN_RE.findall(text):
            if not piece:
                continue
            word = tuple(piece.encode("utf-8"))
            counts[word] = counts.get(word, 0) + 1
    if not counts:
        raise ValueError("no text given to BPE trainer")

    # -- 2. pair structures -------------------------------------------- #
    pair_counts: dict[tuple[int, int], int] = {}
    pair_to_words: dict[tuple[int, int], set[tuple[int, ...]]] = {}
    heap: list = []
    for word, c in counts.items():
        for i in range(len(word) - 1):
            p = (word[i], word[i + 1])
            pair_counts[p] = pair_counts.get(p, 0) + c
            pair_to_words.setdefault(p, set()).add(word)
    for p, c in pair_counts.items():
        heapq.heappush(heap, (-c, p))

    # -- 3. merge loop --------------------------------------------------- #
    merges: list[tuple[int, int]] = []
    while len(merges) < target_merges:
        pair = _best_pair(heap, pair_counts)
        if pair is None:
            break
        freq = pair_counts[pair]
        if freq < min_pair_count:
            break

        new_id = 256 + len(merges)
        merges.append(pair)
        affected = pair_to_words.pop(pair, set())

        for word in affected:
            c = counts.pop(word, 0)
            if c == 0:
                continue
            # retire this word type's pair statistics
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                live = pair_counts.get(p)
                if live is not None:
                    live -= c
                    if live <= 0:
                        del pair_counts[p]
                    else:
                        pair_counts[p] = live
                        _push(heap, p, pair_counts)
                words = pair_to_words.get(p)
                if words is not None:
                    words.discard(word)
                    if not words:
                        del pair_to_words[p]
            # insert the merged word type
            merged = _merge_word(word, pair, new_id)
            counts[merged] = counts.get(merged, 0) + c
            for i in range(len(merged) - 1):
                p = (merged[i], merged[i + 1])
                pair_counts[p] = pair_counts.get(p, 0) + c
                pair_to_words.setdefault(p, set()).add(merged)
                _push(heap, p, pair_counts)

        if len(merges) % 5000 == 0:
            log.info("bpe: %d/%d merges, %d word types", len(merges), target_merges, len(counts))

    # -- 4. materialise symbol bytes -> vocab ---------------------------- #
    id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for mid, (a, b) in enumerate(merges, start=256):
        id_to_bytes[mid] = id_to_bytes[a] + id_to_bytes[b]

    vocab: dict[str, int] = {tok: i for i, tok in enumerate(specials)}
    for byte in range(256):
        vocab[_B2U[byte]] = n_special + byte
    for mid in range(256, 256 + len(merges)):
        vocab[_symbol_str(id_to_bytes[mid])] = n_special + mid

    merge_strings = [
        f"{_symbol_str(id_to_bytes[a])} {_symbol_str(id_to_bytes[b])}" for a, b in merges
    ]
    log.info(
        "bpe from scratch: %d word types, %d merges, vocab %d",
        len(counts),
        len(merges),
        len(vocab),
    )
    return vocab, merge_strings


# --------------------------------------------------------------------------- #
# Fast trainer (tokenizers library, still corpus-trained)
# --------------------------------------------------------------------------- #
def train_bpe_fast(
    texts: T.Iterable[str],
    *,
    vocab_size: int = 32000,
    special_tokens: T.Sequence[str] = SPECIAL_TOKENS,
    min_frequency: int = 2,
    show_progress: bool = True,
):
    """Train byte-level BPE with the ``tokenizers`` library (C speed)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(dict.fromkeys(special_tokens)),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes
        min_frequency=min_frequency,
        show_progress=show_progress,
    )
    tok.train_from_iterator(texts, trainer)
    return tok


def build_tokenizer(
    vocab: dict[str, int], merges: list[str], special_tokens: T.Sequence[str] = SPECIAL_TOKENS
):
    """Assemble a ``tokenizers.Tokenizer`` from parts produced by the
    from-scratch trainer (used by tests and by the dashboard's tokenizer page)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    # tokenizers expects [(left, right), ...]; our trainer returns "left right"
    # strings (symbol strings never contain a raw space — byte-level maps it to Ġ)
    merge_pairs = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in merges]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merge_pairs, unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    try:
        tok.add_special_tokens(list(dict.fromkeys(special_tokens)))
    except Exception as exc:  # pragma: no cover - version differences
        log.warning("could not flag special tokens: %s", exc)
    return tok


# --------------------------------------------------------------------------- #
# Wrapper
# --------------------------------------------------------------------------- #
class MiniTokenizer:
    """Uniform encode/decode facade over a ``tokenizers.Tokenizer``."""

    def __init__(self, tok) -> None:
        self._tok = tok
        self._bos = tok.token_to_id("<s>")
        self._eos = tok.token_to_id("</s>")

    # -- properties ------------------------------------------------------ #
    @property
    def raw(self):
        return self._tok

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    @property
    def bos_id(self) -> int | None:
        return self._bos

    @property
    def eos_id(self) -> int | None:
        return self._eos

    def token_to_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def id_to_token(self, idx: int) -> str:
        return self._tok.id_to_token(idx) or ""

    def all_special_tokens(self) -> list[str]:
        return [t for t in SPECIAL_TOKENS if self.token_to_id(t) is not None]

    # -- encode / decode -------------------------------------------------- #
    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_bos and self._bos is not None:
            ids = [self._bos, *ids]
        if add_eos and self._eos is not None:
            ids = [*ids, self._eos]
        return ids

    def decode(self, ids: T.Sequence[int], *, skip_special: bool = True) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special)

    # -- analysis ---------------------------------------------------------- #
    def fertility(self, text: str) -> float:
        """Tokens per whitespace-word. Target: < 1.4 for English prose.

        Higher means the vocabulary is too small for the domain (words get
        shredded into pieces) — the main reason to retrain a tokenizer.
        """
        words = len(text.split())
        if words == 0:
            return 0.0
        return len(self.encode(text)) / words

    def contains_unknown(self, text: str) -> bool:
        unk = self.token_to_id("<unk>")
        return unk is not None and unk in self.encode(text)

    # -- persistence ------------------------------------------------------- #
    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(path))
        return path

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "MiniTokenizer":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
        # ensure special tokens are flagged special after reload
        try:
            tok.add_special_tokens([t for t in SPECIAL_TOKENS if tok.token_to_id(t) is not None])
        except Exception:  # pragma: no cover
            pass
        return cls(tok)

    def __repr__(self) -> str:  # pragma: no cover
        return f"MiniTokenizer(vocab_size={self.vocab_size})"


def load_tokenizer(path: str | pathlib.Path) -> MiniTokenizer:
    """Load a saved tokenizer JSON."""
    return MiniTokenizer.load(path)


def format_pretrain_doc(text: str) -> str:
    """Wrap a raw document for pretraining: ``<s> ... </s>``."""
    return f"<s>{text.strip()}</s>"


def train_tokenizer(
    texts: T.Iterable[str],
    *,
    vocab_size: int = 32000,
    fast: bool = True,
    save_path: str | pathlib.Path | None = None,
    special_tokens: T.Sequence[str] = SPECIAL_TOKENS,
) -> MiniTokenizer:
    """Train a tokenizer on your corpus; optionally persist it to JSON."""
    if fast:
        tok = train_bpe_fast(texts, vocab_size=vocab_size, special_tokens=special_tokens)
    else:
        vocab, merges = train_bpe_from_scratch(
            texts, vocab_size=vocab_size, special_tokens=special_tokens
        )
        tok = build_tokenizer(vocab, merges, special_tokens)
    wrapper = MiniTokenizer(tok)
    if save_path:
        wrapper.save(save_path)
    return wrapper


def sample_stats(texts: T.Iterable[str], tokenizer: MiniTokenizer, *, n: int = 200) -> dict:
    """Quick tokenizer health report used by the dashboard's Tokenizer page."""
    import itertools

    sample = list(itertools.islice((t for t in texts if t.strip()), n))
    if not sample:
        return {"docs": 0}
    joined = "\n".join(sample)
    tokens = tokenizer.encode(joined)
    return {
        "docs": len(sample),
        "chars": len(joined),
        "tokens": len(tokens),
        "chars_per_token": round(len(joined) / max(len(tokens), 1), 3),
        "fertility": round(tokenizer.fertility(joined), 3),
        "unknown_rate": round(
            sum(1 for t in tokens if t == tokenizer.token_to_id("<unk>")) / max(len(tokens), 1), 6
        ),
    }
