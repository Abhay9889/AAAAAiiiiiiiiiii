"""Document cleaning: unicode normalisation, PII scrubbing, language + quality filters.

Everything here is deterministic, dependency-free (fasttext is optional) and
operates on one :class:`Document` at a time so the pipeline can stream rather
than load a corpus into RAM — important on a Colab instance with ~12 GB RAM.

Pipeline
--------
    raw text
      -> normalize_text      (NFKC, control chars, whitespace)
      -> scrub_pii           (emails, phones, cards, IPs, long digit runs)
      -> language_filter     (fasttext if available, stopword heuristic otherwise)
      -> heuristic_quality   (length, entropy, repetition, boilerplate, ...)
      -> Document(text=clean, quality=q, sha256=h)

A document is *rejected* (``clean_document`` returns ``None``) when it fails
length / language / quality gates, so downstream never sees junk.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import typing as T
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace

log = logging.getLogger(__name__)

__all__ = [
    "Document",
    "CleanStats",
    "normalize_text",
    "scrub_pii",
    "detect_language",
    "heuristic_quality",
    "clean_document",
    "clean_stream",
    "TOP_STOPWORDS",
]

# --------------------------------------------------------------------------- #
# Document container
# --------------------------------------------------------------------------- #
@dataclass
class Document:
    """A single corpus document with full provenance (required for licensing)."""

    text: str
    source: str
    url: str = ""
    title: str = ""
    license: str = ""
    lang: str = "en"
    quality: float = 0.0
    sha256: str = ""
    kind: str = "text"           # "text" | "code" | "instruction"
    meta: dict = field(default_factory=dict)

    def key(self) -> str:
        """Stable identity for dedup / cluster bookkeeping."""
        return self.sha256 or hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass
class CleanStats:
    """Counters surfaced on the dashboard's Data page."""

    received: int = 0
    normalized: int = 0
    too_short: int = 0
    too_long: int = 0
    lang_rejected: int = 0
    quality_rejected: int = 0
    pii_documents: int = 0
    pii_replacements: int = 0
    accepted: int = 0

    def as_dict(self) -> dict:
        return dict(self.__dict__)

    def rejection_rate(self) -> float:
        return 0.0 if self.received == 0 else 1.0 - self.accepted / self.received


# --------------------------------------------------------------------------- #
# 1. Unicode / whitespace normalisation
# --------------------------------------------------------------------------- #
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_PRIVATE_USE_RE = re.compile(r"[-\ud800-\udfff]")
_WS_LINE_RE = re.compile(r"[ \t\u00a0]+")
_BLANK_RUN_RE = re.compile(r"\n{3,}")
# zero-width / bidi override characters that show up in scraped web text
_INVISIBLE_RE = re.compile(r"[​-‏‪-‮⁠-⁤﻿]")


def normalize_text(text: str) -> str:
    """NFKC-normalise, strip control/invisible characters, tidy whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE_RE.sub("", text)
    text = _PRIVATE_USE_RE.sub("", text)
    text = _CONTROL_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # de-hyphenate line-wrapped words: "exam-\nple" -> "example"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = _WS_LINE_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_RUN_RE.sub("\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------- #
# 2. PII scrubbing
# --------------------------------------------------------------------------- #
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.\-]?\d{3,4}[\s.\-]?\d{4}(?!\w)"
    r"|(?<!\w)\+?\d{10,15}(?!\w)"
)
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_LONG_DIGITS_RE = re.compile(r"(?<!\d)\d{12,}(?!\d)")

PII_PLACEHOLDERS = {
    "email": "<EMAIL>",
    "phone": "<PHONE>",
    "ssn": "<SSN>",
    "card": "<CARD>",
    "ip": "<IP>",
    "number": "<NUMBER>",
}


def _luhn_ok(candidate: str) -> bool:
    digits = [int(c) for c in candidate if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total, parity = 0, len(digits) % 2
    for i, d in enumerate(digits):
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def scrub_pii(text: str, *, enabled: bool = True) -> tuple[str, int]:
    """Replace e-mail / phone / SSN / card / IP patterns with typed placeholders.

    Returns ``(text, n_replacements)``. The Luhn check on card numbers keeps
    ordinary long digit strings (ids, hashes) from being mangled.
    """
    if not enabled or not text:
        return text, 0
    hits = 0

    def _sub(pattern: re.Pattern, label: str, value: str) -> None:
        nonlocal text, hits

        def repl(m: re.Match) -> str:
            nonlocal hits
            hits += 1
            return PII_PLACEHOLDERS[label]

        text = pattern.sub(repl, value)

    _sub(_SSN_RE, "ssn", text)
    _sub(_EMAIL_RE, "email", text)
    # card numbers need a Luhn predicate, so they can't go through _sub
    text, n_cards = _counted_sub(_CARD_RE, text, lambda m: _luhn_ok(m.group(0)), "card")
    hits += n_cards
    text, n_ip = _replace_valid(_IPV4_RE, text, "ip", _is_ipv4)
    hits += n_ip
    _sub(_PHONE_RE, "phone", text)
    _sub(_LONG_DIGITS_RE, "number", text)
    return text, hits


def _counted_sub(
    pattern: re.Pattern, text: str, predicate: T.Callable[[re.Match], bool], label: str
) -> tuple[str, int]:
    """Substitute only where ``predicate`` holds; return ``(text, n_subs)``."""
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        if predicate(m):
            count += 1
            return PII_PLACEHOLDERS[label]
        return m.group(0)

    return pattern.sub(repl, text), count


def _replace_valid(
    pattern: re.Pattern,
    text: str,
    label: str,
    predicate: T.Callable[[re.Match], bool],
) -> tuple[str, int]:
    """Substitute only where ``predicate`` holds; return ``(text, n_subs)``."""
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        if predicate(m):
            count += 1
            return PII_PLACEHOLDERS[label]
        return m.group(0)

    return pattern.sub(repl, text), count


def _is_ipv4(m: re.Match) -> bool:
    """True only for well-formed IPv4 addresses (version strings like 1.2.3.4 fail)."""
    parts = m.group(0).split(".")
    return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)


def _is_luhn_card(m: re.Match) -> bool:
    return _luhn_ok(m.group(0))


# --------------------------------------------------------------------------- #
# 3. Language filter
# --------------------------------------------------------------------------- #
TOP_STOPWORDS = frozenset(
    """the of and to in a is that it for on with as was at by an be this from or has but not
    what all were we when your can said there use each which she do how their if will up other
    about out many then them these so some her would make him like him time has two more go see
    no way could my than first been call who its now find long down day did get come made may
    part over new sound take only little work know place year live me back give most very after
    thing our just name good sentence man think say great where help through much before line
    right too mean old any same tell boy follow came want show also around form three small set
    put end does another well large must big even such because turn here why ask went men read
    need land different home us move try kind hand picture again change off play spell air away
    animal house point page letter mother answer found study still learn plant cover food sun
    four thought let keep eye never last door between city tree cross since hard start might
    story saw far sea draw left late run don't while press close night real life few north open
    seem together next white children begin got walk example paper group always music those both
    mark often letter until mile car feet care second book carry took science eat room friend
    began idea fish mountain stop once base hear horse cut sure watch color face wood main enough
    plain girl usual young ready above red list though feel talk bird soon body dog family direct
    pose leave song measure state product black short numeral class question happen complete ship
    area half rock order fire south problem piece told knew pass since top whole king space heard
    best hour better true during hundred five remember step early hold west ground interest reach
    fast verb sing listen six table travel less morning ten simple several vowel toward war lay
    against pattern slow center love person money serve appear road map rain rule govern pull
    cold notice voice unit power town fine certain fly fall lead cry dark machine note plan figure
    star box noun field rest correct able pound done beauty drive stood contain front teach final
    green oh quick develop ocean warm free minute strong special mind behind clear tail produce
    fact street inch lot nothing course stay wheel full force blue object decide surface deep moon
    island foot system busy test record boat common gold possible plane stead dry wonder laugh
    thousand ago ran check game shape yes miss brought heat snow bed bring sit perhaps fill east
    weight language among"""
    .split()
)

# Optional fasttext language id (Colab: pip install fasttext + download lid.176.bin)
_FT_MODEL: T.Any = None
_FT_STATE = "unloaded"
_FT_PATH: str | None = None


def _load_fasttext(path: str | None) -> T.Any:
    """Load ``lid.176.bin`` lazily; a call without a path must not poison the cache."""
    global _FT_MODEL, _FT_STATE, _FT_PATH
    if not path:
        return None                       # heuristic mode — don't change cached state
    if _FT_STATE in ("loaded", "failed") and _FT_PATH == path:
        return _FT_MODEL                  # same model already tried/loaded
    _FT_PATH = path
    try:
        import fasttext  # type: ignore

        _FT_MODEL = fasttext.load_model(path)
        _FT_STATE = "loaded"
        log.info("fasttext language model loaded from %s", path)
    except Exception as exc:  # pragma: no cover - optional dependency
        _FT_MODEL = None
        _FT_STATE = "failed"
        log.warning("fasttext unavailable (%s); using stopword heuristic", exc)
    return _FT_MODEL


def detect_language(
    text: str, *, expected: str = "en", fasttext_model_path: str | None = None
) -> tuple[str, float]:
    """Return ``(lang, confidence)``.

    Uses fasttext ``lid.176.bin`` when installed; otherwise a deterministic
    stopword/ASCII heuristic good enough to filter boilerplate and non-English
    pages out of an English corpus.
    """
    if not text:
        return "unknown", 0.0

    model = _load_fasttext(fasttext_model_path)
    if model is not None:
        sample = text[:4000].replace("\n", " ")
        pred = model.predict(sample)
        label = pred[0][0].replace("__label__", "")
        return label, float(pred[1][0])

    words = re.findall(r"[A-Za-z']+", text.lower())
    if len(words) < 8:
        return "unknown", 0.0
    sample = words[:600]
    stop_hits = sum(1 for w in sample if w in TOP_STOPWORDS)
    stop_ratio = stop_hits / max(len(sample), 1)
    ascii_ratio = sum(1 for c in text[:4000] if ord(c) < 128) / max(len(text[:4000]), 1)
    # expected language scores high on both axes; others (e.g. CJK, Cyrillic) fail ascii
    confidence = min(1.0, 0.65 * min(stop_ratio / 0.10, 1.0) + 0.35 * min(ascii_ratio / 0.90, 1.0))
    lang = expected if confidence >= 0.5 else "unknown"
    return lang, confidence


# --------------------------------------------------------------------------- #
# 4. Heuristic quality score
# --------------------------------------------------------------------------- #
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']*|\d+")


def heuristic_quality(text: str, *, kind: str = "text") -> float:
    """Score a document in ``[0, 1]``. Weights favour *readable English prose*.

    Rationale
    ---------
    * length — very short docs carry no trainable signal
    * alpha ratio — catches mojibake / binary junk
    * average word length — 3.5–8 chars is normal English; extremes are code,
      hashes or concatenation garbage
    * stopword ratio — cheap, robust English-ness + readability proxy
    * repetition — nav menus, tag clouds, boilerplate blocks, duplicated lines
    * entropy — uniform gibberish has ~4.5 bits/char, real text ~3.5–4.2
    * special-char / uppercase ratios — ads, ALL-CAPS spam, tables
    """
    if not text:
        return 0.0
    n = len(text)
    words = _WORD_RE.findall(text)
    nw = max(len(words), 1)
    scores: dict[str, float] = {}

    # length: ramp 30 -> 150 words
    scores["length"] = min(1.0, max(0.0, (nw - 30) / 120))

    letters = sum(1 for c in text if c.isalpha())
    scores["alpha"] = min(1.0, (letters / n) / 0.55) if n else 0.0

    avg_len = sum(len(w) for w in words) / nw
    if kind == "code":
        scores["word_len"] = 1.0  # code has its own length profile
    else:
        scores["word_len"] = 1.0 - min(1.0, abs(avg_len - 5.2) / 5.0)

    if kind == "code":
        scores["stopwords"] = 0.6
    else:
        stop_ratio = sum(1 for w in words[:600] if w.lower() in TOP_STOPWORDS) / min(nw, 600)
        scores["stopwords"] = min(1.0, stop_ratio / 0.12)

    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if lines:
        line_counts = Counter(lines)
        dup = sum(c for c in line_counts.values() if c > 1) / len(lines)
        scores["repetition"] = max(0.0, 1.0 - dup)
    else:
        scores["repetition"] = 0.0

    # repeated 5-grams -> template / list-page detection
    grams = [" ".join(words[i : i + 5]) for i in range(0, max(nw - 5, 1), 5)]
    if grams:
        g_counts = Counter(grams)
        dup_g = sum(c for c in g_counts.values() if c > 1) / len(grams)
        scores["ngram"] = max(0.0, 1.0 - dup_g)
    else:
        scores["ngram"] = 0.0

    # Shannon entropy over a 4k sample
    sample = text[:4096]
    counts = Counter(sample)
    entropy = -sum((c / len(sample)) * math.log2(c / len(sample)) for c in counts.values())
    scores["entropy"] = min(1.0, max(0.0, 1.0 - abs(entropy - 4.0) / 3.0))

    special = sum(1 for c in text if not c.isalnum() and not c.isspace()) / n
    scores["special"] = 1.0 - min(1.0, max(0.0, (special - 0.25) / 0.5))

    letters_only = [c for c in text[:4000] if c.isalpha()]
    if letters_only:
        upper = sum(1 for c in letters_only if c.isupper()) / len(letters_only)
        scores["case"] = 1.0 - min(1.0, max(0.0, (upper - 0.35) / 0.5))
    else:
        scores["case"] = 0.0

    weights = {
        "length": 0.16,
        "alpha": 0.14,
        "word_len": 0.10,
        "stopwords": 0.16,
        "repetition": 0.14,
        "ngram": 0.10,
        "entropy": 0.10,
        "special": 0.05,
        "case": 0.05,
    }
    return round(sum(scores[k] * weights[k] for k in weights), 4)


# --------------------------------------------------------------------------- #
# 5. One-shot pipeline
# --------------------------------------------------------------------------- #
def clean_document(
    doc: Document,
    *,
    min_len: int = 200,
    max_len: int = 100_000,
    language: str = "en",
    min_lang_conf: float = 0.75,
    min_quality: float = 0.45,
    pii: bool = True,
    fasttext_model_path: str | None = None,
    stats: CleanStats | None = None,
) -> T.Optional[Document]:
    """Run the full cleaning pipeline; return ``None`` if the document is rejected."""
    st = stats or CleanStats()
    st.received += 1

    text = normalize_text(doc.text)
    if not text:
        st.too_short += 1
        return None
    if len(text) > max_len:
        text = text[:max_len]
        st.too_long += 1

    text, pii_hits = scrub_pii(text, enabled=pii and doc.kind != "code")
    if pii_hits:
        st.pii_documents += 1
        st.pii_replacements += pii_hits

    if len(text) < min_len:
        st.too_short += 1
        return None

    lang, conf = detect_language(text, expected=language, fasttext_model_path=fasttext_model_path)
    if conf < min_lang_conf or (lang not in (language, "unknown") and conf >= 0.5):
        st.lang_rejected += 1
        return None

    quality = heuristic_quality(text, kind=doc.kind)
    if quality < min_quality:
        st.quality_rejected += 1
        return None

    st.normalized += 1
    st.accepted += 1
    return replace(
        doc,
        text=text,
        lang=lang,
        quality=quality,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def clean_stream(
    docs: T.Iterable[Document], *, stats: CleanStats | None = None, **kwargs
) -> T.Iterator[Document]:
    """Lazily clean an iterable of documents, aggregating :class:`CleanStats`."""
    st = stats or CleanStats()
    for doc in docs:
        cleaned = clean_document(doc, stats=st, **kwargs)
        if cleaned is not None:
            yield cleaned
