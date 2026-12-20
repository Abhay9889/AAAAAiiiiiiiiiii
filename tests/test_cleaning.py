"""Cleaning pipeline: normalisation, PII, language and quality gates."""
from __future__ import annotations

from minimind.data.cleaning import (
    CleanStats,
    Document,
    clean_document,
    clean_stream,
    detect_language,
    heuristic_quality,
    normalize_text,
    scrub_pii,
)

PROSE = (
    "The history of the telescope began in the Netherlands in 1608, when a spectacle "
    "maker in Middelburg created an instrument with two lenses. Galileo Galilei built "
    "his own version the following year and turned it toward the sky, where he recorded "
    "the moons of Jupiter and the phases of Venus. Over the next century the design "
    "improved as builders learned to correct chromatic aberration with new glass "
    "formulas. Astronomers in England and France built larger and larger instruments, "
    "and each new mirror allowed them to see fainter objects at greater distances. "
    "Today the largest ground based telescopes use segmented mirrors that are adjusted "
    "many times each second to keep the image steady under the changing atmosphere. "
    "The same basic idea that a spectacle maker had four centuries ago still guides "
    "every observatory on earth, because collecting more light remains the only way "
    "to study objects that are too faint for the human eye to detect on its own."
)


def test_normalize_strips_invisible_and_control_chars():
    text = "hello​ world\r\nthis\x00 is\t a   test "
    out = normalize_text(text)
    assert "​" not in out
    assert "\x00" not in out
    assert "\r" not in out
    assert "  " not in out
    assert out.startswith("hello world")


def test_normalize_dehyphenates_wrapped_words():
    assert normalize_text("exam-\nple word") == "example word"


def test_scrub_pii_replaces_sensitive_patterns():
    text = (
        "Contact jane.doe@example.com or call +1 555 123 4567. "
        "SSN 123-45-6789, card 4111 1111 1111 1111, host 192.168.1.1, "
        "reference 998877665544332211."
    )
    out, hits = scrub_pii(text)
    assert hits >= 4
    assert "jane.doe@example.com" not in out
    assert "<EMAIL>" in out
    assert "123-45-6789" not in out
    assert "4111 1111 1111 1111" not in out
    assert "192.168.1.1" not in out
    assert "<CARD>" in out


def test_scrub_pii_keeps_ordinary_numbers():
    text = "Chapter 12 covers the year 1969 and page 42 in the report."
    out, hits = scrub_pii(text)
    assert hits == 0
    assert out == text


def test_scrub_pii_keeps_invalid_ip_like_numbers():
    out, hits = scrub_pii("Version 999.1.1.1 of the package is current; host 192.168.0.1.")
    assert "999.1.1.1" in out
    assert hits == 1
    assert "<IP>" in out


def test_scrub_pii_replaces_valid_ip():
    out, hits = scrub_pii("Visit https://example.org and 10.0.0.5 today.")
    assert hits >= 1
    assert "10.0.0.5" not in out
    assert "<IP>" in out


def test_language_filter_english_passes():
    lang, conf = detect_language(PROSE)
    assert lang == "en"
    assert conf >= 0.75


def test_language_filter_rejects_cjk():
    text = "これは日本語のテキストです。これはテストです。" * 5
    lang, conf = detect_language(text)
    assert conf < 0.75 or lang != "en"


def test_quality_prose_beats_gibberish():
    gibberish = " ".join(
        f"zxq{ i % 97 }vbn" for i in range(120)
    )
    assert heuristic_quality(PROSE) > heuristic_quality(gibberish)


def test_quality_penalises_repeated_boilerplate():
    boilerplate = "\n".join(["click here to buy now and get a free gift today"] * 15)
    assert heuristic_quality(boilerplate) < heuristic_quality(PROSE)


def test_clean_document_accepts_good_prose():
    doc = Document(text=PROSE, source="wikipedia", url="https://example.org/t")
    stats = CleanStats()
    out = clean_document(doc, stats=stats, min_len=200, min_quality=0.45)
    assert out is not None
    assert out.quality >= 0.45
    assert len(out.sha256) == 64
    assert stats.accepted == 1
    assert stats.received == 1


def test_clean_document_rejects_too_short():
    doc = Document(text="Too short.", source="test")
    stats = CleanStats()
    assert clean_document(doc, stats=stats, min_len=200) is None
    assert stats.too_short == 1


def test_clean_document_scrubs_pii_before_scoring():
    text = "Write to me at secret@example.com. " + PROSE
    out = clean_document(Document(text=text, source="test"), min_len=200)
    assert out is not None
    assert "secret@example.com" not in out.text
    assert "<EMAIL>" in out.text


def test_clean_stream_aggregates_stats():
    docs = [
        Document(text=PROSE, source="a"),
        Document(text="tiny", source="a"),
        Document(text=PROSE + " Also a second paragraph with more words to add length.", source="b"),
    ]
    stats = CleanStats()
    kept = list(clean_stream(docs, stats=stats, min_len=200))
    assert len(kept) == 2
    assert stats.received == 3
    assert stats.accepted == 2
    assert 0 < stats.rejection_rate() < 1


def test_fasttext_cache_not_poisoned_by_pathless_call():
    import minimind.data.cleaning as cleaning

    saved = (cleaning._FT_MODEL, cleaning._FT_STATE, cleaning._FT_PATH)
    try:
        cleaning._FT_MODEL, cleaning._FT_STATE, cleaning._FT_PATH = None, "unloaded", None
        assert cleaning._load_fasttext(None) is None
        assert cleaning._FT_STATE == "unloaded"
        # a real path is still attempted (and fails gracefully when the file is absent)
        assert cleaning._load_fasttext("/nonexistent/lid.176.bin") is None
        assert cleaning._FT_STATE == "failed"
    finally:
        cleaning._FT_MODEL, cleaning._FT_STATE, cleaning._FT_PATH = saved
