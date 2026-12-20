"""Pipeline orchestration: source-level resume, limit semantics, failure handling."""
from __future__ import annotations

import json
import pathlib
import typing as T

import pytest

from minimind.config import Config
from minimind.data import pipeline

PROSE = (
    "The history of the telescope began in the Netherlands in 1608 when a spectacle "
    "maker in Middelburg created an instrument with two lenses. Galileo Galilei built "
    "his own version the following year and turned it toward the sky, where he recorded "
    "the moons of Jupiter and the phases of Venus. Over the next century the design "
    "improved as builders learned to correct chromatic aberration with new glass "
    "formulas. Astronomers in England and France built larger and larger instruments, "
    "and each new mirror allowed them to see fainter objects at greater distances. "
    "Today the largest ground based telescopes use segmented mirrors that are adjusted "
    "many times each second to keep the image steady under the changing atmosphere."
)


def _cfg(tmp_path: pathlib.Path, sources: list[str]) -> Config:
    cfg = Config()
    cfg.data.sources = sources
    cfg.data.raw_dir = str(tmp_path / "raw")
    cfg.data.processed_dir = str(tmp_path / "processed")
    cfg.data.tokenizer_path = str(tmp_path / "processed" / "tokenizer.json")
    cfg.data.min_quality = 0.0          # isolate orchestration from quality filters
    cfg.data.dedup = "exact"           # fake docs differ in text -> all kept
    cfg.data.cluster.enabled = False
    return cfg


def _state(cfg: Config) -> dict:
    return json.loads((pathlib.Path(cfg.data.processed_dir) / "pipeline_state.json").read_text())


def _cleaned_lines(cfg: Config) -> int:
    path = pathlib.Path(cfg.data.processed_dir) / "cleaned.jsonl"
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def _fake_source(n: int) -> T.Callable:
    def gen(name, cfg, *, limit=None, workdir=None):
        produced = 0
        for i in range(n):
            if limit is not None and produced >= limit:
                return
            yield pipeline.Document(
                text=f"{PROSE} Variant {i} with extra details number {i}.",
                source=name, url="https://example.org", title=f"doc-{i}",
                license="CC0",
            )
            produced += 1
    return gen


def test_limit_stopped_source_stays_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "iter_source", _fake_source(6))
    cfg = _cfg(tmp_path, ["fake"])
    pipeline.stage_ingest(cfg, limit=2)
    assert _cleaned_lines(cfg) == 2
    assert "fake" not in _state(cfg)["stages"]["ingest"]["sources_done"]

    # A full run must still ingest the rest of that source.
    pipeline.stage_ingest(cfg)
    assert _cleaned_lines(cfg) == 6
    assert "fake" in _state(cfg)["stages"]["ingest"]["sources_done"]


def test_failed_source_stays_pending(tmp_path, monkeypatch):
    def broken(name, cfg, *, limit=None, workdir=None):
        raise RuntimeError("network down")
        yield  # pragma: no cover - make it a generator

    monkeypatch.setattr(pipeline, "iter_source", broken)
    cfg = _cfg(tmp_path, ["fake"])
    pipeline.stage_ingest(cfg)
    assert _cleaned_lines(cfg) == 0
    assert "fake" not in _state(cfg)["stages"]["ingest"]["sources_done"]


def test_completed_source_is_skipped_on_rerun(tmp_path, monkeypatch):
    calls: list[str] = []

    def counting(name, cfg, *, limit=None, workdir=None):
        calls.append(name)
        yield from _fake_source(3)(name, cfg, limit=limit, workdir=workdir)

    monkeypatch.setattr(pipeline, "iter_source", counting)
    cfg = _cfg(tmp_path, ["fake"])
    pipeline.stage_ingest(cfg)
    pipeline.stage_ingest(cfg)
    assert calls == ["fake"], "a finished source must not be re-ingested"
    assert _cleaned_lines(cfg) == 3


def test_metrics_jsonl_is_appended(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "iter_source", _fake_source(3))
    cfg = _cfg(tmp_path, ["fake"])
    pipeline.stage_ingest(cfg)
    pipeline.stage_ingest(cfg)
    lines = (pathlib.Path(cfg.data.processed_dir) / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert all(json.loads(line)["stage"] == "ingest" for line in lines)


def test_stages_validation():
    with pytest.raises(ValueError, match="unknown stages"):
        pipeline.run_pipeline(Config(), ["bogus"])
