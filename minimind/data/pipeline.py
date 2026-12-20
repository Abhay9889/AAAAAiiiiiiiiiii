"""End-to-end data pipeline: ingest -> dedup -> tokenizer -> shards -> cluster.

Stages (each independently re-runnable, state in ``pipeline_state.json``)::

    ingest    download + clean + PII-scrub + MinHash-dedup  -> cleaned.jsonl
    tokenizer train BPE from scratch on cleaned text        -> tokenizer.json
    shards    tokenise + pack binary train/val shards       -> manifest.json
    cluster   contrastive encoder + k-means topic map        -> clusters.jsonl

Resume semantics
----------------
* ``ingest`` resumes **per source**: finished sources are skipped, so a killed
  Colab run doesn't re-download Wikipedia. The MinHash index is rebuilt from
  the already-cleaned rows first, so cross-source dedup still works.
* Raw downloads are cached on disk (Range-resumed), so re-running is cheap.

CLI::

    python -m minimind.data.pipeline --config configs/minimind_125m.yaml \
        --stages ingest,tokenizer,shards,cluster --limit 2000
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import time
import typing as T

from ..config import Config, load_config
from .cleaning import CleanStats, Document, clean_document
from .cluster import (
    cluster_embeddings,
    embed_documents,
    save_clusters,
    save_encoder,
    train_contrastive,
)
from .dedup import MinHashDedup
from .download import iter_source
from .shards import MANIFEST_NAME, build_shards
from .tokenizer import load_tokenizer, sample_stats, train_tokenizer

log = logging.getLogger("minimind.data.pipeline")

STATE_NAME = "pipeline_state.json"
CLEANED_NAME = "cleaned.jsonl"
CLEAN_STATS_NAME = "clean_stats.json"

__all__ = [
    "stage_ingest",
    "stage_tokenizer",
    "stage_shards",
    "stage_cluster",
    "run_pipeline",
    "load_cleaned",
]


# --------------------------------------------------------------------------- #
# state helpers
# --------------------------------------------------------------------------- #
def _state_path(processed: pathlib.Path) -> pathlib.Path:
    return processed / STATE_NAME


def _load_state(processed: pathlib.Path) -> dict:
    path = _state_path(processed)
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return {"stages": {}}


def _save_state(processed: pathlib.Path, state: dict) -> None:
    path = _state_path(processed)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)
    tmp.replace(path)


def _append_metrics(processed: pathlib.Path, record: dict) -> None:
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    with (processed / "metrics.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    log.info("metrics: %s", json.dumps(record))


def load_cleaned(processed: str | pathlib.Path, *, limit: int | None = None) -> list[Document]:
    """Read ``cleaned.jsonl`` back into :class:`Document` objects."""
    path = pathlib.Path(processed) / CLEANED_NAME
    docs: list[Document] = []
    if not path.exists():
        return docs
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if limit and len(docs) >= limit:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            docs.append(
                Document(
                    text=row["text"],
                    source=row.get("source", ""),
                    url=row.get("url", ""),
                    title=row.get("title", ""),
                    license=row.get("license", ""),
                    lang=row.get("lang", "en"),
                    quality=float(row.get("quality", 0.0)),
                    sha256=row.get("sha256", ""),
                    kind=row.get("kind", "text"),
                )
            )
    return docs


def iter_cleaned(processed: str | pathlib.Path) -> T.Iterator[Document]:
    """Stream ``cleaned.jsonl`` (used by tokenizer training on big corpora)."""
    path = pathlib.Path(processed) / CLEANED_NAME
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield Document(
                text=row["text"],
                source=row.get("source", ""),
                url=row.get("url", ""),
                title=row.get("title", ""),
                license=row.get("license", ""),
                lang=row.get("lang", "en"),
                quality=float(row.get("quality", 0.0)),
                sha256=row.get("sha256", ""),
                kind=row.get("kind", "text"),
            )


# --------------------------------------------------------------------------- #
# Stage 1: ingest (download + clean + dedup)
# --------------------------------------------------------------------------- #
def stage_ingest(cfg: Config, *, limit: int | None = None, resume: bool = True) -> pathlib.Path:
    processed = pathlib.Path(cfg.data.processed_dir)
    processed.mkdir(parents=True, exist_ok=True)
    out_path = processed / CLEANED_NAME
    state = _load_state(processed) if resume else {"stages": {}}
    ingested = state["stages"].get("ingest", {})
    done_sources: set[str] = set(ingested.get("sources_done", []))
    already_written = int(ingested.get("docs_written", 0)) if resume else 0

    dedup = MinHashDedup(
        num_perm=cfg.data.minhash_num_perm,
        bands=cfg.data.minhash_bands,
        rows=cfg.data.minhash_rows,
        threshold=cfg.data.dedup_threshold,
        ngrams=cfg.data.shingle_ngrams,
        seed=cfg.project.seed,
    )
    stats = CleanStats()
    mode = "a" if (resume and out_path.exists()) else "w"

    # Rebuild the dedup index from rows written by earlier runs so that
    # cross-source near-duplicates are still caught after a resume.
    seen_exact: set[str] = set()
    if mode == "a":
        for doc in load_cleaned(processed):
            dedup.is_duplicate(doc.text)
            seen_exact.add(doc.sha256 or doc.key())
        log.info("rebuilt dedup index from %d existing rows", dedup.n_seen)

    written = already_written if mode == "a" else 0
    total_budget = limit

    with out_path.open(mode, encoding="utf-8") as fh:
        for source in cfg.data.sources:
            if source in done_sources:
                log.info("ingest: skipping %s (already done)", source)
                continue
            remaining = None if total_budget is None else max(total_budget - written, 0)
            if remaining == 0:
                break
            source_written = 0
            source_complete = True
            try:
                for doc in iter_source(source, cfg, limit=remaining):
                    cleaned = clean_document(
                        doc,
                        min_len=cfg.data.min_doc_len,
                        max_len=cfg.data.max_doc_len,
                        language=cfg.data.language,
                        min_lang_conf=cfg.data.min_language_conf,
                        min_quality=cfg.data.min_quality,
                        pii=cfg.data.pii_scrub,
                        fasttext_model_path=cfg.data.fasttext_model_path or None,
                        stats=stats,
                    )
                    if cleaned is None:
                        continue
                    if cleaned.sha256 in seen_exact:
                        continue  # already in cleaned.jsonl from a previous run
                    if cfg.data.dedup == "minhash" and dedup.is_duplicate(cleaned.text):
                        continue
                    fh.write(
                        json.dumps(
                            {
                                "text": cleaned.text,
                                "source": cleaned.source,
                                "url": cleaned.url,
                                "title": cleaned.title,
                                "license": cleaned.license,
                                "lang": cleaned.lang,
                                "quality": cleaned.quality,
                                "sha256": cleaned.sha256,
                                "kind": cleaned.kind,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    written += 1
                    seen_exact.add(cleaned.sha256)
                    source_written += 1
                    if written % 500 == 0:
                        fh.flush()
                    if total_budget is not None and written >= total_budget:
                        source_complete = False   # hit the smoke limit mid-source
                        break
            except Exception as exc:
                # One broken source must not kill a multi-hour Colab run —
                # but it must stay pending so a later run retries it.
                source_complete = False
                log.error("source %s failed after %d docs: %s", source, source_written, exc)
            fh.flush()
            if source_complete:
                done_sources.add(source)
            else:
                done_sources.discard(source)  # retry on the next run
            state["stages"]["ingest"] = {
                "sources_done": sorted(done_sources),
                "docs_written": written,
                "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            _save_state(processed, state)
            log.info("ingest: %s -> %d docs (total %d)", source, source_written, written)

    payload = stats.as_dict()
    payload["dedup"] = dedup.stats()
    payload["docs_written"] = written
    with (processed / CLEAN_STATS_NAME).open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    _append_metrics(processed, {"stage": "ingest", **payload})
    log.info("ingest complete: %s", json.dumps(payload))
    return out_path


# --------------------------------------------------------------------------- #
# Stage 2: tokenizer
# --------------------------------------------------------------------------- #
def stage_tokenizer(cfg: Config, *, fast: bool = True, limit: int | None = None) -> pathlib.Path:
    processed = pathlib.Path(cfg.data.processed_dir)
    cleaned = processed / CLEANED_NAME
    if not cleaned.exists():
        raise FileNotFoundError(f"{cleaned} missing — run the ingest stage first")

    def texts() -> T.Iterator[str]:
        n = 0
        for doc in iter_cleaned(processed):
            if doc.text:
                yield doc.text
                n += 1
            if (limit if limit is not None else cfg.data.max_docs) and n >= (
                limit if limit is not None else cfg.data.max_docs
            ):
                return

    t0 = time.time()
    tokenizer = train_tokenizer(
        texts(),
        vocab_size=cfg.data.tokenizer_vocab,
        fast=fast,
        save_path=cfg.data.tokenizer_path,
    )
    stats = sample_stats(texts(), tokenizer, n=200)
    stats.update({"seconds": round(time.time() - t0, 1), "trainer": "fast" if fast else "scratch"})
    with (processed / "tokenizer_stats.json").open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    _append_metrics(processed, {"stage": "tokenizer", **stats})
    log.info("tokenizer trained: %s", json.dumps(stats))
    return pathlib.Path(cfg.data.tokenizer_path)


# --------------------------------------------------------------------------- #
# Stage 3: shards
# --------------------------------------------------------------------------- #
def stage_shards(cfg: Config, *, limit: int | None = None) -> dict:
    processed = pathlib.Path(cfg.data.processed_dir)
    if not (processed / CLEANED_NAME).exists():
        raise FileNotFoundError("cleaned.jsonl missing — run ingest first")
    tokenizer = load_tokenizer(cfg.data.tokenizer_path)
    manifest = build_shards(
        iter_cleaned(processed),
        tokenizer,
        processed,
        val_fraction=cfg.data.val_fraction,
        shard_tokens=cfg.data.shard_tokens,
        max_docs=limit if limit is not None else cfg.data.max_docs,
    )
    _append_metrics(processed, {"stage": "shards", **manifest["totals"]})
    return manifest


# --------------------------------------------------------------------------- #
# Stage 4: clustering
# --------------------------------------------------------------------------- #
def stage_cluster(cfg: Config, *, max_docs: int = 2000) -> dict:
    processed = pathlib.Path(cfg.data.processed_dir)
    ccfg = cfg.data.cluster
    if not ccfg.enabled:
        log.info("clustering disabled in config — skipping")
        return {}
    if not (processed / CLEANED_NAME).exists():
        raise FileNotFoundError("cleaned.jsonl missing — run ingest first")

    docs = load_cleaned(processed, limit=max_docs)
    if len(docs) < 8:
        raise ValueError(f"only {len(docs)} cleaned docs — need >= 8 to cluster")

    tokenizer = load_tokenizer(cfg.data.tokenizer_path)
    model, history = train_contrastive(docs, tokenizer, cfg)
    vectors = embed_documents(model, docs, tokenizer, batch_size=ccfg.batch_size)
    labels = cluster_embeddings(vectors, ccfg.k, seed=cfg.project.seed)
    save_clusters(processed, labels, docs, vectors)
    save_encoder(model, processed / "contrastive_encoder.pt")
    with (processed / "contrastive_history.json").open("w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    summary = {
        "docs": len(docs),
        "clusters": int(len(set(labels.tolist()))),
        "dim": int(vectors.shape[1]),
        "final_loss": history[-1]["loss"] if history else None,
        "final_positives_cosine": history[-1]["positives_cosine"] if history else None,
    }
    _append_metrics(processed, {"stage": "cluster", **summary})
    return summary


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
ALL_STAGES = ("ingest", "tokenizer", "shards", "cluster")


def run_pipeline(cfg: Config, stages: T.Sequence[str] = ALL_STAGES, *, limit: int | None = None,
                 fast_tokenizer: bool = True, cluster_docs: int = 2000) -> dict:
    """Run the requested stages in order; returns a {stage: result} summary."""
    results: dict[str, T.Any] = {}
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise ValueError(f"unknown stages {unknown}; choose from {list(ALL_STAGES)}")
    for stage in stages:
        log.info("=== stage: %s ===", stage)
        t0 = time.time()
        if stage == "ingest":
            results[stage] = str(stage_ingest(cfg, limit=limit))
        elif stage == "tokenizer":
            results[stage] = str(stage_tokenizer(cfg, fast=fast_tokenizer, limit=limit))
        elif stage == "shards":
            results[stage] = stage_shards(cfg, limit=limit)
        elif stage == "cluster":
            results[stage] = stage_cluster(cfg, max_docs=cluster_docs)
        log.info("=== stage %s finished in %.1fs ===", stage, time.time() - t0)
    return results


def main(argv: T.Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MiniMind data pipeline")
    parser.add_argument("--config", default="configs/minimind_125m.yaml")
    parser.add_argument("--stages", default=",".join(ALL_STAGES),
                        help=f"comma-separated subset of {list(ALL_STAGES)}")
    parser.add_argument("--limit", type=int, default=None,
                        help="max documents to ingest (smoke runs)")
    parser.add_argument("--cluster-docs", type=int, default=2000)
    parser.add_argument("--scratch-tokenizer", action="store_true",
                        help="use the from-scratch BPE trainer (slow, educational)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    run_pipeline(
        cfg,
        stages,
        limit=args.limit,
        fast_tokenizer=not args.scratch_tokenizer,
        cluster_docs=args.cluster_docs,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
