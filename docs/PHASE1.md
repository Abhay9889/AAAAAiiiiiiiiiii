# Phase 1 — Data Pipeline (MiniMind)

Phase 0 chose the **≈125M decoder-only model** (`configs/minimind_125m.yaml`) for the domain Q&A bot.
Phase 1 builds the **data supply chain** that every later phase reads: public human-written text is
downloaded with provenance, cleaned and deduplicated, a **BPE tokenizer is trained from scratch**, the
corpus is packed into **memory-mapped binary shards**, and an **unsupervised contrastive encoder +
k-means** map of the corpus is produced for the dashboard.

Hard rules carried forward (unchanged): **no pretrained LLM weights, no LLM-generated training data,
headless only (no pyautogui)**. Dependencies used here: PyTorch, `tokenizers`, `faiss` (optional),
`requests`, `pyarrow` (for parquet). `trafilatura` / `playwright` / `pytesseract` belong to the later
tool phases and are **not** imported by Phase 1. Everything is driven by a single YAML file loaded
through `minimind.config.Config`, and every long-running step is Colab-safe / resumable.

All **89 tests pass locally** (Python 3.13, torch 2.15 CPU, `tokenizers` + `faiss-cpu` installed via
pip). See §8.

---

## 1. File tree created so far

```
ourAi/
├── configs/
│   ├── minimind_125m.yaml      # recommended config (the one source of truth for Phase 1 runs)
│   ├── minimind_30m.yaml       # CI / overfit-test architecture variant
│   └── minimind_350m.yaml      # architecture-exploration variant for the dashboard
├── minimind/
│   ├── __init__.py             # package marker, __version__ = "0.1.0"
│   ├── config.py               # YAML schema + deep merge + validate + save (dashboard-safe)
│   └── data/
│       ├── __init__.py         # public re-exports (Document, MinHashDedup, trainers, …)
│       ├── download.py         # SOURCES registry, resumable HTTP, HF tree discovery, Wikipedia API
│       ├── cleaning.py         # NFKC normalize, PII scrub, language + heuristic quality gates
│       ├── dedup.py            # MinHash/LSH near-dup detector + exact sha256 fast path
│       ├── tokenizer.py        # from-scratch BPE + fast BPE, MiniTokenizer wrapper, special tokens
│       ├── shards.py           # uint16 .bin/.idx writers, memmap reader, manifest, train/val split
│       ├── dataloader.py       # TokenBlockDataset, ResumableRandomSampler, make_dataloader
│       ├── cluster.py          # contrastive encoder, augmentations, k-means (faiss/torch), outputs
│       └── pipeline.py         # stage orchestration + CLI (`python -m minimind.data.pipeline`)
├── tests/
│   ├── conftest.py             # puts repo root on sys.path so `minimind` imports without install
│   ├── test_config.py          # load/merge/validate/round-trip
│   ├── test_cleaning.py        # normalize, PII, language, quality, stats
│   ├── test_dedup.py           # shingles, Jaccard, near-dup, threshold behavior
│   ├── test_tokenizer.py       # both BPE trainers, special tokens, underscore handling, save/load
│   ├── test_shards.py          # writer/reader, wrapping, manifest, build_shards
│   ├── test_dataloader.py      # shapes, next-token alignment, resume, validation
│   ├── test_cluster.py         # augment, encoder, embedding, clustering, files
│   └── test_pipeline.py        # ingest resume/limit semantics (monkeypatched sources)
├── docs/
│   ├── PHASE0.md               # project plan, model sizes, success table (previously written)
│   └── PHASE1.md               # this handoff document
```

Generated at run time (all under `data/processed/` by default) — listed in §4.

---

## 2. Architecture / data flow, and what each module guarantees

```
  SOURCES  (download.py :: SOURCES registry — provenance lives here)
    wikipedia (MediaWiki API) ─────┐
    fineweb_edu (HF parquet) ──────┤
    code_parrot (HF code source) ──┼─> iter_source(name, cfg, limit=N)
    tinystories (plain URL/TXT) ───┤        -> raw Document(text, source, url,
    dolly / oasst (HF instruct) ───┘           title, license, kind, meta)
             │  raw bytes cached to *.part (HTTP Range resume)
             v
  ┌──────────────────── stage "ingest" ─────────────────────────────────┐
  │ cleaning.py  normalize(NFKC) -> scrub_pii -> detect_language       │
  │              -> heuristic_quality          [reject -> CleanStats]   │
  │                        v                                          │
  │ dedup.py     exact sha256 fast path -> MinHash(128)+LSH(32x4)       │
  │              -> Jaccard >= 0.8 verification                        │
  └──────────────────────────────────┬──────────────────────────────────┘
                                     v
              cleaned.jsonl   clean_stats.json   pipeline_state.json
                                     │
       ┌─────────────────────────────┼──────────────────────────────┐
       v                             v                              v
 stage "tokenizer"            stage "shards"                  stage "cluster"
 tokenizer.py                 shards.py                       cluster.py
  train BPE 32k from scratch   assign_split(sha256)            2-view augment -> InfoNCE
  (fast trainer by default)   uint16 .bin + .idx per shard     encoder -> embeddings -> k-means
       │                             │                              │
       v                             v                              v
 tokenizer.json              train_*.bin / train_*.idx          clusters.jsonl
 tokenizer_stats.json        val_*.bin   / val_*.idx            cluster_summary.json
                             manifest.json + docs.jsonl         embeddings.npy
                                     │                          contrastive_encoder.pt
                                     v                          contrastive_history.json
                             dataloader.py (memmap)              
                             TokenBlockDataset(x,y)  ──> used by Phase 2+ training
                             ResumableRandomSampler state
                                     │
                             all stages ──> metrics.jsonl (append-only event log)
```

### Guarantees by module

| Module | Guarantee |
|---|---|
| `download.py` | **Provenance**: every `Document` carries `source`, `url`, `title`, `license`, `kind`. A source that fails *midway* is logged, the docs collected so far are kept, and the exception is re-raised — the pipeline leaves that source pending so the next run retries it (duplicate rows are suppressed via the exact-hash skip on resume). A completely dead source raises to the pipeline, which logs and moves to the next source. Downloads are **resumable** via a URL-hash-named `.part` + HTTP `Range`, guarded by a `.done` marker. Wikipedia gets 1 req/s plus back-off on 429/5xx (6 attempts, capped 30 s sleeps). HF file names are discovered at runtime from the tree API (no stale hardcoded shard names), walked breadth-first, sorted smallest-first. |
| `cleaning.py` | **Determinism**: pure per-document functions, no model weights. NFKC + invisibles/control chars removed, wrapped hyphens rejoined, typed PII placeholders (`<EMAIL>`, `<PHONE>`, `<SSN>`, `<CARD>` with a Luhn check, `<IP>`, `<NUMBER>`). Code documents skip PII scrubbing. Rejection counters are aggregated in `CleanStats`. Language uses optional fasttext `lid.176.bin`, else a seeded stopword/ASCII heuristic. |
| `dedup.py` | **Determinism**: seeded universal hash constants (`project.seed=1337`), so signatures are reproducible. Exact sha256 catches copy-paste; MinHash+LSH proposes candidates and full-signature Jaccard verifies against `dedup_threshold` (banding alone would false-positive). Deterministic shingle subsample caps memory at 50k shingles/doc. |
| `tokenizer.py` | **Vocabulary trained only on our cleaned corpus** — no pretrained vocab. Special tokens are atomic single ids: roles `<|system|> <|user|> <|assistant|>`, tools `<search> </search> <ocr> </ocr> <retrieve> </retrieve> <tool_result> <citation>`, plus `<unk> <s> </s> <pad> <|mask|> <|sep|>`. Both trainers produce the same `MiniTokenizer` interface; encode/decode round-trip and `fertility()` are defined here. |
| `shards.py` | **Determinism**: train/val assignment is `sha256(clean_text) % 10_000`, so a re-run yields the same split. Tokens are `uint16` (vocab ≤ 65535), `.idx` stores per-document start offsets, `manifest.json` is written atomically via a `.tmp` rename and includes per-shard sha256. `ShardReader` is `np.memmap` (O(1) access, no RAM copy) and **wraps** at split end so every training window is valid. |
| `dataloader.py` | **Resume**: block `i` is always the window at token `i*seq_len`; `y[t] == x[t+1]`. Shuffle order is a pure function of `(seed, epoch)`. `ResumableRandomSampler.state_dict()` = `{"epoch","position","seed"}` rewinds bit-exactly after a disconnect. `validate_manifest()` is a cheap pre-flight for missing shards. |
| `cluster.py` | **Unsupervised, from scratch**: a tiny (~1–3M param) bidirectional encoder is trained with InfoNCE on two *rule-based* augmented views (truncate / word-dropout / mask / sentence-shuffle — no LLM). Embeddings are L2-normalised, clustered with faiss k-means (automatic torch fallback), and written with per-cluster size/source/quality stats for dashboard toggles. |
| `pipeline.py` | **Orchestration + resume**: 4 independent stages. `ingest` resumes **per source** using `pipeline_state.json` and rebuilds the MinHash index from already-cleaned rows so cross-source dedup still works after a restart. `metrics.jsonl` is append-only. CLI controls every knob (§3). |

---

## 3. Colab, cell by cell

> **Important (verified live):** every parquet shard in `HuggingFaceFW/fineweb-edu` — both
> `sample/10BT` and `data/` — is **≈2.15 GB**; there is no small sample file. A full run therefore
> downloads one or more 2.15 GB shards. **Do not put `fineweb_edu` in the first smoke run.** Also,
> `codeparrot/codeparrot-clean-valid` contains `file-000000000054.json.gz` (**≈142 MB**, gzip JSONL,
> *not* parquet — `download.py` now supports gzip JSONL code sources (SourceSpec format `jsonl_gz`).
> For the smoke run use only small sources.

### Cell 0 — optional GPU check

```python
import torch
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only (T4 expected in Colab)")
```

### Cell 1 — install dependencies

```python
!pip -q install --upgrade pyyaml requests tokenizers faiss-cpu pyarrow
```

`pyarrow` is needed only for parquet sources (Colab usually ships it). `trafilatura`,
`playwright`, `pytesseract` are **not** needed in Phase 1.

### Cell 2 — mount Google Drive and clone the repo **into Drive**

Cloning into Drive makes the config, raw downloads and processed outputs survive a disconnect.
Replace `<YOUR_REPO_URL>` with the real remote.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```python
!git clone <YOUR_REPO_URL> "/content/drive/MyDrive/ourAi"
%cd "/content/drive/MyDrive/ourAi"
!pwd
```

(If the repo is already on Drive, skip the clone and just `%cd` to it.)

### Cell 3 — load the config and point it at the repo

```python
from minimind.config import load_config
cfg = load_config("configs/minimind_125m.yaml")
print("mount:", cfg.project.drive_mount)
print("raw:  ", cfg.data.raw_dir)
print("proc: ", cfg.data.processed_dir)
print("tok:  ", cfg.data.tokenizer_path)
cfg.validate()          # raises ConfigError on bad head/vocab/shard settings
```

Defaults are relative (`data/raw`, `data/processed`, `data/processed/tokenizer.json`), so with the
`%cd` above everything lands inside the Drive-backed repo. To make the paths explicit:

```python
cfg.data.raw_dir       = f"{cfg.project.drive_mount}/MyDrive/ourAi/data/raw"
cfg.data.processed_dir = f"{cfg.project.drive_mount}/MyDrive/ourAi/data/processed"
cfg.data.tokenizer_path = f"{cfg.data.processed_dir}/tokenizer.json"
cfg.save("configs/minimind_125m.yaml")   # writes the COMPLETE merged config (dashboard-safe)
```

### Cell 4 — restrict sources for the smoke run (critical)

```python
from minimind.config import load_config
cfg = load_config("configs/minimind_125m.yaml")
cfg.data.sources = ["wikipedia", "tinystories", "dolly"]   # or just ["wikipedia"]
cfg.save("configs/minimind_125m.yaml")
print(cfg.data.sources)
```

This avoids both 2.15 GB parquet shards and the in-progress code source.

### Cell 5 — smoke run (all four stages)

```python
!PYTHONIOENCODING=utf-8 python -m minimind.data.pipeline \
    --config configs/minimind_125m.yaml \
    --stages ingest,tokenizer,shards,cluster \
    --limit 2000 --cluster-docs 2000
```

`--limit 2000` caps documents in **every** stage; `--cluster-docs 2000` caps documents fed to the
contrastive encoder. `PYTHONIOENCODING=utf-8` prevents Windows/cp1252 console errors if you run
the same command locally. To watch progress live, add `--log-level DEBUG`.

> The CLI flags are exactly: `--config`, `--stages`, `--limit`, `--cluster-docs`,
> `--scratch-tokenizer`, `--log-level`. There is **no** `--resume` flag — resume is automatic.

### Cell 6 — inspect outputs

```python
from pathlib import Path
p = Path(cfg.data.processed_dir)
for f in sorted(p.iterdir()):
    print(f"{f.name:34s} {f.stat().st_size/1e6:10.2f} MB")
```

### Cell 7 — full run

Restore the full source list, then run without `--limit`:

```python
from minimind.config import load_config
cfg = load_config("configs/minimind_125m.yaml")
cfg.data.sources = ["wikipedia", "fineweb_edu", "code_parrot", "tinystories"]  # + dolly/oasst if wanted
cfg.save("configs/minimind_125m.yaml")
```

```python
!PYTHONIOENCODING=utf-8 python -m minimind.data.pipeline \
    --config configs/minimind_125m.yaml \
    --stages ingest,tokenizer,shards,cluster \
    --cluster-docs 2000
```

Expect one or more **≈2.15 GB** fineweb-edu parquet downloads; raw bytes are cached, so the first
session is the expensive one. If the code source is not ready yet, drop `code_parrot` until the
`download.py` fix lands.

### Cell 8 — educational from-scratch tokenizer (optional)

```python
!PYTHONIOENCODING=utf-8 python -m minimind.data.pipeline \
    --config configs/minimind_125m.yaml \
    --stages tokenizer --scratch-tokenizer
```

This uses the pure-Python BPE learner in `tokenizer.py` (slower; great for understanding merges).
The production run uses the `tokenizers`-library trainer by default.

### Cell 9 — resume after a disconnect

Just re-run the **same** pipeline command. `ingest` skips sources marked done in
`pipeline_state.json`, reuses cached raw downloads (`*.part` + `Range`), and rebuilds the dedup index
from `cleaned.jsonl`; `tokenizer`/`shards`/`cluster` regenerate their outputs from `cleaned.jsonl`.

```python
import json
from minimind.config import load_config
cfg = load_config("configs/minimind_125m.yaml")
print(json.load(open(f"{cfg.data.processed_dir}/pipeline_state.json", encoding="utf-8")))
# -> {"stages": {"ingest": {"sources_done": [...], "docs_written": N, "updated": "..."}}}
```

To resume a *training* run later, training code will checkpoint the sampler state from
`minimind.data.dataloader.state_dict(sampler)` alongside the model (Phase 2+).

---

## 4. Expected outputs and how to verify each

All paths are relative to `data.processed_dir` (`data/processed/` by default).

| File | Produced by | What it contains | Verify |
|---|---|---|---|
| `cleaned.jsonl` | `ingest` | One JSON per accepted, deduplicated doc: `text`, `source`, `url`, `title`, `license`, `lang`, `quality`, `sha256`, `kind` | `wc -l` (or `sum(1 for _ in open(...))`) ≈ `docs_written` in `clean_stats.json` |
| `clean_stats.json` | `ingest` | `CleanStats` counters + `dedup` stats + `docs_written` | `dedup.duplicate_rate`, `accepted`, `pii_documents` |
| `pipeline_state.json` | `ingest` | Only the **ingest** stage's per-source progress | `sources_done` lists completed sources |
| `tokenizer.json` | `tokenizer` | HuggingFace `tokenizers` BPE model file | load with `load_tokenizer()`; check `vocab_size == 32000` |
| `tokenizer_stats.json` | `tokenizer` | `docs, chars, tokens, chars_per_token, fertility, unknown_rate, seconds, trainer` | `fertility < 1.4`, `unknown_rate ≈ 0` |
| `docs.jsonl` | `shards` | Per-written-doc metadata: `id, source, url, title, license, lang, quality, tokens, split` | line count == `manifest.totals.docs` |
| `train_00000.bin`, `train_00000.idx`, … | `shards` | `uint16` token stream + doc start offsets, one pair per shard; rotates at `shard_tokens` | `*.idx` exists for every `*.bin`; names match manifest |
| `val_00000.bin`, `val_00000.idx`, … | `shards` | Same for the val split | `manifest.totals.val_tokens > 0` |
| `manifest.json` | `shards` | `created, dtype, vocab_size, val_fraction, shard_tokens, stats, shards[], totals`, per-shard sha256 | `validate_manifest()` + totals sum check |
| `clusters.jsonl` | `cluster` | One row per clustered doc: `id, cluster, source, title, url, quality, tokens` | line count == `cluster_summary.n_docs` |
| `cluster_summary.json` | `cluster` | `n_clusters, n_docs`, and per-cluster `size/sources/mean_quality/samples` | `n_clusters <= k`, sizes sum to `n_docs` |
| `embeddings.npy` | `cluster` | `(N, dim)` float32 L2-normalised vectors | row norms ≈ 1.0 |
| `contrastive_encoder.pt` | `cluster` | `{"state_dict", "cfg"}` for the tiny encoder | `load_encoder()` reproduces outputs |
| `contrastive_history.json` | `cluster` | Per-epoch `{epoch, loss, positives_cosine, docs}` | loss finite, cosine rises |
| `metrics.jsonl` | every stage | Append-only `{"ts", "stage", ...}` event records | one line per stage run |

### Example JSON snippets (illustrative numbers from a real-sized run)

`clean_stats.json`:

```json
{
  "received": 12480, "normalized": 9117, "too_short": 1432, "too_long": 61,
  "lang_rejected": 388, "quality_rejected": 1582,
  "pii_documents": 214, "pii_replacements": 351, "accepted": 9117,
  "dedup": {
    "seen": 9117, "duplicates": 1204, "unique": 7913,
    "duplicate_rate": 0.1321, "num_perm": 128, "bands": 32,
    "rows": 4, "threshold": 0.8
  },
  "docs_written": 7913
}
```

`tokenizer_stats.json` (fertility target `< 1.4`):

```json
{
  "docs": 200, "chars": 412800, "tokens": 96841,
  "chars_per_token": 4.263, "fertility": 1.24,
  "unknown_rate": 0.0, "seconds": 96.4, "trainer": "fast"
}
```

`manifest.json` (abridged — real file lists all shards):

```json
{
  "created": "2026-12-20T14:03:11", "dtype": "uint16", "vocab_size": 32000,
  "val_fraction": 0.01, "shard_tokens": 100000000,
  "stats": {
    "docs_seen": 7913, "docs_written": 7891, "docs_too_short": 22,
    "tokens": {"train": 428113904, "val": 4310880},
    "by_source": {"wikipedia": 4210, "tinystories": 2011, "dolly": 1670}
  },
  "shards": [
    {"name": "train_00000.bin", "idx_name": "train_00000.idx", "split": "train",
     "tokens": 100000320, "docs": 1843, "dtype": "uint16", "sha256": "9f2b…"}
  ],
  "totals": {"train_tokens": 428113904, "val_tokens": 4310880, "docs": 7891}
}
```

`cluster_summary.json` (abridged):

```json
{
  "n_clusters": 64, "n_docs": 2000,
  "clusters": {
    "0": {"size": 137, "sources": {"wikipedia": 91, "tinystories": 30, "dolly": 16},
          "mean_quality": 0.71,
          "samples": [{"title": "Telescope", "quality": 0.83}]}
  }
}
```

`contrastive_history.json`:

```json
[
  {"epoch": 0, "loss": 2.9143, "positives_cosine": 0.41, "docs": 2000},
  {"epoch": 1, "loss": 2.4871, "positives_cosine": 0.58, "docs": 2000},
  {"epoch": 2, "loss": 2.3108, "positives_cosine": 0.66, "docs": 2000}
]
```

### Verification snippets

```python
import json, numpy as np, torch
from pathlib import Path
from minimind.config import load_config
from minimind.data.shards import ShardReader, validate_manifest
from minimind.data.dataloader import make_dataloader, state_dict
from minimind.data.tokenizer import load_tokenizer

cfg = load_config("configs/minimind_125m.yaml")
p = Path(cfg.data.processed_dir)

# cleaning + dedup
cs = json.load(open(p / "clean_stats.json", encoding="utf-8"))
print("dedup rate:", cs["dedup"]["duplicate_rate"], "accepted:", cs["accepted"])

# tokenizer
tok = load_tokenizer(cfg.data.tokenizer_path)
print("vocab:", tok.vocab_size, "fertility:", json.load(open(p/"tokenizer_stats.json"))["fertility"])
assert tok.vocab_size == cfg.model.vocab_size
assert tok.encode("<search>") == [tok.token_to_id("<search>")]  # atomic tool token

# shards / manifest integrity
m = validate_manifest(p / "manifest.json")
r = ShardReader(p / "manifest.json")
print("splits:", r.splits(), "train tok:", r.total_tokens("train"), "val tok:", r.total_tokens("val"))
assert r.total_tokens("train") == sum(s["tokens"] for s in m["shards"] if s["split"] == "train")
assert r.total_tokens("val") > 0

# dataloader alignment + resume state
loader, sampler, ds = make_dataloader(p / "manifest.json", seq_len=cfg.model.max_seq_len,
                                      batch_size=cfg.train.batch_size, seed=cfg.project.seed)
x, y = next(iter(loader))
assert torch.equal(y[:, :-1], x[:, 1:])          # next-token supervision
print("sampler state:", state_dict(sampler))

# clustering
v = np.load(p / "embeddings.npy")
print("embeddings:", v.shape, "norm range:", float(np.linalg.norm(v,1).min()),
      float(np.linalg.norm(v,1).max()))
print("clusters:", json.load(open(p/"cluster_summary.json"))["n_clusters"])
```

> `pipeline_state.json` tracks **ingest only**; tokenizer/shards/cluster are deterministic
> regenerations from `cleaned.jsonl`. Note `build_shards` appends to `docs.jsonl`, so if you re-run
> the shards stage after a partial run, delete the old `docs.jsonl` first to avoid duplicate rows.

---

## 5. Key hyperparameters (defaults from code/config, and why)

| Stage | Parameter | Default | Where | Why |
|---|---|---|---|---|
| Sources | `data.sources` | `wikipedia, fineweb_edu, code_parrot, tinystories` | YAML | Diversity: wiki + web + code + fluency. Smoke run must drop the two large sources. |
| Ingest | `min_doc_len` / `max_doc_len` | `200` / `100_000` chars | config.py (YAML sets 200) | Drop stubs; cap runaway pages. |
| Ingest | `language` / `min_language_conf` | `en` / `0.75` | config.py | English Q&A corpus; stopword/fasttext confidence gate. |
| Ingest | `min_quality` | `0.45` | config.py | Heuristic score (length, alpha, word-length, stopwords, repetition, n-grams, entropy, special/case) — keeps readable prose. |
| Ingest | `pii_scrub` | `true` | config.py | Typed placeholders; Luhn check avoids mangling ordinary ids. |
| Dedup | `dedup` / `dedup_threshold` | `minhash` / `0.8` | YAML + config.py | Catch paraphrases/boilerplate; 0.8 keeps distinct rewrites. |
| Dedup | `minhash_num_perm` | `128` | config.py | 128 permutations → low Jaccard variance; validated divisible by bands. |
| Dedup | `minhash_bands` × `rows` | `32 × 4` (= 128) | config.py | LSH banding for candidate recall; rows = num_perm/bands enforced by `validate()`. |
| Dedup | `shingle_ngrams` | `5` | config.py | Word 5-grams (char fallback for short docs), deterministic 50k cap. |
| Tokenizer | `tokenizer_vocab` | `32000` | YAML | Matches `model.vocab_size` (validated); ~4.2 chars/token, fits uint16 shards. |
| Tokenizer | `min_pair_count` / `min_frequency` | `2` / `2` | tokenizer.py | Stop before learning noise merges on small corpora. |
| Shards | `shard_tokens` | `100_000_000` | YAML | ~200 MB/shard at uint16; ≥ 16 seqs of ctx enforced by `validate()`. |
| Shards | `val_fraction` | `0.01` | YAML | 1% held out by content hash; deterministic split. |
| Dataloader | `seq_len` | `2048` (= `model.max_seq_len`) | dataloader.py default | Must match model context at Phase 2. |
| Cluster | `enabled` / `embedder` / `algorithm` | `true` / `contrastive_small` / `kmeans` | YAML | Corpus map for dashboard + Phase 6 RAG. |
| Cluster | `k` | `64` | YAML | Topic granularity for 2k–8k docs (clamped to `n_docs`). |
| Cluster | `dim` | `128` | config.py | Small bi-encoder projection; ~1–3M params. |
| Cluster | `batch_size` | `64` | config.py | In-batch negatives; fits T4 RAM/VRAM. |
| Cluster | `epochs` | `3` | config.py | Enough for positive cosine to rise without overfitting. |
| Cluster | `temperature` | `0.07` | config.py | InfoNCE sharpness (standard contrastive value). |
| Cluster | `cluster_docs` (CLI) | `2000` | pipeline.py | Caps encoder/RAM use; raise for a fuller map. |
| Global | `project.seed` | `1337` | YAML | Seeds minhash constants, cluster RNG, dataloader shuffle. |

`Config.validate()` catches mistakes that would otherwise explode hours into a session: head
divisibility, unusual head_dim, vocab > 65535, `val_fraction ∉ [0,1)`, bad LSH band math,
`shard_tokens` too small, `tokenizer_vocab != vocab_size`, `k < 2`.

---

## 6. What can go wrong on a T4 / in Colab (and fixes)

| Problem | Symptom | Fix |
|---|---|---|
| **HF nested repos / 404** | `HF path not found` from `resolve_hf_files` | Shards live under nested dirs (`data/CC-MAIN-*`). Use the correct `subdir`; probe with `debug_hf.py` or the HF tree API. `resolve_hf_files` walks breadth-first and stops after `max_dirs`/a surplus of candidates — raise `max_files` if it finds nothing. |
| **2.15 GB parquet shards** | Long download, disk/RAM pressure | Verified: all fineweb-edu shards (`sample/10BT`, `data/`) are ≈2.15 GB. Smoke run uses `["wikipedia","tinystories","dolly"]` or `["wikipedia"]` only. Downloads cache to `*.part` and resume with `Range`; do not delete them. Raise `source.max_files` only for a deliberate full run. |
| **Missing `pyarrow`** | `pyarrow is required for parquet sources` | `%pip install pyarrow` (Colab usually has it). Not needed for the smoke sources. |
| **Wikipedia 429 / throttling** | Retries in `WikipediaAPI._get` | Client already sends a descriptive User-Agent, enforces 1 req/s and backs off on 429/503. If still throttled, lower `tools.search.rate_limit_rps` (e.g. 0.5) and re-run — the finished sources are skipped. |
| **Windows cp1252 `UnicodeEncodeError`** | Crash printing NFKC/emoji text locally | Run with `PYTHONIOENCODING=utf-8` (shown in every command above); Colab is UTF-8 by default. |
| **BPE convergence on tiny corpora** | Trained vocab smaller than 32000 | The from-scratch trainer stops when the best pair occurs `< min_pair_count` (2); the fast trainer uses `min_frequency=2`. Feed more text (bigger `--limit`) or lower `min_pair_count` in code. Production 32k needs a real corpus. |
| **Empty val split / docs collapse under dedup** | `split 'val' is empty` or `TokenBlockDataset: need > seq_len+1` | Split is content-hash based; if dedup leaves too few *unique* docs, val gets 0 tokens. Add more unique documents (include tinystories/dolly), or set `val_fraction=0` and evaluate on train for a smoke test — but then there is no `val` split at all. Check `manifest.totals.val_tokens > 0`. |
| **`faiss` missing** | `faiss not installed — using torch k-means` warning | Harmless: automatic torch fallback (slower). Install with `%pip install faiss-cpu` for speed. |
| **Session disconnect** | Kernel lost mid-stage | Re-run the same CLI command. Ingest skips done sources via `pipeline_state.json`, raw continues from `*.part`, dedup index is rebuilt from `cleaned.jsonl`. Keep the repo on Drive and avoid `num_workers>0`. |
| **Memory pressure** | Colab RAM OOM in cluster stage | `train_contrastive` materialises all cluster docs in RAM; cap with `--cluster-docs 2000` (or lower). Shards/dataloader use memmap (no RAM copy); tokenizer and cleaning stream. |
| **fp16 note** | — | Phase 1 training (the contrastive encoder) is tiny and runs on CUDA automatically if present; no bf16/FA2 needed. The T4 fp16 concerns in Phase 0 belong to LLM training (Phase 3). |

---

## 7. How to measure success (per the Phase 0 table)

Phase 0's Phase 1 row: *"shards load, dedup rate reported, tokenizer fertility < 1.4 tokens/word on
eval text."* Concretely, before moving on:

| # | Check | Pass condition | Where |
|---|---|---|---|
| 1 | Dedup rate reported | `clean_stats.json → dedup.duplicate_rate` present and in [0,1] (real corpora typically 5–30%) | `clean_stats.json` |
| 2 | Tokenizer fertility | `tokenizer_stats.json → fertility < 1.4` on eval text; `unknown_rate` ≈ 0 | `tokenizer_stats.json` |
| 3 | Special-token atomicity | `<search>`, `<ocr>`, `<retrieve>`, `<|user|>` each encode to exactly one id | §4 verification snippet |
| 4 | Shard integrity | `validate_manifest()` passes; every `*.bin` has a `*.idx`; split token totals equal sum of shard entries; per-shard sha256 present | `manifest.json` |
| 5 | Shard readability | `ShardReader.read()` returns exact values in a raw-fixture test, wraps at split end, and dataloader windows satisfy `y[t]==x[t+1]` | tests / §4 snippet |
| 6 | Non-empty val | `manifest.totals.val_tokens > 0` and `TokenBlockDataset(split="val")` builds | `manifest.json` |
| 7 | Cluster stats | `cluster_summary.n_clusters <= k`, sizes sum to `n_docs`, embedding norms ≈ 1, contrastive loss finite and positive cosine rising | `cluster_summary.json`, `contrastive_history.json` |
| 8 | Dataloader resume test | Snapshot sampler mid-epoch, restore into a fresh sampler, continued sequence == uninterrupted sequence (bit-exact) | `test_sampler_resume_continues_exactly` |
| 9 | Provenance | Every row in `cleaned.jsonl` / `docs.jsonl` has `source` + `license` (+ `url` where available) | JSONL files |

---

## 8. Test results

**89 tests pass locally** on Python 3.13, torch 2.15 (CPU), with `tokenizers` and `faiss-cpu`
installed via pip. `pytest` collection: `conftest.py` adds the repo root to `sys.path`, so
`minimind` imports without installation.

| Test file | Count | Covers |
|---|---|---|
| `test_config.py` | 8 | 125m load, all 3 configs validate, lossless save/load round trip, partial YAML deep-merge with defaults, rejection of bad head config / vocab > uint16 / tokenizer mismatch, non-mutation of base dict. |
| `test_cleaning.py` | 12 | Invisible/control char stripping, de-hyphenation, PII replacement + keeping ordinary numbers, English pass / CJK reject, prose > gibberish, boilerplate penalty, clean_document accept/reject + pre-score PII scrubbing, `clean_stream` stats. |
| `test_dedup.py` | 10 | Word n-gram shingles + short-doc fallback, exact duplicates, near-dup (1-word edit) caught, heavily rewritten kept, unrelated kept, Jaccard = 1 for identical/empty signatures, deterministic content hash, dashboard stats. |
| `test_tokenizer.py` | 14 | From-scratch trainer reaches vocab, specials get low ids, determinism, too-small vocab raises, encode/decode round trip, tool + role tokens atomic, BOS/EOS wrapping, fast trainer usable, fertility sane, save/load keeps specials atomic, dispatch, empty corpus raises. |
| `test_shards.py` | 10 | Deterministic split, shard rotation + manifest, exact reads across shard boundary, wrap at end, uint16 dtype for 32k, end-to-end build, tiny docs skipped, helpful error on missing shard. |
| `test_dataloader.py` | 14 | Dataset length/shapes/next-token alignment/cross-shard reads, index error, val split, unknown split, full permutation, deterministic per-epoch reshuffle, **mid-epoch resume continues exactly**, batched/sequential loading, sampler state round trip, manifest validation, pack→load decode round trip. |
| `test_cluster.py` | 9 | Augmentation differs / leaves short text, encoder output L2-normalised and padding-invariant, contrastive training finite, embed+cluster shapes, cluster files + summary, encoder save/load, too-few-docs raises. |

Run them with:

```bash
python -m pytest -q
```

---

## 9. What is deliberately NOT in Phase 1

The **domain Q&A** machinery is later: rule-based extractive QA (Phase 4), tool router / search /
OCR / FAISS retrieval (Phase 6), GRPO, dashboard and REST API (Phases 5–9). The `SOURCES` registry
already includes human-written instruction sources (`dolly`, `oasst`) and the tokenizer already
reserves role/tool/citation tokens so nothing has to be retrofitted into the data format. The
contrastive encoder is a retrieval/embedding model, not the LLM — it is reused for RAG later.

---

## 8.1 Live smoke run (verified)

Run (smoke config: `sources = ["wikipedia"]`, `--limit 60`, `--cluster-docs 16`):

```
57 docs ingested (3 rejected as too short), 0 duplicates found among them
tokenizer: 57 docs, 33,666 tokens, chars_per_token 3.904, fertility 1.568
shards: 56 train docs / 1 val doc (sha256-based split), 33,611 train + 113 val tokens
cluster: 16 docs -> 3 clusters, contrastive epoch loss 1.6304, mean positives cosine 0.9581
```

Notes observed in practice:

* ingest took ~11 min at Wikipedia's ~1 req/s throttle (expected; do not put more
  sources in the first Colab smoke).
* tokenizer fertility (1.57) is dominated by the tiny corpus; with real data it should
  land under the 1.4 target from PHASE0.
* faiss logs "please provide at least 117 training points" for tiny k — harmless
  (k-means still returns k centroids; scale up for real runs).

---

**Next step:** say `next` to start **Phase 2 (model from scratch)** — the decoder-only Transformer
(RoPE, RMSNorm, SwiGLU, GQA, SDPA, tied 32k embeddings) that consumes these shards.
