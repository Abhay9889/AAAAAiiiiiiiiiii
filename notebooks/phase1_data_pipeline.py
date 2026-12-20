"""Phase 1 — Data pipeline walkthrough (Colab-ready, Jupytext `# %%` notebook).

Run top-to-bottom, cell by cell. No pretrained LLM weights and no LLM-generated
data are used anywhere: every source is human-written public text, the BPE
tokenizer and the contrastive encoder are both trained from scratch on that text.

Cells
-----
 1. pip installs (torch is preinstalled in Colab; T4 has no bf16)
 2. clone/copy the repo into Colab, cd into it, fix sys.path
 3. mount Google Drive, set project.drive_mount, copy configs to Drive
 4. load/inspect the YAML, optionally edit it, save a smoke config
 5. smoke run of all four stages via the CLI (limit 2000, cluster-docs 32)
 6. inspect outputs (clean/tokenizer stats, manifest totals, clusters, docs)
 7. tokenizer sanity (encode/decode, atomic special tokens, fertility)
 8. dataloader sanity (batch shape, y == x shifted, sampler resume state)
 9. inspect clusters (clusters.jsonl, cluster_summary.json, sample titles)
10. full-run instructions + expected durations
11. troubleshooting cheat sheet
"""

# %% 
# --- Cell 1: pip installs ---
# Colab already ships torch, numpy and pyarrow, but install the rest explicitly
# so the notebook is reproducible. NOTE: the free T4 GPU has NO bf16 support —
# keep train.precision = "fp16" in the config (Config.validate warns on bf16).
!pip install -q tokenizers faiss-cpu pyarrow pyyaml requests trafilatura tqdm

import torch, sys
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "| device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
print("T4 note: bf16 is unsupported — precision stays 'fp16'.")

# %% 
# --- Cell 2: clone/copy the repo into Colab and cd into it ---
# Replace REPO_URL with your own remote. If you already copied the project into
# Drive, comment out the git clone and use the `cp -r` line instead.
REPO_URL = "https://github.com/YOUR_ACCOUNT/minimind.git"   # <-- edit me
REPO_DIR = "/content/minimind"

#!git clone {REPO_URL} {REPO_DIR}
#!cp -r "/content/drive/MyDrive/minimind" {REPO_DIR}   # alternative: restore from Drive

import os, pathlib, sys
if not pathlib.Path(REPO_DIR, "minimind").exists():
    raise SystemExit(f"repo not found at {REPO_DIR} — run the clone/copy line above first")
sys.path.insert(0, REPO_DIR)          # so `import minimind...` works in this kernel
os.chdir(REPO_DIR)                    # CLI subprocesses inherit this cwd (repo root)
print("working directory:", os.getcwd())
print("running from repo root means no PYTHONPATH export is needed for `python -m minimind...`.")

# %% 
# --- Cell 3: mount Google Drive, set project.drive_mount, back up configs ---
from google.colab import drive
DRIVE = "/content/drive"
drive.mount(DRIVE)

# Persist the mount point into the config so every phase agrees on where Drive is.
from minimind.config import Config
BASE_CONFIG = "configs/minimind_125m.yaml"
_c = Config.load(BASE_CONFIG)
_c.project.drive_mount = DRIVE + "/MyDrive"
_c.save(BASE_CONFIG)

# Copy configs to Drive so a disconnected session can restore them.
!mkdir -p "{DRIVE}/MyDrive/minimind/configs"
!cp -r configs/. "{DRIVE}/MyDrive/minimind/configs/"
print("drive_mount =", _c.project.drive_mount)
print("configs backed up to", DRIVE + "/MyDrive/minimind/configs/")

# %% 
# --- Cell 4: load/inspect YAML, optionally edit it, save a smoke config ---
from minimind.config import Config
CONFIG = "configs/minimind_125m.yaml"
cfg = Config.load(CONFIG)

print("project :", cfg.project.name, "| seed", cfg.project.seed, "| drive", cfg.project.drive_mount)
print("model   : d_model", cfg.model.d_model, "layers", cfg.model.n_layers,
      "vocab", cfg.model.vocab_size, "seq", cfg.model.max_seq_len)
print("train   :", cfg.train.stage, cfg.train.precision,
      "batch", cfg.train.batch_size, "x accum", cfg.train.grad_accum)
print("data    : sources", cfg.data.sources)
print("          tokenizer_vocab", cfg.data.tokenizer_vocab, "dedup", cfg.data.dedup,
      "shard_tokens", cfg.data.shard_tokens, "val_fraction", cfg.data.val_fraction)
print("cluster :", cfg.data.cluster)

# IMPORTANT — smoke config deliberately AVOIDS the multi-GB parquet sources.
# Every fineweb-edu shard (sample/10BT, sample/100BT, data/) is ~2.15 GB and
# codeparrot-clean-valid ships a .json.gz, not parquet. Keep them out of the
# smoke run; add exactly ONE real shard later for a full run (see Cell 11).
SMOKE_CONFIG = "configs/smoke_125m.yaml"
smoke = Config.load(CONFIG)
smoke.data.sources = ["wikipedia", "tinystories", "dolly"]   # no fineweb_edu / code_parrot
smoke.data.raw_dir = "data/smoke_raw"                        # isolate smoke downloads
smoke.data.processed_dir = "data/smoke_processed"            # isolate smoke outputs
smoke.data.tokenizer_path = "data/smoke_processed/tokenizer.json"
smoke.data.cluster.k = 8                                     # tiny k for 32 docs
smoke.data.cluster.epochs = 2
smoke.save(SMOKE_CONFIG)
PROCESSED_DIR = smoke.data.processed_dir
print("saved smoke config ->", SMOKE_CONFIG, "| processed_dir =", PROCESSED_DIR)
print("expect: all four stages to finish in a few minutes on the reduced sources.")

# %% 
# --- Cell 5: smoke run of all four stages (CLI via subprocess) ---
import subprocess, sys, time
cmd = [
    sys.executable, "-m", "minimind.data.pipeline",
    "--config", SMOKE_CONFIG,
    "--stages", "ingest,tokenizer,shards,cluster",
    "--limit", "2000",          # fast first pass
    "--cluster-docs", "32",     # only 32 docs go into the topic map
    # "--scratch-tokenizer",   # uncomment for the slow, educational BPE learner
]
print("running:", " ".join(cmd))
t0 = time.time()
res = subprocess.run(cmd, cwd=os.getcwd(), check=False)
print("exit code:", res.returncode, "| elapsed: %.1fs" % (time.time() - t0))
if res.returncode:
    print("non-zero exit — see the log above; re-run just the failed stage with --stages <stage>.")
else:
    print("expect: cleaned.jsonl, tokenizer.json, manifest.json and clusters.jsonl under",
          PROCESSED_DIR)

# %% 
# --- Cell 6: inspect outputs ---
import json, pathlib
from pprint import pprint
from minimind.data.pipeline import load_cleaned
P = pathlib.Path(PROCESSED_DIR)

def show(name):
    path = P / name
    print(f"\n===== {name} ({'exists' if path.exists() else 'MISSING'}) =====")
    if path.exists():
        pprint(json.loads(path.read_text(encoding="utf-8")))

show("clean_stats.json")       # received / accepted / rejected / PII / dedup counters
show("tokenizer_stats.json")   # chars_per_token, fertility, unknown_rate

manifest = json.loads((P / "manifest.json").read_text(encoding="utf-8"))
print("\n===== manifest totals =====")
pprint(manifest["totals"])     # train_tokens, val_tokens, docs
print("dtype:", manifest["dtype"], "vocab:", manifest["vocab_size"],
      "shards:", len(manifest["shards"]), "by_source:", manifest["stats"]["by_source"])

summary = json.loads((P / "cluster_summary.json").read_text(encoding="utf-8"))
print("\n===== clusters summary =====")
print("n_clusters:", summary["n_clusters"], "n_docs:", summary["n_docs"])

print("\n===== a few cleaned docs =====")
for d in load_cleaned(P, limit=3):
    print(f"[{d.source}] q={d.quality:.3f} {d.title!r}\n  {d.text[:180]}...")

# %% 
# --- Cell 7: tokenizer sanity ---
from minimind.data.tokenizer import load_tokenizer
tok = load_tokenizer(P / "tokenizer.json")
print("vocab size:", tok.vocab_size, "| bos:", tok.bos_id, "| eos:", tok.eos_id)

sample = "A telescope collects light from distant stars. <search> <|assistant|> hello world"
ids = tok.encode(sample)
print("ids (first 40):", ids[:40], "... total", len(ids))
print("round-trip:", tok.decode(ids)[:140])

for special in ("<search>", "<|assistant|>"):
    tid = tok.token_to_id(special)
    print(f"{special}: id={tid}, single_token={tok.encode(special) == [tid]}")

print("fertility:", round(tok.fertility(sample), 3),
      "(target < 1.4 on full corpus; smoke corpus is small so this may be high)")

# %% 
# --- Cell 8: dataloader sanity ---
from minimind.data.dataloader import make_dataloader, state_dict
# Short seq_len so the smoke shards still yield many blocks.
loader, sampler, dataset = make_dataloader(
    P / "manifest.json", split="train", seq_len=128, batch_size=2,
    seed=cfg.project.seed,
)
x, y = next(iter(loader))
print("x shape:", tuple(x.shape), "| y shape:", tuple(y.shape))
print("y == x shifted by one:", bool(torch.equal(y[:, :-1], x[:, 1:])))

state_before = state_dict(sampler)
_ = next(iter(loader))                       # advance one batch
state_after = state_dict(sampler)
print("sampler before:", state_before)
print("sampler after one batch:", state_after)

# Simulate a checkpoint/resume into a fresh loader.
_, sampler2, _ = make_dataloader(
    P / "manifest.json", split="train", seq_len=128, batch_size=2,
    seed=cfg.project.seed,
)
sampler2.load_state_dict(state_after)
print("sampler after resume:", state_dict(sampler2),
      "-> matches checkpoint:", state_dict(sampler2) == state_after)

# %% 
# --- Cell 9: inspect clusters ---
rows = [json.loads(l) for l in (P / "clusters.jsonl").read_text(encoding="utf-8").splitlines()]
print("clusters.jsonl rows:", len(rows))
print("first row:", rows[0] if rows else None)

for cid, info in list(summary["clusters"].items())[:8]:
    print(f"\ncluster {cid}: size={info['size']} mean_quality={info['mean_quality']} "
          f"sources={info['sources']}")
    for s in info["samples"][:3]:
        print("   -", s["title"])

# %% 
# --- Cell 10: full run + resume instructions ---
print(r"""
FULL RUN (remove --limit; one real, curated source set)
-------------------------------------------------------
Edit a full config (start from configs/minimind_125m.yaml). Add AT MOST ONE
~2.15 GB fineweb-edu shard for a real run; keep code_parrot out until its
.json.gz reader is fixed. Then run from the repo root:

  python -m minimind.data.pipeline \
      --config configs/minimind_125m.yaml \
      --stages ingest,tokenizer,shards,cluster \
      --cluster-docs 2000

  # educational (slow) BPE instead of the fast trainer:
  #   ... --scratch-tokenizer
  # one stage at a time, e.g. just re-pack shards:
  #   ... --stages shards

Checkpoints / state
-------------------
* data/processed/pipeline_state.json : per-stage + per-source progress. A killed
  run RESUMES AT SOURCE LEVEL — finished sources are skipped, and the MinHash
  index is rebuilt from already-cleaned rows so cross-source dedup still works.
  Just re-run the SAME command after a disconnect.
* data/raw/*.part : partial downloads resumed with an HTTP Range header, so a
  2.15 GB shard is never re-downloaded from zero.
* manifest.json is written atomically; .bin/.idx shards + docs.jsonl are the
  packing output. Re-run --stages shards if a run died mid-packing.
* contrastive_encoder.pt + embeddings.npy + clusters.jsonl come from the
  cluster stage; trainer sampler position is saved via dataloader.state_dict().

Expected durations (minimind_125m: 768 d_model, 16 layers, 32k vocab, seq 2048)
-------------------------------------------------------------------------------
* ingest  : wikipedia API ~1-3 min / 1k docs; one 2.15 GB fineweb shard downloads
            in ~2-10 min and parses in ~10-20 min; full corpus ~1-3 h.
* tokenizer: 32k BPE from scratch, ~10-25 min on a large corpus (fast trainer).
             `--scratch-tokenizer` is much slower (educational only).
* shards  : ~5-20 min, mostly tokenisation + sha256 of shard files.
* cluster : ~3-10 min on the T4 for 2000 docs / 3 epochs; ~10-30 min on CPU.
""")

# %% 
# --- Cell 11: troubleshooting cheat sheet ---
print(r"""
# Phase 1 troubleshooting cheat sheet

## Hugging Face nested repos
- fineweb-edu keeps shards under nested `data/CC-MAIN-*/` folders. The loader
  (`resolve_hf_files`) walks the tree breadth-first and stops after a healthy
  surplus of candidates — never hardcode shard filenames.

## ~2.15 GB parquet shards — THE big gotcha
- Verified live: EVERY parquet shard in `HuggingFaceFW/fineweb-edu`
  (`sample/10BT`, `sample/100BT`, and `data/`) is ~2.15 GB. There is NO small
  sample file. Adding `fineweb_edu` to `data.sources` triggers a multi-GB
  download. For a real run, add exactly ONE shard and set `max_files=1`; the
  smoke run above omits it entirely.
- `codeparrot/codeparrot-clean-valid` contains `file-000000000054.json.gz`
  (~142 MB), NOT parquet (a reader fix is in progress). Leave `code_parrot`
  out of sources for now.
- Smoke-safe sources: `wikipedia`, `tinystories`, `dolly` (all small / streamed).

## pyarrow
- Parquet sources need `pyarrow` (`pip install pyarrow`; preinstalled on Colab).
  If fineweb-edu is accidentally enabled without it, the reader raises a clear
  "pyarrow is required" error — just install it or drop the source.

## HTTP 429 / throttling
- Wikipedia and HF can return 429/503. The clients back off exponentially;
  `tools.search.rate_limit_rps` caps Wikipedia at ~1 req/s. Do not remove the
  polite User-Agent or crank the rate up.

## Empty validation split
- With val_fraction=0.01 and a small corpus, the `val` split can be empty and
  `TokenBlockDataset(split="val")` will complain. Use `split="train"` for
  sanity checks, or raise val_fraction / ingest more docs for a real split.

## BPE not converging / high fertility
- On a tiny smoke corpus a 32k vocab will not fully train — fertility > 1.4 is
  expected. Fertility improves with the full corpus. `--scratch-tokenizer` also
  stops early via `min_pair_count`; lower it for small experiments.

## cp1252 UnicodeEncodeError on Windows
- Writing non-ASCII text to a cp1252 console/log can crash with
  `UnicodeEncodeError`. Fix with `PYTHONIOENCODING=utf-8` (PowerShell:
  `$env:PYTHONIOENCODING="utf-8"`), or write files with `encoding="utf-8"` as
  this pipeline already does.
""")
