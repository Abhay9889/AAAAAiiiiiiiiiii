# Phase 0 — Project Plan (MiniMind)

Task: **Domain Q&A bot** (answer questions over public web/Wikipedia + code knowledge, RAG-first).
Data: **Wikipedia + web (FineWeb/OWT-class) + public code datasets only** — no pretrained LLM weights, no LLM-generated training data.
Delivery: **REST API service** (FastAPI), with a Gradio dashboard during development.
Priority: **Learn the full stack** — every phase implemented clearly and didactically.

Hardware budget: single Google Colab T4 — 16 GB VRAM, fp16 tensor cores, **no bf16, no FlashAttention-2**,
sessions of 4–12 hours (checkpoint/resume is mandatory).

---

## 1. Three candidate model sizes

All three are decoder-only Transformers with: **RoPE, RMSNorm, SwiGLU, GQA, SDPA attention,
weight-tied embeddings, 32k BPE vocab trained from scratch**.
`head_dim = 64` everywhere. FFN size uses the SwiGLU rule `8/3 · d_model` rounded to a multiple of 64
(then ×3 matrices: gate, up, down).

### Config A — `minimind_30m` (≈29.0M params)

| Hyperparameter | Value |
|---|---|
| d_model | 384 |
| n_layers | 10 |
| n_heads / n_kv_heads (GQA) | 6 / 4 (group size 1.5 → rounded to 6/6 in code; keep 6/4 only if head count divisible) |
| ffn_hidden (SwiGLU) | 1024 |
| vocab | 32,000 (tied embeddings) |
| context length | 2048 |
| norm / position | RMSNorm / RoPE (base 10,000) |

Parameter count (exact):
- embeddings: 32,000 × 384 = 12,288,000 (tied → counted once)
- per layer: attn (q 147,456 + k 98,304 + v 98,304 + o 147,456 = 491,520) + SwiGLU (3 × 384 × 1024 = 1,179,648) + norms 768 = 1,671,936
- × 10 layers = 16,719,360 → **total 29,007,744 ≈ 29.0M**

| Metric | Estimate |
|---|---|
| Training VRAM (AMP fp16 + fp32 master + AdamW) | ~0.5 GB static + activations ≈ **2–4 GB total** (bs 32, ctx 2048) |
| Inference VRAM (fp16) | 58 MB weights + ~50 MB KV cache @2048 ctx |
| Tokens/sec (train, realistic T4) | **60–90k** |
| Chinchilla-optimal budget (20 tok/param) | **~580M tokens** |
| Time to Chinchilla | **~2–3 hours** (one session) ✅ |

> Note: with `n_heads=6` a clean GQA ratio needs `n_kv_heads ∈ {1,2,3,6}`. Use **6/6 (MHA)** —
> the model is small enough that GQA saves little. GQA matters at 125M+.

### Config B — `minimind_125m` (≈128.4M params) ← SWEET SPOT

| Hyperparameter | Value |
|---|---|
| d_model | 768 |
| n_layers | 16 |
| n_heads / n_kv_heads (GQA) | 12 / 6 (group size 2) |
| ffn_hidden (SwiGLU) | 2048 |
| vocab | 32,000 (tied embeddings) |
| context length | 2048 |
| norm / position | RMSNorm / RoPE (base 10,000) |

Parameter count (exact):
- embeddings: 32,000 × 768 = 24,576,000
- per layer: attn (q 589,824 + k 294,912 + v 294,912 + o 589,824 = 1,769,472) + SwiGLU (3 × 768 × 2048 = 4,718,592) + norms 1,536 = 6,489,600
- × 16 layers = 103,833,600 → **total 128,410,368 ≈ 128.4M**

| Metric | Estimate |
|---|---|
| Training VRAM | ~2.1 GB static + activations ≈ **7–10 GB total** (bs 8–16, ctx 2048, grad ckpt on) |
| Inference VRAM (fp16) | 257 MB weights + ~50 MB KV cache |
| Tokens/sec (train, realistic T4) | **20–30k** |
| Chinchilla-optimal budget | **~2.57B tokens** |
| Time to Chinchilla | **~24–36 h → 3–6 Colab sessions** with resume ✅ |

### Config C — `minimind_350m` (≈334.8M params)

| Hyperparameter | Value |
|---|---|
| d_model | 1024 |
| n_layers | 24 |
| n_heads / n_kv_heads (GQA) | 16 / 8 (group size 2) |
| ffn_hidden (SwiGLU) | 3072 |
| vocab | 32,000 (tied embeddings) |
| context length | 1024–2048 |
| norm / position | RMSNorm / RoPE (base 10,000) |

Parameter count (exact):
- embeddings: 32,000 × 1,024 = 32,768,000
- per layer: attn (q 1,048,576 + k 524,288 + v 524,288 + o 1,048,576 = 3,145,728) + SwiGLU (3 × 1024 × 3072 = 9,437,184) + norms 2,048 = 12,584,960
- × 24 layers = 302,039,040 → **total 334,808,064 ≈ 334.8M**

| Metric | Estimate |
|---|---|
| Training VRAM | fp32 AdamW = 5.4 GB static — **doesn't fit with activations**. Needs **8-bit optimizer** (bnb AdamW8bit → ~3.4 GB) + grad ckpt + bs 2–4 + ctx 1024 → **11–14 GB total** ⚠️ |
| Inference VRAM (fp16) | 670 MB weights |
| Tokens/sec (train, realistic T4) | **7–10k** |
| Chinchilla-optimal budget | **~6.7B tokens** |
| Time to Chinchilla | **~185–265 h (8–11 days)** ❌ not session-safe |

Realistic option for C: train only 1–2B tokens (~1.5–3 days) as a "large-model demonstration",
accepting it will be undertrained relative to Chinchilla.

---

## 2. Recommendation for the task

**Use Config B — the ≈125M model.**

Why:
1. **A 30M model underfits.** For a Q&A bot the model must produce fluent, well-formed answers and
   follow a chat/tool template. At 29M, pretraining loss plateaus high and SFT on template-following
   degrades quickly. It's fine for smoke tests, not the deliverable.
2. **C doesn't pay rent on a T4.** 8–11 days of training across ~20 sessions, tight VRAM, and the
   quality gain over B is mostly irrelevant here — because **retrieval, not parameters, is the power
   multiplier for domain Q&A**. A 128M model behind FAISS + citations + "I don't know" behavior
   outperforms a 350M model without retrieval on factual Q&A, and does it in one-fifth the compute.
3. **B trains to Chinchilla in 3–6 sessions**, fits fp16 + grad accumulation comfortably, exports to
   int8 (~130 MB) for the REST API, and leaves ~6 GB VRAM headroom for FAISS + RAG context at serving time.
4. B is the classic "small but real" size (GPT-2 124M class) — enough capacity for the
   self-learning loop (Phase 7) and LoRA adapters without destabilizing.

A is used as the **CI/overfit-test model** (train a batch in seconds in unit tests).
C is kept in the repo as an **architecture-exploration config** for the dashboard's visual editor.

---

## 3. Data plan (public only, no LLM outputs)

| Source | Use | Notes |
|---|---|---|
| Wikipedia (API + latest-pages-articles dump) | pretrain + RAG corpus + QA generation | CC BY-SA, track license |
| FineWeb-Edu / OpenWebText subset | pretrain diversity | ODC-BY / MIT-ish — record per-shard |
| TinyStories | fluency warmup (optional) | CC BY-SA |
| Public code subset (CodeParrot / The Stack Small, permissive licenses only) | pretrain | tool/JSON/format competence |
| **Rule-based extractive QA from Wikipedia** | SFT + tool-use traces | built by *rules* (heading → question templates, first-sentence cloze), **never by another LLM** |
| Wikipedia paragraphs + code snippets | preference pairs for reward model | synthesized by rule-based corruption (wrong order, dropped citation, broken JSON) vs. clean |

Cleaning: unicode NFKC, language filter (fasttext lid), heuristic quality filter, MinHash dedup,
PII regex scrubbing, license metadata JSONL per shard.

---

## 4. Key hyperparameters (defaults + why)

| Stage | Param | Default | Why |
|---|---|---|---|
| Pretrain | optimizer | AdamW, β=(0.9, 0.95), wd=0.1 | standard for LLMs; β2=0.95 dampens loss spikes on small data |
| Pretrain | LR | peak 3e-4 (B), 6e-4 (A), 1.5e-4 (C) | smaller models tolerate higher peak LR |
| Pretrain | schedule | cosine → 10% of peak, warmup 1–2% of total | stable, standard |
| Pretrain | batch | 16 × 2048 tokens, grad-accum to effective 0.5M tok/step | T4 can't hold big batches; accumulation keeps LR schedule sane |
| Pretrain | precision | fp16 + GradScaler, grad ckpt on | T4: no bf16 |
| Pretrain | clip | 1.0 | spike control |
| Pretrain | EMA | decay 0.999 | smoother eval checkpoints |
| Tokenizer | BPE vocab | 32,000 | balances embedding size (24.6M @ d768) vs. fertility on code |
| SFT | LR | 2e-5, 1–3 epochs, cosine | low LR preserves pretrained knowledge |
| SFT | loss | assistant tokens only | required for chat correctness |
| RL | algorithm | GRPO (group of 8), KL β 0.05 to SFT ref | no critic → fits T4; KL prevents reward hacking collapse |
| RAG | chunk / top-k | 512 tokens, k=6, rerank top-3 | small context window |
| Self-learn | LoRA | r=16, α=32, q/k/v/o + MLP | cheap continual updates, mergeable, rollback-safe |

---

## 5. What can go wrong on a T4 (and mitigations)

1. **Session disconnect** → checkpoint every 500 steps with full state (model, optimizer, scaler,
   scheduler, RNG, dataloader offset); auto-resume from Drive on startup.
2. **fp16 overflow / loss spikes** → GradScaler + loss-spike detector that rolls back to the last
   good checkpoint and halves LR.
3. **VRAM OOM at eval** → eval in no_grad with fixed small batches; never accumulate grads at eval.
4. **No bf16/FA2** → use `F.scaled_dot_product_attention` (available in torch ≥2.0, runs flash/mem-efficient kernels on T4) and gradient checkpointing.
5. **Slow dataloading** → memory-mapped binary shards (uint16 token ids), not tokenizing on the fly.
6. **Throughput below estimate** → profile first; typical causes are Python-side tokenization and
   non-pinned host memory.
7. **torch.compile instability** → off by default, config flag, fall back automatically on failure.

## 6. How to measure success (per phase)

| Phase | Success criterion |
|---|---|
| 0 | configs reproduce exact param counts from the model's `count_params()` |
| 1 | shards load, dedup rate reported, tokenizer fertility < 1.4 tokens/word on eval text |
| 2 | overfit-one-batch loss < 0.5 in ≤200 steps; gradient sanity test passes; param counts match Phase 0 |
| 3 | val ppl decreasing monotonically (EMA), tokens/sec within 20% of estimate, resume-after-disconnect loss is continuous |
| 4 | SFT loss on assistant tokens ≪ pretrain loss; chat template renders correctly in 100% of samples |
| 5 | reward ↑ over steps while KL stays < 0.1 nats; reward-hacking guard triggers on injected exploits |
| 6 | tool-call accuracy ≥ 80% on synthetic traces; RAG answers cite a URL ≥ 90% of the time |
| 7 | regression suite score never drops after auto-promote; rollback fires correctly in a forced-failure test |
| 8 | every dashboard page wired to real config/data, no stubbed values |
| 9 | REST API returns a grounded answer with citations in < 3 s on int8 model |

---

## 7. Repo layout (target)

```
ourAi/
├── configs/            # minimind_30m.yaml, minimind_125m.yaml, minimind_350m.yaml, ...
├── minimind/
│   ├── config.py       # YAML schema + validation
│   ├── data/           # download, clean, dedup, tokenizer, shards, clustering
│   ├── model/          # transformer, attention, rope, norm, sampling, kv-cache
│   ├── train/          # pretrain, sft, rl, loop, checkpointing, metrics
│   ├── tools/          # search, retrieval/faiss, ocr, tool_router
│   ├── serving/        # FastAPI REST API, quantization, export
│   └── dashboard/      # Gradio pages
├── tests/
├── docs/               # PHASE0.md ...
└── notebooks/          # colab cells per phase
```

**Next step:** say `next` to start **Phase 1 (data pipeline)**.
