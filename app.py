"""MiniMind Colab app: continuous training + chat UI in one process.

- Starts (or resumes) pretraining in a background thread when data is ready.
- Serves a Gradio chat UI so you can test the model while it trains.
- Reload-safe: training saves checkpoints; chat always uses the current model.

Run on Colab:
  !pip -q install gradio tokenizers pyyaml
  !python app.py --config configs/minimind_125m.yaml --share

Notes:
- Colab sessions are not permanent. Keep the tab open. For a real always-on public
  deployment, run this same app on a VM / Hugging Face Space.
- For meaningful replies you need (1) data shards + tokenizer from the pipeline and
  (2) training to run long enough to learn.
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import threading
import time
from contextlib import nullcontext

import torch
import gradio as gr

from minimind.config import load_config
from minimind.data.dataloader import make_dataloader, state_dict as sampler_state_dict
from minimind.data.tokenizer import load_tokenizer, train_tokenizer
from minimind.model.transformer import MiniModel, ModelConfig
from minimind.train import _build_model, _lr_for_step, _set_lr, _ckpt_path, save_checkpoint, load_checkpoint

log = logging.getLogger("minimind.app")


class MiniMindService:
    def __init__(self, config_path: str):
        self.config_path = config_path
        self.cfg = load_config(config_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.lock = threading.Lock()
        self.model = _build_model(self.cfg).to(self.device).eval()
        self.step = 0
        self.running_loss = None
        self.training_error = None
        self.training_active = False

        self.ckpt_path = _ckpt_path(self.cfg)
        self.processed_dir = self._resolve_processed_dir()
        self._load_latest_checkpoint()
        self.tokenizer = self._load_tokenizer()

    def _resolve_processed_dir(self) -> pathlib.Path:
        """Prefer the configured processed dir; fall back to the smoke pipeline output."""
        configured = pathlib.Path(self.cfg.data.processed_dir)
        if (configured / "manifest.json").exists():
            return configured
        smoke = pathlib.Path("data/smoke_processed")
        if (smoke / "manifest.json").exists():
            log.warning(
                "manifest not found in %s; falling back to smoke data at %s "
                "(run the full data pipeline for real training)",
                configured, smoke,
            )
            return smoke
        return configured

    def _load_latest_checkpoint(self) -> None:
        if self.ckpt_path.exists():
            try:
                ckpt = load_checkpoint(self.ckpt_path, model=self.model)
                self.step = int(ckpt.get("step", 0)) if isinstance(ckpt, dict) else 0
                self.running_loss = float(ckpt.get("best_loss", float("inf"))) if isinstance(ckpt, dict) else None
                log.info("loaded checkpoint %s (step %d)", self.ckpt_path, self.step)
            except Exception as e:
                log.warning("failed to load checkpoint %s: %s", self.ckpt_path, e)

    def _load_tokenizer(self):
        candidates = [pathlib.Path(self.cfg.data.tokenizer_path), self.processed_dir / "tokenizer.json"]
        for tok_path in candidates:
            if tok_path.exists():
                log.info("loading tokenizer %s", tok_path)
                return load_tokenizer(tok_path)
        # demo tokenizer (plumbing only)
        demo_texts = ([
            "Hello, how can I help you?",
            "The quick brown fox jumps over the lazy dog.",
            "User: test\nAssistant: the model is running.",
            "Write a short answer about anything.",
            "MiniMind is a small language model.",
        ] * 1000)
        tok = train_tokenizer(demo_texts, vocab_size=self.cfg.model.vocab_size, fast=True)
        log.warning("No tokenizer at %s; using DEMO tokenizer (vocab=%d).", tok_path, tok.vocab_size)
        return tok

    @torch.no_grad()
    def generate_text(self, prompt: str, max_new_tokens: int = 128, temperature: float = 0.8, top_k: int = 50) -> str:
        ids = self.tokenizer.encode(prompt)
        max_prompt = max(self.cfg.model.max_seq_len - max_new_tokens - 8, 16)
        ids = ids[-max_prompt:]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        vocab_limit = min(self.tokenizer.vocab_size, self.cfg.model.vocab_size)

        with self.lock:
            self.model.eval()
            # prefill
            logits, _, caches = self.model(x, kv_caches=None, use_cache=True)
            for _ in range(max_new_tokens):
                next_logits = logits[:, -1, :].float() / max(temperature, 1e-5)
                next_logits[:, vocab_limit:] = -float("inf")
                if top_k and top_k > 0:
                    k = min(top_k, vocab_limit)
                    vals, _ = torch.topk(next_logits, k=k)
                    next_logits[next_logits < vals[:, [-1]]] = -float("inf")
                probs = torch.softmax(next_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
                if self.tokenizer.eos_id is not None and next_tok.item() == self.tokenizer.eos_id:
                    break
                x = torch.cat([x, next_tok], dim=1)
                if x.size(1) >= self.cfg.model.max_seq_len:
                    break
                logits, _, caches = self.model(next_tok, kv_caches=caches, use_cache=True)

        new_ids = x[0].tolist()[len(ids):]
        text = self.tokenizer.decode(new_ids, skip_special=True)
        for stop in ["<|user|>", "<|system|>", "<|assistant|>"]:
            if stop in text:
                text = text.split(stop)[0]
        return text.strip()

    def respond(self, message, history):
        prompt = f"<|user|> {message}\n<|assistant|>"
        try:
            text = self.generate_text(prompt, max_new_tokens=128, temperature=0.8, top_k=50)
            if not text:
                return "(empty generation — model may be early in training or tokenizer/demo mismatch)"
            return text
        except Exception as e:
            return f"[generation error: {e}]"

    def status(self) -> str:
        ckpt = "yes" if self.ckpt_path.exists() else "no"
        return (
            f"device={self.device} | step={self.step} | running_loss={self.running_loss} | "
            f"checkpoint={ckpt} | training_active={self.training_active} | error={self.training_error}"
        )

    # ---------------- training loop (background) ---------------- #
    def train_forever(self, poll_seconds: int = 30):
        """Continuously train. If data isn't ready, wait and retry."""
        log.info("training thread started")
        while True:
            try:
                self._train_loop()
            except FileNotFoundError as e:
                self.training_active = False
                self.training_error = str(e)
                log.warning("training waiting for data: %s", e)
                time.sleep(poll_seconds)
            except Exception as e:
                self.training_active = False
                self.training_error = repr(e)
                log.exception("training error (will retry): %s", e)
                time.sleep(poll_seconds)

    def _train_loop(self):
        cfg = self.cfg
        self.processed_dir = self._resolve_processed_dir()
        manifest = self.processed_dir / "manifest.json"
        if not manifest.exists():
            raise FileNotFoundError(
                f"manifest not found: {manifest}. Run the data pipeline first, then training will start automatically."
            )

        device = self.device
        use_fp16 = (device == "cuda" and cfg.train.precision == "fp16")
        use_bf16 = (device == "cuda" and cfg.train.precision == "bf16" and torch.cuda.is_bf16_supported())
        dtype = torch.float16 if use_fp16 else (torch.bfloat16 if use_bf16 else torch.float32)
        autocast_ctx = (torch.autocast(device_type="cuda", dtype=dtype) if device == "cuda" and (use_fp16 or use_bf16) else nullcontext())
        scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

        with self.lock:
            self.model.train()
            optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=cfg.train.lr,
                betas=tuple(cfg.train.betas), weight_decay=cfg.train.weight_decay,
            )
            # resume if checkpoint exists
            if self.ckpt_path.exists():
                try:
                    ckpt = load_checkpoint(self.ckpt_path, model=self.model, optimizer=optimizer, scaler=scaler)
                    self.step = int(ckpt.get("step", 0))
                    self.running_loss = ckpt.get("best_loss", self.running_loss)
                except Exception as e:
                    log.warning("resume failed, starting fresh: %s", e)

        try:
            loader, sampler, _ = make_dataloader(
                manifest, split="train", seq_len=cfg.model.max_seq_len,
                batch_size=cfg.train.batch_size, shuffle=True, seed=cfg.project.seed,
                num_workers=0, pin_memory=(device == "cuda"), drop_last=True,
            )
        except ValueError as e:
            # tiny smoke corpus: fall back to a shorter sequence length
            log.warning("dataloader at seq_len=%d failed (%s); retrying with seq_len=256", cfg.model.max_seq_len, e)
            loader, sampler, _ = make_dataloader(
                manifest, split="train", seq_len=256,
                batch_size=cfg.train.batch_size, shuffle=True, seed=cfg.project.seed,
                num_workers=0, pin_memory=(device == "cuda"), drop_last=True,
            )
        # restore sampler position
        if self.ckpt_path.exists():
            try:
                ckpt = torch.load(self.ckpt_path, map_location="cpu")
                if isinstance(ckpt, dict) and ckpt.get("sampler") and sampler is not None:
                    sampler.load_state_dict(ckpt["sampler"])
            except Exception:
                pass

        grad_accum = max(cfg.train.grad_accum, 1)
        log_every = max(cfg.train.log_every, 1)
        ckpt_every = max(cfg.train.checkpoint_every, 1)
        total_steps = max(cfg.train.max_steps, self.step + 1)

        self.training_active = True
        self.training_error = None
        log.info("training active: step=%d total=%d device=%s", self.step, total_steps, device)

        optimizer.zero_grad(set_to_none=True)
        micro = 0
        data_iter = iter(loader)
        t0 = time.time()

        # Train continuously: when max_steps reached, keep going (continuous self-train mode)
        while True:
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x, y = next(data_iter)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            lr = _lr_for_step(min(self.step, total_steps - 1), cfg)
            _set_lr(optimizer, lr)

            with self.lock:
                self.model.train()
                with autocast_ctx:
                    _, loss, _ = self.model(x, targets=y)
                    loss = loss / grad_accum
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                micro += 1

                if micro >= grad_accum:
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.train.grad_clip)
                    if scaler.is_enabled():
                        scaler.step(optimizer); scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    micro = 0
                    self.step += 1
                    loss_val = float(loss.item()) * grad_accum
                    self.running_loss = loss_val if self.running_loss is None else (0.95 * self.running_loss + 0.05 * loss_val)

                    if self.step % log_every == 0:
                        dt = time.time() - t0
                        tok_s = (log_every * cfg.train.batch_size * grad_accum * cfg.model.max_seq_len) / max(dt, 1e-6)
                        log.info("step %d loss=%.4f avg=%.4f lr=%.2e tok/s=%.0f", self.step, loss_val, self.running_loss, lr, tok_s)
                        t0 = time.time()

                    if self.step % ckpt_every == 0:
                        save_checkpoint(
                            self.ckpt_path, model=self.model, optimizer=optimizer, scaler=scaler,
                            step=self.step, cfg=cfg, sampler_state=sampler_state_dict(sampler),
                            best_loss=float(self.running_loss or loss_val),
                        )
                        # refresh tokenizer in case pipeline produced a real one
                        tok_path = pathlib.Path(cfg.data.tokenizer_path)
                        if tok_path.exists():
                            try:
                                self.tokenizer = load_tokenizer(tok_path)
                            except Exception:
                                pass
                        log.info("checkpoint saved at step %d", self.step)

                # let generation interleave
                self.model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/minimind_125m.yaml")
    parser.add_argument("--share", action="store_true", help="Create a public gradio.live link")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-train", action="store_true", help="Serve chat only (no background training)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    svc = MiniMindService(args.config)

    if not args.no_train:
        t = threading.Thread(target=svc.train_forever, daemon=True, name="minimind-train")
        t.start()

    with gr.Blocks(title="MiniMind") as demo:
        gr.Markdown("# MiniMind — chat + continuous training\n"
                    "The model trains in the background (when data is ready) and serves chat here. "
                    "Early replies are nonsense until training progresses.")
        status_box = gr.Textbox(label="Status", value=svc.status(), interactive=False)
        refresh = gr.Button("Refresh status")
        refresh.click(fn=svc.status, outputs=status_box)

        chatbot = gr.Chatbot(height=420)
        msg = gr.Textbox(label="Message", placeholder="Type a message and press Enter...")
        clear = gr.Button("Clear")

        def user_send(message, history):
            history = history or []
            history.append({"role": "user", "content": message})
            return "", history

        def bot_reply(history):
            history = history or []
            if not history:
                return history
            message = history[-1]["content"]
            reply = svc.respond(message, history)
            history.append({"role": "assistant", "content": reply})
            return history

        msg.submit(user_send, [msg, chatbot], [msg, chatbot]).then(bot_reply, chatbot, chatbot)
        clear.click(lambda: [], outputs=chatbot)

    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
