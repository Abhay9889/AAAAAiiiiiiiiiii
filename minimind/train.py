"""Minimal pretraining loop for MiniMind.

Designed for Colab (T4): fp16 + grad accumulation + resumable checkpoints.

Usage:
  python -m minimind.train --config configs/minimind_125m.yaml
  python -m minimind.train --config configs/minimind_125m.yaml --resume auto
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pathlib
import time
from contextlib import nullcontext

import torch

from .config import Config, load_config
from .data.dataloader import make_dataloader, state_dict as sampler_state_dict
from .model.transformer import MiniModel, ModelConfig

log = logging.getLogger(__name__)


def _build_model(cfg: Config) -> MiniModel:
    mc = ModelConfig(
        d_model=cfg.model.d_model,
        n_layers=cfg.model.n_layers,
        n_heads=cfg.model.n_heads,
        n_kv_heads=cfg.model.n_kv_heads,
        ffn_hidden=cfg.model.ffn_hidden,
        max_seq_len=cfg.model.max_seq_len,
        vocab_size=cfg.model.vocab_size,
        rope_base=cfg.model.rope_base,
        norm_eps=cfg.model.norm_eps,
        dropout=cfg.model.dropout,
        tie_embeddings=cfg.model.tie_embeddings,
        use_gradient_checkpointing=cfg.model.use_gradient_checkpointing,
        sliding_window=cfg.model.sliding_window,
        use_moe=cfg.model.use_moe,
    )
    return MiniModel(mc)


def _lr_for_step(step: int, cfg: Config) -> float:
    t = cfg.train
    total = max(t.max_steps, 1)
    warmup = max(t.warmup_steps, 0)
    min_lr = t.lr * t.min_lr_ratio
    if step < warmup:
        return t.lr * (step + 1) / max(warmup, 1)
    progress = min(max((step - warmup) / max(total - warmup, 1), 0.0), 1.0)
    if t.schedule == "constant":
        return t.lr
    if t.schedule == "linear":
        return min_lr + (t.lr - min_lr) * (1.0 - progress)
    # cosine
    return min_lr + 0.5 * (t.lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = lr


def _ckpt_path(cfg: Config) -> pathlib.Path:
    return pathlib.Path(cfg.project.checkpoint_dir) / "ckpt.pt"


def save_checkpoint(path: pathlib.Path, *, model, optimizer, scaler, step, cfg, sampler_state, best_loss) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "step": step,
            "best_loss": best_loss,
            "sampler": sampler_state,
            "config": cfg.to_dict(),
        },
        tmp,
    )
    tmp.replace(path)


def load_checkpoint(path: pathlib.Path, *, model, optimizer=None, scaler=None):
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    if optimizer is not None and isinstance(ckpt, dict) and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and isinstance(ckpt, dict) and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def train(config_path: str = "configs/minimind_125m.yaml", *, resume: str = "auto", max_steps: int | None = None):
    cfg = load_config(config_path)
    torch.manual_seed(cfg.project.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.project.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = (device == "cuda" and cfg.train.precision == "fp16")
    use_bf16 = (device == "cuda" and cfg.train.precision == "bf16" and torch.cuda.is_bf16_supported())
    dtype = torch.float16 if use_fp16 else (torch.bfloat16 if use_bf16 else torch.float32)
    autocast_ctx = (torch.autocast(device_type="cuda", dtype=dtype) if device == "cuda" and (use_fp16 or use_bf16) else nullcontext())
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    model = _build_model(cfg).to(device)
    model.train()

    # Try torch.compile if requested
    if cfg.model.use_torch_compile:
        try:
            model = torch.compile(model)  # type: ignore[attr-defined]
            log.info("torch.compile enabled")
        except Exception as e:
            log.warning("torch.compile failed, continuing without: %s", e)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        betas=tuple(cfg.train.betas),
        weight_decay=cfg.train.weight_decay,
    )

    manifest = pathlib.Path(cfg.data.processed_dir) / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(
            f"manifest not found: {manifest}. Run the data pipeline first "
            f"(notebooks/phase1_data_pipeline.py or `python -m minimind.data.pipeline --config {config_path} ...`)."
        )

    loader, sampler, _ = make_dataloader(
        manifest,
        split="train",
        seq_len=cfg.model.max_seq_len,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        seed=cfg.project.seed,
        num_workers=0,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    ckpt_path = _ckpt_path(cfg)
    start_step = 0
    best_loss = float("inf")
    if resume in ("auto", "true", "1", True) and ckpt_path.exists():
        ckpt = load_checkpoint(ckpt_path, model=model, optimizer=optimizer, scaler=scaler)
        start_step = int(ckpt.get("step", 0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        if ckpt.get("sampler") and sampler is not None:
            sampler.load_state_dict(ckpt["sampler"])
        log.info("resumed from %s at step %d", ckpt_path, start_step)
    elif isinstance(resume, str) and resume not in ("auto", "false", "0", "none", "") and pathlib.Path(resume).exists():
        ckpt = load_checkpoint(pathlib.Path(resume), model=model, optimizer=optimizer, scaler=scaler)
        start_step = int(ckpt.get("step", 0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        log.info("resumed from %s at step %d", resume, start_step)

    total_steps = max_steps or cfg.train.max_steps
    grad_accum = max(cfg.train.grad_accum, 1)
    log_every = max(cfg.train.log_every, 1)
    ckpt_every = max(cfg.train.checkpoint_every, 1)

    log.info(
        "train: device=%s precision=%s params=%.2fM steps=%d..%d batch=%d accum=%d seq=%d",
        device,
        ("fp16" if use_fp16 else "bf16" if use_bf16 else "fp32"),
        sum(p.numel() for p in model.parameters()) / 1e6,
        start_step,
        total_steps,
        cfg.train.batch_size,
        grad_accum,
        cfg.model.max_seq_len,
    )

    running_loss = None
    step = start_step
    t0 = time.time()
    micro = 0
    optimizer.zero_grad(set_to_none=True)

    data_iter = iter(loader)
    while step < total_steps:
        try:
            x, y = next(data_iter)
        except StopIteration:
            # new epoch
            data_iter = iter(loader)
            x, y = next(data_iter)

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        lr = _lr_for_step(step, cfg)
        _set_lr(optimizer, lr)

        with autocast_ctx:
            _, loss, _ = model(x, targets=y)
            loss = loss / grad_accum

        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        micro += 1

        if micro >= grad_accum:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            micro = 0
            step += 1

            loss_val = float(loss.item()) * grad_accum
            running_loss = loss_val if running_loss is None else (0.95 * running_loss + 0.05 * loss_val)

            if step % log_every == 0 or step == 1:
                dt = time.time() - t0
                tok_s = (log_every * cfg.train.batch_size * grad_accum * cfg.model.max_seq_len) / max(dt, 1e-6)
                log.info(
                    "step %d/%d loss=%.4f avg=%.4f lr=%.2e tok/s=%.0f",
                    step, total_steps, loss_val, (running_loss or loss_val), lr, tok_s,
                )
                # also write a small status file for the UI
                status_path = pathlib.Path(cfg.project.checkpoint_dir) / "status.json"
                status_path.parent.mkdir(parents=True, exist_ok=True)
                status_path.write_text(json.dumps({
                    "step": step, "total_steps": total_steps, "loss": loss_val,
                    "running_loss": running_loss, "lr": lr, "device": device,
                    "time": time.time(),
                }), encoding="utf-8")
                t0 = time.time()

            if step % ckpt_every == 0 or step == total_steps:
                is_best = (running_loss or loss_val) < best_loss
                if is_best:
                    best_loss = (running_loss or loss_val)
                save_checkpoint(
                    ckpt_path, model=model, optimizer=optimizer, scaler=scaler,
                    step=step, cfg=cfg, sampler_state=sampler_state_dict(sampler), best_loss=best_loss,
                )
                log.info("saved checkpoint %s (step %d, best_loss=%.4f)", ckpt_path, step, best_loss)

    # flush any leftover grads
    if micro > 0:
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        if scaler.is_enabled():
            scaler.step(optimizer); scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    save_checkpoint(
        ckpt_path, model=model, optimizer=optimizer, scaler=scaler,
        step=step, cfg=cfg, sampler_state=sampler_state_dict(sampler), best_loss=best_loss,
    )
    log.info("training finished at step %d, checkpoint: %s", step, ckpt_path)
    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description="MiniMind pretraining")
    parser.add_argument("--config", default="configs/minimind_125m.yaml")
    parser.add_argument("--resume", default="auto", help="auto|path|none")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    train(args.config, resume=args.resume, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
