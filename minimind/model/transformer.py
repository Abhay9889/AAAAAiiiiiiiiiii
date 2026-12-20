"""MiniModel — decoder-only Transformer for MiniMind.

Key design (Phase 0):
- RoPE, RMSNorm, SwiGLU, GQA, SDPA attention, KV-cache
- Weight-tying, optional sliding-window, optional gradient checkpointing
- All fp16/bf16/fp32 compatible; works on T4 (fp16)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ #
# ModelConfig — single source of truth for all 3 sizes
# ------------------------------------------------------------------ #


@dataclass
class ModelConfig:
    """Model hyperparameters — one YAML file drives all 3 sizes."""

    # --- Architecture ---
    d_model: int = 768
    n_layers: int = 16
    n_heads: int = 12
    n_kv_heads: int = 6
    ffn_hidden: int = 2048
    max_seq_len: int = 2048
    vocab_size: int = 32000

    # --- Attention / norm ---
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0

    # --- Derived / runtime ---
    head_dim: int = 64
    tie_embeddings: bool = True

    # --- Flags ---
    use_gradient_checkpointing: bool = True
    sliding_window: int | None = None
    use_moe: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        self.head_dim = self.d_model // self.n_heads

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        import yaml

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model config not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        # Accept either a flat model config or a nested full config (model: {...}).
        if "model" in raw and isinstance(raw["model"], dict):
            raw = raw["model"]
        data = {k: getattr(cls, k) for k in cls.__dataclass_fields__}
        for k, v in raw.items():
            if k in data:
                data[k] = v
        return cls(**data)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims for RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _build_rope_cache(
    head_dim: int, max_seq_len: int, base: float, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (seq, head_dim/2)
    emb = torch.cat((freqs, freqs), dim=-1)  # (seq, head_dim)
    cos = emb.cos().to(dtype=dtype)[None, None, :, :]  # (1,1,seq,head_dim)
    sin = emb.sin().to(dtype=dtype)[None, None, :, :]
    return cos, sin


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query/key.

    q, k: (batch, n_heads, seq_len, head_dim)
    cos, sin: (1, 1, seq_len, head_dim)
    """
    q_out = (q * cos) + (rotate_half(q) * sin)
    k_out = (k * cos) + (rotate_half(k) * sin)
    return q_out, k_out


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    norm = x.float().pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
    return (x * norm).to(x.dtype) * weight


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads to match query heads (GQA).

    hidden_states: (batch, n_kv_heads, seq_len, head_dim)
    returns: (batch, n_kv_heads * n_rep, seq_len, head_dim)
    """
    if n_rep == 1:
        return hidden_states
    b, n_kv, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(b, n_kv, n_rep, seq_len, head_dim)
    return hidden_states.reshape(b, n_kv * n_rep, seq_len, head_dim)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """SwiGLU activation: SiLU(gate) * up."""
    return F.silu(gate) * up


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout: float = 0.0,
    is_causal: bool = False,
) -> torch.Tensor:
    """Scaled dot-product attention (uses PyTorch SDPA / Flash when available)."""
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=dropout, is_causal=is_causal
    )


# ------------------------------------------------------------------ #
# KV-cache (per layer)
# ------------------------------------------------------------------ #


class KVCache:
    """Simple per-layer KV cache for autoregressive decoding."""

    def __init__(self) -> None:
        self.key: torch.Tensor | None = None
        self.value: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        if self.key is None:
            return 0
        return self.key.size(2)

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new k/v (batch, n_kv_heads, seq_new, head_dim) and return full cache."""
        if self.key is None:
            self.key, self.value = k, v
        else:
            self.key = torch.cat([self.key, k], dim=2)
            self.value = torch.cat([self.value, v], dim=2)
        return self.key, self.value


# ------------------------------------------------------------------ #
# Block
# ------------------------------------------------------------------ #


class MiniBlock(nn.Module):
    """One transformer block: pre-norm attention + pre-norm SwiGLU FFN."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        self.attn_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)

        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        b, seq_len, _ = x.shape

        # --- Attention (pre-norm) ---
        h = self.attn_norm(x)
        q = self.q_proj(h).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE (cos/sin sliced to current positions)
        start = kv_cache.seq_len if (kv_cache is not None and use_cache) else 0
        pos_cos = cos[:, :, start : start + seq_len, :]
        pos_sin = sin[:, :, start : start + seq_len, :]
        q, k = apply_rotary_pos_emb(q, k, pos_cos, pos_sin)

        if kv_cache is not None and use_cache:
            k, v = kv_cache.update(k, v)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        # Causal mask: when using cache with a single-token query, attend to all cached keys.
        is_causal = kv_cache is None or not use_cache or seq_len > 1
        attn = sdpa_attention(q, k, v, attn_mask=None, dropout=0.0, is_causal=is_causal)
        attn = attn.transpose(1, 2).contiguous().view(b, seq_len, self.d_model)
        x = x + self.dropout(self.o_proj(attn))

        # --- FFN (pre-norm, SwiGLU) ---
        h = self.ffn_norm(x)
        ffn_out = self.down_proj(swiglu(self.gate_proj(h), self.up_proj(h)))
        x = x + self.dropout(ffn_out)

        return x, kv_cache


# ------------------------------------------------------------------ #
# Model
# ------------------------------------------------------------------ #


class MiniModel(nn.Module):
    """Decoder-only Transformer LM."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model
        self.n_layers = cfg.n_layers
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.max_seq_len = cfg.max_seq_len
        self.tie_embeddings = cfg.tie_embeddings

        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([MiniBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.emb.weight

        # RoPE cache (built lazily to match device/dtype)
        self.register_buffer("_rope_cos", None, persistent=False)
        self.register_buffer("_rope_sin", None, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _rope(self, device: torch.device, dtype: torch.dtype, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        need_build = (
            self._rope_cos is None
            or self._rope_cos.device != device
            or self._rope_cos.dtype != dtype
            or self._rope_cos.size(2) < seq_len
        )
        if need_build:
            max_len = max(seq_len, self.max_seq_len)
            cos, sin = _build_rope_cache(self.head_dim, max_len, self.cfg.rope_base, device, dtype)
            self._rope_cos, self._rope_sin = cos, sin
        return self._rope_cos, self._rope_sin

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[KVCache] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[KVCache] | None]:
        b, seq_len = input_ids.shape
        if seq_len > self.max_seq_len and not use_cache:
            raise ValueError(f"seq_len {seq_len} > max_seq_len {self.max_seq_len}")

        h = self.emb(input_ids)
        cos, sin = self._rope(h.device, h.dtype, seq_len + (kv_caches[0].seq_len if kv_caches else 0))

        if use_cache and kv_caches is None:
            kv_caches = [KVCache() for _ in range(self.n_layers)]

        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            if self.cfg.use_gradient_checkpointing and self.training and not use_cache:
                h, cache = torch.utils.checkpoint.checkpoint(
                    block, h, cos, sin, cache, False, use_reentrant=False
                )
            else:
                h, cache = block(h, cos, sin, kv_cache=cache, use_cache=use_cache)
            if kv_caches is not None:
                kv_caches[i] = cache

        h = self.norm_f(h)
        logits = self.lm_head(h)

        loss = None
        if targets is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = targets[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return logits, loss, kv_caches

    @torch.no_grad()
    def generate(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive generation.

        prompt: (batch, seq_len) token ids.
        Returns: (batch, seq_len + generated) token ids.
        """
        self.eval()
        if prompt.dim() == 1:
            prompt = prompt.unsqueeze(0)
        generated = prompt
        kv_caches: list[KVCache] | None = None

        # Prefill with the full prompt
        logits, _, kv_caches = self(generated, kv_caches=None, use_cache=True)
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :]
            if temperature <= 0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k is not None and top_k > 0:
                    vals, _ = torch.topk(next_logits, k=min(top_k, next_logits.size(-1)))
                    next_logits = next_logits.masked_fill(next_logits < vals[:, [-1]], float("-inf"))
                probs = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                break
            if generated.size(1) >= self.max_seq_len:
                break

            # Decode one token at a time using cache
            logits, _, kv_caches = self(next_token, kv_caches=kv_caches, use_cache=True)

        return generated
