"""YAML-backed configuration for MiniMind.

Every phase reads *and* writes ``configs/*.yaml`` through this module, so the
dashboard can edit one file and have every component pick the change up.

Design notes
------------
* ``Config.load`` deep-merges the file over dataclass defaults, so a YAML file
  only needs to contain the keys it wants to override.
* ``Config.save`` always writes the **complete** merged config (never a partial
  one) so an external reader never sees missing keys.
* ``validate`` catches the mistakes that would otherwise blow up hours into a
  Colab session (head count not divisible, vocab bigger than uint16 shards...).

Usage
-----
>>> cfg = Config.load("configs/minimind_125m.yaml")
>>> cfg.model.d_model
768
>>> cfg.save("configs/minimind_125m.yaml")   # round-trip, dashboard safe
"""
from __future__ import annotations

import copy
import dataclasses
import logging
import pathlib
import typing as T

import yaml
from dataclasses import dataclass

log = logging.getLogger(__name__)

__all__ = ["Config", "ConfigError", "load_config", "save_config", "deep_merge"]


class ConfigError(ValueError):
    """Raised when a configuration file is structurally or numerically invalid."""


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
@dataclass
class ProjectCfg:
    name: str = "minimind_125m"
    seed: int = 1337
    drive_mount: str = "/content/drive"
    checkpoint_dir: str = "checkpoints/minimind_125m"
    log_dir: str = "runs/minimind_125m"


@dataclass
class ModelCfg:
    vocab_size: int = 32000
    d_model: int = 768
    n_layers: int = 16
    n_heads: int = 12
    n_kv_heads: int = 6
    ffn_hidden: int = 2048
    max_seq_len: int = 2048
    rope_base: float = 10000.0
    norm_eps: float = 1.0e-5
    tie_embeddings: bool = True
    dropout: float = 0.0
    use_gradient_checkpointing: bool = True
    use_torch_compile: bool = False
    sliding_window: T.Optional[int] = None
    use_moe: bool = False


@dataclass
class TrainCfg:
    stage: str = "pretrain"
    precision: str = "fp16"
    batch_size: int = 16
    grad_accum: int = 4
    max_steps: int = 200000
    lr: float = 3.0e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 3000
    schedule: str = "cosine"
    weight_decay: float = 0.1
    betas: T.List[float] = dataclasses.field(default_factory=lambda: [0.9, 0.95])
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    optimizer_8bit: bool = False
    checkpoint_every: int = 500
    eval_every: int = 1000
    log_every: int = 20
    spike_loss_ratio: float = 1.3
    resume: str = "auto"


@dataclass
class ClusterCfg:
    enabled: bool = True
    embedder: str = "contrastive_small"
    algorithm: str = "kmeans"
    k: int = 64
    dim: int = 128
    batch_size: int = 64
    epochs: int = 3
    temperature: float = 0.07


@dataclass
class DataCfg:
    sources: T.List[str] = dataclasses.field(
        default_factory=lambda: ["wikipedia", "fineweb_edu", "code_parrot", "tinystories"]
    )
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    tokenizer_type: str = "bpe"
    tokenizer_vocab: int = 32000
    tokenizer_path: str = "data/processed/tokenizer.json"
    min_doc_len: int = 200          # characters
    max_doc_len: int = 100_000      # characters, guards against runaway pages
    language: str = "en"
    min_language_conf: float = 0.75
    fasttext_model_path: str = ""    # optional lid.176.bin; empty -> stopword heuristic
    min_quality: float = 0.45
    dedup: str = "minhash"          # minhash | exact | none
    dedup_threshold: float = 0.8
    minhash_num_perm: int = 128
    minhash_bands: int = 32
    minhash_rows: int = 4
    shingle_ngrams: int = 5
    shard_tokens: int = 100_000_000
    val_fraction: float = 0.01
    max_docs: T.Optional[int] = None  # handy for smoke runs
    pii_scrub: bool = True
    cluster: ClusterCfg = dataclasses.field(default_factory=ClusterCfg)


@dataclass
class LoraCfg:
    enabled: bool = False
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    targets: T.List[str] = dataclasses.field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]
    )


@dataclass
class SftCfg:
    lr: float = 2.0e-5
    epochs: int = 2
    mask_assistant_only: bool = True
    lora: LoraCfg = dataclasses.field(default_factory=LoraCfg)


@dataclass
class RlCfg:
    algorithm: str = "grpo"
    group_size: int = 8
    kl_beta: float = 0.05
    kl_ref: str = "sft_checkpoint"
    reward_weights: T.Dict[str, float] = dataclasses.field(
        default_factory=lambda: {"verifiable": 1.0, "citation": 0.5, "format": 0.3, "rm": 0.7}
    )


@dataclass
class SearchCfg:
    enabled: bool = True
    top_k: int = 5
    provider: str = "wikipedia_first"
    rate_limit_rps: float = 1.0
    cache_dir: str = "data/cache/search"


@dataclass
class RagCfg:
    enabled: bool = True
    chunk_tokens: int = 512
    top_k: int = 6
    rerank_top: int = 3
    index: str = "faiss_ip"
    index_path: str = "data/processed/faiss.index"


@dataclass
class OcrCfg:
    enabled: bool = True
    engine: str = "tesseract"
    min_confidence: float = 60.0


@dataclass
class ToolsCfg:
    search: SearchCfg = dataclasses.field(default_factory=SearchCfg)
    rag: RagCfg = dataclasses.field(default_factory=RagCfg)
    ocr: OcrCfg = dataclasses.field(default_factory=OcrCfg)


@dataclass
class ServingCfg:
    quantization: str = "int8"
    api_port: int = 8000
    max_context: int = 2048
    groundedness_threshold: float = 0.35


@dataclass
class Config:
    project: ProjectCfg = dataclasses.field(default_factory=ProjectCfg)
    model: ModelCfg = dataclasses.field(default_factory=ModelCfg)
    train: TrainCfg = dataclasses.field(default_factory=TrainCfg)
    data: DataCfg = dataclasses.field(default_factory=DataCfg)
    sft: SftCfg = dataclasses.field(default_factory=SftCfg)
    rl: RlCfg = dataclasses.field(default_factory=RlCfg)
    tools: ToolsCfg = dataclasses.field(default_factory=ToolsCfg)
    serving: ServingCfg = dataclasses.field(default_factory=ServingCfg)

    # ---------------- construction ---------------- #
    @classmethod
    def from_dict(cls, data: T.Optional[dict]) -> "Config":
        """Build a config from a (possibly partial) dict, falling back to defaults."""
        return _build(cls, data or {})

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "Config":
        path = pathlib.Path(path)
        if not path.exists():
            raise ConfigError(f"config file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: top level must be a mapping, got {type(raw).__name__}")
        cfg = cls.from_dict(deep_merge(cls().to_dict(), raw))
        cfg.validate()
        return cfg

    # ---------------- serialisation ---------------- #
    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: str | pathlib.Path) -> None:
        """Write the *complete* merged config (dashboard-safe round trip)."""
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, default_flow_style=False)

    def validate(self) -> None:
        """Raise :class:`ConfigError` on anything that would fail late in training."""
        m, t, d = self.model, self.train, self.data
        errors: list[str] = []

        # Positivity first: a zero head count must not raise a raw ZeroDivisionError.
        if min(m.d_model, m.n_layers, m.n_heads, m.n_kv_heads) <= 0:
            errors.append("d_model, n_layers, n_heads and n_kv_heads must be > 0")
        if min(d.minhash_num_perm, d.minhash_bands, d.minhash_rows) <= 0:
            errors.append("minhash num_perm/bands/rows must be > 0")
        if errors:
            raise ConfigError("invalid config:\n  - " + "\n  - ".join(errors))

        if m.d_model % m.n_heads:
            errors.append(f"d_model ({m.d_model}) must be divisible by n_heads ({m.n_heads})")
        if m.n_heads % m.n_kv_heads:
            errors.append(f"n_heads ({m.n_heads}) must be divisible by n_kv_heads ({m.n_kv_heads})")
        if (m.d_model // m.n_heads) != 64 and (m.d_model // m.n_heads) not in (32, 48, 80, 96, 128):
            log.warning(
                "head_dim %d is unusual; prefer 64 for tensor-core throughput",
                m.d_model // m.n_heads,
            )
        if m.vocab_size > 65535:
            errors.append(
                f"vocab_size {m.vocab_size} exceeds uint16 shard storage (max 65535)"
            )
        if m.max_seq_len < 256:
            errors.append(f"max_seq_len {m.max_seq_len} is too small (min 256)")
        if t.precision not in ("fp16", "bf16", "fp32"):
            errors.append(f"unknown precision {t.precision!r}")
        if t.precision == "bf16":
            log.warning("T4 does not support bf16 — training will fall back to fp16")
        if t.batch_size < 1 or t.grad_accum < 1:
            errors.append("batch_size and grad_accum must be >= 1")
        if t.schedule not in ("cosine", "linear", "constant"):
            errors.append(f"unknown schedule {t.schedule!r}")
        if not 0.0 <= t.min_lr_ratio <= 1.0:
            errors.append("min_lr_ratio must be in [0, 1]")
        if t.stage not in ("pretrain", "sft", "rl", "self_learn"):
            errors.append(f"unknown stage {t.stage!r}")
        if d.val_fraction < 0 or d.val_fraction >= 1:
            errors.append("val_fraction must be in [0, 1)")
        if d.dedup == "minhash" and not (0 < d.dedup_threshold < 1):
            errors.append("dedup_threshold must be in (0, 1)")
        if d.dedup == "minhash" and d.minhash_num_perm % d.minhash_bands:
            errors.append("minhash_num_perm must be divisible by minhash_bands")
        if d.minhash_num_perm // d.minhash_bands != d.minhash_rows:
            errors.append("minhash_rows must equal minhash_num_perm / minhash_bands")
        if d.shard_tokens < m.max_seq_len * 16:
            errors.append("shard_tokens too small — shards must hold >= 16 sequences")
        if d.tokenizer_vocab != m.vocab_size:
            errors.append(
                f"tokenizer_vocab ({d.tokenizer_vocab}) != model vocab_size ({m.vocab_size})"
            )
        if d.cluster.k < 2:
            errors.append("cluster.k must be >= 2")
        if self.serving.max_context > m.max_seq_len:
            errors.append("serving.max_context exceeds model.max_seq_len")

        if errors:
            raise ConfigError("invalid config:\n  - " + "\n  - ".join(errors))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base`` (dicts only)."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _build(cls: type, data: dict):
    """Recursively instantiate dataclass ``cls`` from a plain dict."""
    if not dataclasses.is_dataclass(cls):
        return data
    from typing import get_type_hints

    hints = get_type_hints(cls)
    kwargs: dict = {}
    for field in dataclasses.fields(cls):
        if field.name not in data:
            continue
        value = data[field.name]
        target = hints.get(field.name, field.type)
        if dataclasses.is_dataclass(target) and isinstance(value, dict):
            kwargs[field.name] = _build(target, value)
        else:
            kwargs[field.name] = value
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        log.warning("%s: ignoring unknown keys %s", cls.__name__, sorted(unknown))
    return cls(**kwargs)


def load_config(path: str | pathlib.Path) -> Config:
    """Convenience wrapper around :meth:`Config.load`."""
    return Config.load(path)


def save_config(cfg: Config, path: str | pathlib.Path) -> None:
    """Convenience wrapper around :meth:`Config.save`."""
    cfg.save(path)
