"""Config loading, validation and dashboard-safe round trips."""
from __future__ import annotations

import pathlib

import pytest

from minimind.config import Config, ConfigError, deep_merge

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_load_125m_config():
    cfg = Config.load(ROOT / "configs" / "minimind_125m.yaml")
    assert cfg.model.d_model == 768
    assert cfg.model.n_layers == 16
    assert cfg.data.tokenizer_vocab == cfg.model.vocab_size
    assert cfg.train.precision == "fp16"


def test_all_configs_validate():
    for name in ("minimind_30m.yaml", "minimind_125m.yaml", "minimind_350m.yaml"):
        cfg = Config.load(ROOT / "configs" / name)
        cfg.validate()  # must not raise
        assert cfg.model.d_model % cfg.model.n_heads == 0
        assert cfg.model.n_heads % cfg.model.n_kv_heads == 0


def test_round_trip_is_lossless(tmp_path):
    cfg = Config.load(ROOT / "configs" / "minimind_125m.yaml")
    out = tmp_path / "rt.yaml"
    cfg.save(out)
    again = Config.load(out)
    assert again.to_dict() == cfg.to_dict()


def test_partial_yaml_merges_with_defaults(tmp_path):
    out = tmp_path / "partial.yaml"
    out.write_text("model:\n  d_model: 512\n  n_layers: 8\n  n_heads: 8\n  n_kv_heads: 4\n",
                   encoding="utf-8")
    cfg = Config.load(out)
    assert cfg.model.d_model == 512          # overridden
    assert cfg.model.ffn_hidden == 2048      # default preserved
    assert cfg.project.seed == 1337


def test_validation_rejects_bad_head_config():
    cfg = Config()
    cfg.model.d_model = 700                  # not divisible by 12 heads
    with pytest.raises(ConfigError, match="divisible by n_heads"):
        cfg.validate()


def test_validation_rejects_vocab_above_uint16():
    cfg = Config()
    cfg.model.vocab_size = 100_000
    cfg.data.tokenizer_vocab = 100_000
    with pytest.raises(ConfigError, match="uint16"):
        cfg.validate()


def test_validation_rejects_tokenizer_vocab_mismatch():
    cfg = Config()
    cfg.data.tokenizer_vocab = 16000
    with pytest.raises(ConfigError, match="tokenizer_vocab"):
        cfg.validate()


def test_deep_merge_does_not_mutate_base():
    base = {"a": {"b": 1, "c": 2}}
    out = deep_merge(base, {"a": {"b": 9}})
    assert out == {"a": {"b": 9, "c": 2}}
    assert base == {"a": {"b": 1, "c": 2}}


def test_validation_rejects_zero_heads_without_division_error():
    cfg = Config()
    cfg.model.n_heads = 0
    with pytest.raises(ConfigError, match="must be > 0"):
        cfg.validate()


def test_fasttext_model_path_is_configurable():
    cfg = Config()
    assert cfg.data.fasttext_model_path == ""
    cfg.data.fasttext_model_path = "/models/lid.176.bin"
    assert cfg.to_dict()["data"]["fasttext_model_path"] == "/models/lid.176.bin"
