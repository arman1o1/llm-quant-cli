"""Tests for llm_quant_cli.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_quant_cli.config import QuantConfig, load_config


def test_load_config_defaults_and_overrides() -> None:
    cfg = load_config()
    assert cfg.model == "Qwen/Qwen3-0.6B"
    assert cfg.scheme == "W4A16"
    assert cfg.algorithm == "gptq"
    assert not cfg.skip_eval
    assert Path(cfg.resolve_output_dir()) == Path("models") / "Qwen3-0.6B-W4A16-GPTQ"

    overridden = load_config(scheme="W8A8", algorithm="RTN", skip_eval=True)
    assert overridden.scheme == "W8A8"
    assert overridden.algorithm == "rtn"
    assert overridden.skip_eval


def test_load_config_from_yaml_and_cli_precedence(tmp_path: Path) -> None:
    yaml_file = tmp_path / "custom.yaml"
    yaml_file.write_text(
        "model: meta-llama/Llama-3.2-1B\n"
        "scheme: W8A16\n"
        "calibration:\n"
        "  num_samples: 64\n"
        "evaluation:\n"
        "  max_tokens: 2048\n"
        "  stride: 256\n"
        "quantization:\n"
        "  smoothquant: true\n"
        "  ignore: ['lm_head', 'embed_tokens']\n",
        encoding="utf-8",
    )
    cfg = load_config(yaml_file, scheme="W4A16")
    assert cfg.model == "meta-llama/Llama-3.2-1B"
    assert cfg.scheme == "W4A16"  # CLI override wins over YAML
    assert cfg.num_calibration_samples == 64
    assert cfg.eval_max_tokens == 2048
    assert cfg.eval_stride == 256
    assert cfg.smoothquant is True
    assert cfg.ignore_layers == ["lm_head", "embed_tokens"]


def test_missing_explicit_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config(tmp_path / "does_not_exist.yaml")


def test_quant_config_validation() -> None:
    with pytest.raises(ValueError, match="Unsupported algorithm"):
        QuantConfig(algorithm="unknown")
    with pytest.raises(ValueError, match="block_size"):
        QuantConfig(block_size=0)
    with pytest.raises(ValueError, match="dampening_frac"):
        QuantConfig(dampening_frac=1.5)
    with pytest.raises(ValueError, match="smoothing_strength"):
        QuantConfig(smoothing_strength=-0.1)
    with pytest.raises(ValueError, match="eval_stride"):
        QuantConfig(eval_stride=0)
