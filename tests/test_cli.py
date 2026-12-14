"""Tests for llm_quant_cli.cli."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from llm_quant_cli import __version__
from llm_quant_cli.cli import build_parser, cmd_compare
from llm_quant_cli.config import QuantConfig
from llm_quant_cli.quantize import QuantResult


def test_cli_parser_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(["quantize", "--model", "test-model", "--no-eval"])
    assert args.command == "quantize"
    assert args.model == "test-model"
    assert args.skip_eval is True

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--version"])
    assert exc_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cmd_compare_forwards_all_shared_cli_flags(tmp_path: Path) -> None:
    """Regression test: compare must forward calibration-dataset, max-seq-length, eval-tokens."""
    parser = build_parser()
    args = parser.parse_args(
        [
            "compare",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--schemes",
            "W4A16",
            "--algorithms",
            "rtn",
            "--calibration-dataset",
            "c4",
            "--max-seq-length",
            "1024",
            "--eval-tokens",
            "1234",
            "--report-dir",
            str(tmp_path),
            "--no-eval",
        ]
    )

    seen_configs: list[QuantConfig] = []

    def _fake_run_quantization(cfg: QuantConfig) -> QuantResult:
        seen_configs.append(cfg)
        return QuantResult(
            output_dir="models/out",
            original_size_bytes=1000,
            quantized_size_bytes=500,
            reduction_pct=50.0,
            elapsed_seconds=1.5,
            scheme=cfg.scheme,
            algorithm=cfg.algorithm,
            model_name=cfg.model,
        )

    with patch("llm_quant_cli.quantize.run_quantization", side_effect=_fake_run_quantization):
        cmd_compare(args)

    assert len(seen_configs) == 1
    assert seen_configs[0].calibration_dataset == "c4"
    assert seen_configs[0].max_seq_length == 1024
    assert seen_configs[0].eval_max_tokens == 1234
    assert list(tmp_path.glob("*.md"))
