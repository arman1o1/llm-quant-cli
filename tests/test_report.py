"""Tests for llm_quant_cli.report."""

from __future__ import annotations

from pathlib import Path

from llm_quant_cli.config import QuantConfig
from llm_quant_cli.evaluate import EvalResult
from llm_quant_cli.quantize import QuantResult
from llm_quant_cli.report import generate_comparison_report, generate_single_report


def test_generate_single_report_with_eval_and_no_collision(tmp_path: Path) -> None:
    cfg = QuantConfig(report_dir=str(tmp_path))
    qres = QuantResult(
        output_dir="models/Qwen3-0.6B-W4A16-GPTQ",
        original_size_bytes=1_200_000_000,
        quantized_size_bytes=400_000_000,
        reduction_pct=66.7,
        elapsed_seconds=45.0,
        scheme="W4A16",
        algorithm="gptq",
        model_name="Qwen/Qwen3-0.6B",
    )
    base_ev = EvalResult("Qwen/Qwen3-0.6B", perplexity=10.0, num_tokens=5000, elapsed_seconds=12.0)
    quant_ev = EvalResult(qres.output_dir, perplexity=10.3, num_tokens=5000, elapsed_seconds=11.0)

    path1 = Path(generate_single_report(cfg, qres, base_ev, quant_ev))
    path2 = Path(generate_single_report(cfg, qres, base_ev, quant_ev))

    assert path1.is_file()
    assert path2.is_file()
    assert path1 != path2  # Collision-free even within the same second

    content = path1.read_text(encoding="utf-8")
    assert "Excellent." in content
    assert "10.00" in content
    assert "10.30" in content


def test_generate_comparison_report_handles_nan_when_eval_skipped(tmp_path: Path) -> None:
    """Regression test: NaN PPLs (--no-eval) must render as N/A, never 'nan'."""
    results = [
        {
            "algorithm": "GPTQ",
            "scheme": "W4A16",
            "size_str": "400.0 MB",
            "quant_size_bytes": 400_000_000,
            "reduction_pct": 66.0,
            "quant_ppl": float("nan"),
            "base_ppl": float("nan"),
            "ppl_delta_pct": float("nan"),
            "elapsed_seconds": 30.0,
            "elapsed_str": "30.0s",
        },
        {
            "algorithm": "RTN",
            "scheme": "W8A16",
            "size_str": "700.0 MB",
            "quant_size_bytes": 700_000_000,
            "reduction_pct": 42.0,
            "quant_ppl": float("nan"),
            "base_ppl": float("nan"),
            "ppl_delta_pct": float("nan"),
            "elapsed_seconds": 10.0,
            "elapsed_str": "10.0s",
        },
    ]

    report_path = Path(generate_comparison_report("Qwen/Qwen3-0.6B", results, str(tmp_path)))
    content = report_path.read_text(encoding="utf-8")
    assert "nan" not in content.lower()
    assert "N/A (evaluation skipped)" in content
    assert "Smallest size**: GPTQ W4A16" in content
    assert "Fastest**: RTN W8A16" in content
