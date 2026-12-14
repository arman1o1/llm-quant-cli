"""Markdown report generator for single and multi-variant quantization runs."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from llm_quant_cli.config import QuantConfig
from llm_quant_cli.evaluate import EvalResult
from llm_quant_cli.quantize import QuantResult
from llm_quant_cli.utils import format_duration, format_size, model_name_from_path


def _format_ppl(val: float) -> str:
    return f"{val:.2f}" if math.isfinite(val) else "N/A"


def _format_delta_pct(val: float) -> str:
    return f"{val:+.1f}%" if math.isfinite(val) else "N/A"


def generate_single_report(
    config: QuantConfig,
    quant_result: QuantResult,
    base_eval: EvalResult | None = None,
    quant_eval: EvalResult | None = None,
) -> str:
    """Write a markdown report for a single quantize+eval run and return the saved file path."""
    name = model_name_from_path(config.model)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = [
        f"# Quantization Report: {name} -> {config.scheme}-{config.algorithm.upper()}",
        "",
        f"Generated: {now}",
        "",
        "## Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Base Model | `{config.model}` |",
        f"| Algorithm | {config.algorithm.upper()} |",
        f"| Scheme | {config.scheme} |",
        f"| Targets | {config.targets} |",
        f"| Ignored Layers | {', '.join(config.ignore_layers)} |",
        f"| Calibration Dataset | {config.calibration_dataset} ({config.dataset_config_name}) |",
        f"| Calibration Samples | {config.num_calibration_samples} |",
        f"| Max Sequence Length | {config.max_seq_length} |",
        f"| Device | {config.device} |",
    ]

    if config.algorithm == "gptq":
        lines.append(f"| Block Size | {config.block_size} |")
        lines.append(f"| Dampening | {config.dampening_frac} |")
        lines.append(f"| Act Order | {config.actorder} |")

    if config.smoothquant or "A8" in config.scheme:
        lines.append(f"| SmoothQuant | Enabled (strength={config.smoothing_strength}) |")

    lines.extend(
        [
            "",
            "## Size Comparison",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Original Size | {format_size(quant_result.original_size_bytes)} |",
            f"| Quantized Size | {format_size(quant_result.quantized_size_bytes)} |",
            f"| Reduction | {quant_result.reduction_pct:.0f}% |",
            "",
        ]
    )

    if (
        base_eval
        and quant_eval
        and math.isfinite(base_eval.perplexity)
        and math.isfinite(quant_eval.perplexity)
        and base_eval.perplexity > 0
    ):
        delta = quant_eval.perplexity - base_eval.perplexity
        pct = (delta / base_eval.perplexity) * 100.0

        lines.extend(
            [
                "## Perplexity Evaluation",
                "",
                "| Model | Perplexity |",
                "|---|---|",
                f"| Base (BF16) | {_format_ppl(base_eval.perplexity)} |",
                f"| Quantized ({config.scheme}) | {_format_ppl(quant_eval.perplexity)} |",
                f"| Delta | {delta:+.2f} ({_format_delta_pct(pct)}) |",
                "",
                "## Verdict",
                "",
            ]
        )
        if abs(pct) < 5.0:
            lines.append(
                f"Excellent. Perplexity increase of {pct:+.1f}% is negligible - "
                "the quantized model closely matches the original."
            )
        elif abs(pct) < 15.0:
            lines.append(
                f"Quantization successful. Perplexity increase of {pct:+.1f}% is "
                f"within typical bounds for {config.scheme} {config.algorithm.upper()} compression."
            )
        else:
            lines.append(
                f"Notable quality degradation. Perplexity increased by {pct:+.1f}%. "
                "Consider using a less aggressive scheme or more calibration samples."
            )
        lines.append("")
    elif config.skip_eval:
        lines.extend(
            [
                "## Perplexity Evaluation",
                "",
                "*Skipped (--no-eval flag was set).*",
                "",
            ]
        )

    lines.extend(
        [
            "## Timing",
            "",
            "| Stage | Duration |",
            "|---|---|",
            f"| Quantization | {format_duration(quant_result.elapsed_seconds)} |",
        ]
    )

    total = quant_result.elapsed_seconds
    if base_eval:
        lines.append(f"| Base Eval | {format_duration(base_eval.elapsed_seconds)} |")
        total += base_eval.elapsed_seconds
    if quant_eval:
        lines.append(f"| Quantized Eval | {format_duration(quant_eval.elapsed_seconds)} |")
        total += quant_eval.elapsed_seconds
    lines.append(f"| **Total** | **{format_duration(total)}** |")
    lines.append("")

    return _write_report(
        config.report_dir,
        f"{name}_{config.scheme}_{config.algorithm}",
        "\n".join(lines),
    )


def generate_comparison_report(
    model: str,
    results: Sequence[dict[str, Any]],
    report_dir: str = "reports",
) -> str:
    """Write a comparison markdown report for multiple quantization runs and return its path."""
    name = model_name_from_path(model)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = [
        f"# Quantization Comparison: {name}",
        "",
        f"Generated: {now}",
        "",
        "## Results Summary",
        "",
        "| Algorithm | Scheme | Size | Reduction | PPL | PPL Delta | Time |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['algorithm']} | {r['scheme']} | {r['size_str']} | "
            f"{r['reduction_pct']:.0f}% | {_format_ppl(float(r['quant_ppl']))} | "
            f"{_format_delta_pct(float(r['ppl_delta_pct']))} | {r['elapsed_str']} |"
        )
    lines.append("")

    if results:
        lines.extend(["## Best By Category", ""])
        smallest = min(results, key=lambda r: float(r.get("quant_size_bytes", float("inf"))))
        fastest = min(results, key=lambda r: float(r.get("elapsed_seconds", float("inf"))))
        lines.append(
            f"- **Smallest size**: {smallest['algorithm']} {smallest['scheme']} "
            f"({smallest['size_str']})"
        )

        finite_ppl = [r for r in results if math.isfinite(float(r.get("quant_ppl", float("nan"))))]
        if finite_ppl:
            best_ppl = min(finite_ppl, key=lambda r: float(r["quant_ppl"]))
            lines.append(
                f"- **Best quality**: {best_ppl['algorithm']} {best_ppl['scheme']} "
                f"(PPL {float(best_ppl['quant_ppl']):.2f})"
            )
        else:
            lines.append("- **Best quality**: N/A (evaluation skipped)")

        lines.append(
            f"- **Fastest**: {fastest['algorithm']} {fastest['scheme']} ({fastest['elapsed_str']})"
        )
        lines.append("")

    return _write_report(report_dir, f"{name}_comparison", "\n".join(lines))


def _write_report(report_dir: str, prefix: str, content: str) -> str:
    """Write report content to a collision-free timestamped markdown file."""
    out = pathlib.Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"{prefix}_{ts}.md"
    counter = 1
    while path.exists():
        path = out / f"{prefix}_{ts}_{counter}.md"
        counter += 1
    path.write_text(content, encoding="utf-8")
    return str(path)
