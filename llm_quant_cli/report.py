"""Markdown report generator for quantization results."""

from __future__ import annotations

import pathlib
from datetime import datetime

from .config import QuantConfig
from .evaluate import EvalResult
from .quantize import QuantResult
from .utils import format_duration, format_size, model_name_from_path


# ---------------------------------------------------------------------------
# Single-run report
# ---------------------------------------------------------------------------

def generate_single_report(
    config: QuantConfig,
    quant_result: QuantResult,
    base_eval: EvalResult | None = None,
    quant_eval: EvalResult | None = None,
) -> str:
    """Build a markdown report for a single quantize+eval run.

    Returns the report as a string and writes it to disk.
    """
    name = model_name_from_path(config.model)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = []
    _add = lines.append

    _add(f"# Quantization Report: {name} → {config.scheme}-{config.algorithm.upper()}")
    _add("")
    _add(f"Generated: {now}")
    _add("")

    # ── Configuration table ──────────────────────────────────────────────
    _add("## Configuration")
    _add("")
    _add("| Parameter | Value |")
    _add("|---|---|")
    _add(f"| Base Model | `{config.model}` |")
    _add(f"| Algorithm | {config.algorithm.upper()} |")
    _add(f"| Scheme | {config.scheme} |")
    _add(f"| Targets | {config.targets} |")
    _add(f"| Ignored Layers | {', '.join(config.ignore_layers)} |")
    _add(f"| Calibration Dataset | {config.calibration_dataset} ({config.dataset_config_name}) |")
    _add(f"| Calibration Samples | {config.num_calibration_samples} |")
    _add(f"| Max Sequence Length | {config.max_seq_length} |")
    _add(f"| Device | {config.device} |")

    if config.algorithm == "gptq":
        _add(f"| Block Size | {config.block_size} |")
        _add(f"| Dampening | {config.dampening_frac} |")
        _add(f"| Act Order | {config.actorder} |")

    if config.smoothquant or "A8" in config.scheme:
        _add(f"| SmoothQuant | Enabled (strength={config.smoothing_strength}) |")

    _add("")

    # ── Size comparison ──────────────────────────────────────────────────
    _add("## Size Comparison")
    _add("")
    _add("| Metric | Value |")
    _add("|---|---|")
    _add(f"| Original Size | {format_size(quant_result.original_size_bytes)} |")
    _add(f"| Quantized Size | {format_size(quant_result.quantized_size_bytes)} |")
    _add(f"| Reduction | {quant_result.reduction_pct:.0f}% |")
    _add("")

    # ── Perplexity ───────────────────────────────────────────────────────
    if base_eval and quant_eval:
        delta = quant_eval.perplexity - base_eval.perplexity
        pct = (delta / base_eval.perplexity) * 100

        _add("## Perplexity Evaluation")
        _add("")
        _add("| Model | Perplexity |")
        _add("|---|---|")
        _add(f"| Base (BF16) | {base_eval.perplexity:.2f} |")
        _add(f"| Quantized ({config.scheme}) | {quant_eval.perplexity:.2f} |")
        _add(f"| Delta | {delta:+.2f} ({pct:+.1f}%) |")
        _add("")

        # Verdict
        _add("## Verdict")
        _add("")
        if abs(pct) < 5:
            _add(
                f"✅ Excellent. Perplexity increase of {pct:+.1f}% is negligible — "
                f"the quantized model closely matches the original."
            )
        elif abs(pct) < 15:
            _add(
                f"✅ Quantization successful. Perplexity increase of {pct:+.1f}% is "
                f"within typical bounds for {config.scheme} {config.algorithm.upper()} "
                f"compression."
            )
        else:
            _add(
                f"⚠️ Notable quality degradation. Perplexity increased by {pct:+.1f}%. "
                f"Consider using a less aggressive scheme or more calibration samples."
            )
        _add("")
    elif config.skip_eval:
        _add("## Perplexity Evaluation")
        _add("")
        _add("*Skipped (--no-eval flag was set).*")
        _add("")

    # ── Timing ───────────────────────────────────────────────────────────
    _add("## Timing")
    _add("")
    _add("| Stage | Duration |")
    _add("|---|---|")
    _add(f"| Quantization | {format_duration(quant_result.elapsed_seconds)} |")

    total = quant_result.elapsed_seconds
    if base_eval:
        _add(f"| Base Eval | {format_duration(base_eval.elapsed_seconds)} |")
        total += base_eval.elapsed_seconds
    if quant_eval:
        _add(f"| Quantized Eval | {format_duration(quant_eval.elapsed_seconds)} |")
        total += quant_eval.elapsed_seconds
    _add(f"| **Total** | **{format_duration(total)}** |")
    _add("")

    report_text = "\n".join(lines)

    # Write to disk
    report_path = _write_report(
        config.report_dir,
        f"{name}_{config.scheme}_{config.algorithm}",
        report_text,
    )

    return report_path


# ---------------------------------------------------------------------------
# Comparison report
# ---------------------------------------------------------------------------

def generate_comparison_report(
    model: str,
    results: list[dict],
    report_dir: str = "reports",
) -> str:
    """Build a comparison markdown table for multiple quantization runs.

    Each entry in *results* should have keys:
        scheme, algorithm, size_str, reduction_pct,
        base_ppl, quant_ppl, ppl_delta_pct, elapsed_str
    """
    name = model_name_from_path(model)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = []
    _add = lines.append

    _add(f"# Quantization Comparison: {name}")
    _add("")
    _add(f"Generated: {now}")
    _add("")

    # Summary table
    _add("## Results Summary")
    _add("")
    _add("| Algorithm | Scheme | Size | Reduction | PPL | PPL Delta | Time |")
    _add("|---|---|---|---|---|---|---|")
    for r in results:
        _add(
            f"| {r['algorithm']} | {r['scheme']} | {r['size_str']} | "
            f"{r['reduction_pct']:.0f}% | {r['quant_ppl']:.2f} | "
            f"{r['ppl_delta_pct']:+.1f}% | {r['elapsed_str']} |"
        )
    _add("")

    # Best-in-class
    if results:
        _add("## Best By Category")
        _add("")
        smallest = min(results, key=lambda r: r.get("quant_size_bytes", float("inf")))
        best_ppl = min(results, key=lambda r: r.get("quant_ppl", float("inf")))
        fastest = min(results, key=lambda r: r.get("elapsed_seconds", float("inf")))
        _add(f"- **Smallest size**: {smallest['algorithm']} {smallest['scheme']} ({smallest['size_str']})")
        _add(f"- **Best quality**: {best_ppl['algorithm']} {best_ppl['scheme']} (PPL {best_ppl['quant_ppl']:.2f})")
        _add(f"- **Fastest**: {fastest['algorithm']} {fastest['scheme']} ({fastest['elapsed_str']})")
        _add("")

    report_text = "\n".join(lines)

    report_path = _write_report(report_dir, f"{name}_comparison", report_text)
    return report_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_report(report_dir: str, prefix: str, content: str) -> str:
    """Write report content to ``{report_dir}/{prefix}_{timestamp}.md``."""
    out = pathlib.Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"{prefix}_{ts}.md"
    path.write_text(content, encoding="utf-8")
    return str(path)
