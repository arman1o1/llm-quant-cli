"""CLI entrypoint - argparse with ``quantize`` and ``compare`` subcommands."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

from llm_quant_cli import __version__


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add flags shared by both subcommands."""
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config file (optional).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="HuggingFace model ID or local path (e.g. Qwen/Qwen3-0.6B).",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "auto"],
        help="Device for quantization/eval (default: cpu).",
    )
    parser.add_argument(
        "--calibration-dataset",
        default=None,
        dest="calibration_dataset",
        help="Calibration dataset name (default: wikitext).",
    )
    parser.add_argument(
        "--calibration-samples",
        default=None,
        type=int,
        dest="num_calibration_samples",
        help="Number of calibration samples (default: 256).",
    )
    parser.add_argument(
        "--max-seq-length",
        default=None,
        type=int,
        dest="max_seq_length",
        help="Max sequence length for calibration (default: 4096).",
    )
    parser.add_argument(
        "--eval-tokens",
        default=None,
        type=int,
        dest="eval_max_tokens",
        help="Max tokens for perplexity eval (default: 5000).",
    )
    parser.add_argument(
        "--report-dir",
        default=None,
        dest="report_dir",
        help="Directory for generated reports (default: reports).",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        dest="skip_eval",
        help="Skip perplexity evaluation.",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        dest="skip_report",
        help="Skip report generation.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the full CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="llm-quant",
        description="Quantization Sandbox CLI - automate quantize, evaluate, and report.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    p_quant = subparsers.add_parser(
        "quantize",
        help="Quantize a single model with one scheme/algorithm.",
    )
    _add_common_args(p_quant)
    p_quant.add_argument(
        "--scheme",
        default=None,
        help="Quantization scheme: W4A16, W8A16, W8A8, W4A8, FP8, FP8_DYNAMIC.",
    )
    p_quant.add_argument(
        "--algorithm",
        default=None,
        choices=["gptq", "awq", "autoround", "rtn"],
        help="Quantization algorithm (default: gptq).",
    )
    p_quant.add_argument(
        "--output-dir",
        default=None,
        dest="output_dir",
        help="Output directory for quantized model (auto-generated if omitted).",
    )

    p_cmp = subparsers.add_parser(
        "compare",
        help="Compare multiple algorithms/schemes on the same model.",
    )
    _add_common_args(p_cmp)
    p_cmp.add_argument(
        "--schemes",
        nargs="+",
        default=["W4A16"],
        help="Schemes to compare (default: W4A16).",
    )
    p_cmp.add_argument(
        "--algorithms",
        nargs="+",
        default=["gptq", "rtn"],
        choices=["gptq", "awq", "autoround", "rtn"],
        help="Algorithms to compare (default: gptq rtn).",
    )

    return parser


def _extract_common_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Extract non-None shared CLI overrides for ``load_config``."""
    excluded = {"command", "config", "verbose", "schemes", "algorithms"}
    overrides: dict[str, Any] = {}
    for k, v in vars(args).items():
        if k in excluded or v is None:
            continue
        if isinstance(v, bool) and not v:
            continue
        overrides[k] = v
    return overrides


def cmd_quantize(args: argparse.Namespace) -> None:
    """Handle the ``quantize`` subcommand."""
    from llm_quant_cli.config import load_config
    from llm_quant_cli.evaluate import run_evaluation
    from llm_quant_cli.quantize import run_quantization
    from llm_quant_cli.report import generate_single_report
    from llm_quant_cli.utils import setup_logging

    logger = setup_logging(args.verbose)
    cli_overrides = _extract_common_overrides(args)
    config = load_config(args.config, verbose=args.verbose, **cli_overrides)

    quant_result = run_quantization(config)

    base_eval = None
    quant_eval = None
    if not config.skip_eval:
        base_eval, quant_eval = run_evaluation(config)

    if not config.skip_report:
        report_path = generate_single_report(config, quant_result, base_eval, quant_eval)
        logger.info("Report saved: %s", report_path)

    logger.info("All done.")


def cmd_compare(args: argparse.Namespace) -> None:
    """Handle the ``compare`` subcommand."""
    from llm_quant_cli.config import load_config
    from llm_quant_cli.evaluate import evaluate_model
    from llm_quant_cli.quantize import run_quantization
    from llm_quant_cli.report import generate_comparison_report
    from llm_quant_cli.utils import format_duration, format_size, setup_logging

    logger = setup_logging(args.verbose)
    shared_overrides = _extract_common_overrides(args)
    base_config = load_config(args.config, verbose=args.verbose, **shared_overrides)

    base_eval = None
    if not args.skip_eval:
        base_eval = evaluate_model(
            base_config.model,
            max_tokens=base_config.eval_max_tokens,
            stride=base_config.eval_stride,
            device=base_config.device,
        )

    all_results: list[dict[str, Any]] = []

    for scheme in args.schemes:
        for algorithm in args.algorithms:
            logger.info("-" * 50)
            logger.info("Running: %s x %s", scheme, algorithm)
            logger.info("-" * 50)

            variant_overrides = dict(shared_overrides)
            variant_overrides["scheme"] = scheme
            variant_overrides["algorithm"] = algorithm
            config = load_config(args.config, verbose=args.verbose, **variant_overrides)

            try:
                quant_result = run_quantization(config)

                quant_eval = None
                if not args.skip_eval:
                    quant_eval = evaluate_model(
                        quant_result.output_dir,
                        max_tokens=config.eval_max_tokens,
                        stride=config.eval_stride,
                        device=config.device,
                    )

                ppl_delta_pct = (
                    ((quant_eval.perplexity - base_eval.perplexity) / base_eval.perplexity) * 100.0
                    if base_eval and quant_eval and base_eval.perplexity > 0
                    else float("nan")
                )

                entry: dict[str, Any] = {
                    "scheme": scheme,
                    "algorithm": algorithm.upper(),
                    "size_str": format_size(quant_result.quantized_size_bytes),
                    "quant_size_bytes": quant_result.quantized_size_bytes,
                    "reduction_pct": quant_result.reduction_pct,
                    "quant_ppl": quant_eval.perplexity if quant_eval else float("nan"),
                    "base_ppl": base_eval.perplexity if base_eval else float("nan"),
                    "ppl_delta_pct": ppl_delta_pct,
                    "elapsed_seconds": quant_result.elapsed_seconds,
                    "elapsed_str": format_duration(quant_result.elapsed_seconds),
                }
                all_results.append(entry)
            except Exception:
                logger.exception("Failed: %s x %s", scheme, algorithm)

    if all_results and not args.skip_report:
        report_dir = args.report_dir or base_config.report_dir
        report_path = generate_comparison_report(base_config.model, all_results, report_dir)
        logger.info("Comparison report saved: %s", report_path)

    logger.info("All done. %d variants completed.", len(all_results))


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "quantize":
        cmd_quantize(args)
    elif args.command == "compare":
        cmd_compare(args)


if __name__ == "__main__":
    main()
