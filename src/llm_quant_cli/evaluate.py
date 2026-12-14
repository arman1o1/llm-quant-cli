"""Perplexity evaluation via true sliding-window NLL on Wikitext-2."""

from __future__ import annotations

import gc
import logging
import math
from dataclasses import dataclass
from typing import Any

from llm_quant_cli.config import QuantConfig
from llm_quant_cli.utils import Timer, format_duration

logger = logging.getLogger("llm-quant")


@dataclass(frozen=True, slots=True)
class EvalResult:
    """Perplexity evaluation result for a single model."""

    model_path: str
    perplexity: float
    num_tokens: int
    elapsed_seconds: float


def calculate_perplexity(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    max_tokens: int = 5000,
    stride: int = 512,
    window_size: int | None = None,
) -> tuple[float, int]:
    """Compute true context-windowed sliding-window perplexity and exact token count.

    Returns ``(perplexity, num_tokens_evaluated)``.
    """
    import torch

    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride}.")
    if window_size is not None and window_size <= 0:
        raise ValueError(f"window_size must be > 0, got {window_size}.")

    encodings = tokenizer(
        "\n\n".join(dataset["text"]),
        return_tensors="pt",
        truncation=True,
        max_length=max_tokens,
    )
    input_ids = encodings.input_ids
    seq_len = int(input_ids.size(1))
    if seq_len < 2:
        return float("nan"), 0

    model_max_len = getattr(getattr(model, "config", None), "max_position_embeddings", 2048)
    max_len = window_size if window_size is not None else int(model_max_len)
    effective_window = min(max_len, seq_len)
    step = min(stride, effective_window)
    model_device = getattr(model, "device", None)

    nlls: list[Any] = []
    prev_end = 0

    for begin_loc in range(0, seq_len, step):
        end_loc = min(begin_loc + effective_window, seq_len)
        trg_len = end_loc - prev_end
        input_slice = input_ids[:, begin_loc:end_loc]
        if model_device is not None:
            input_slice = input_slice.to(model_device)
        target_slice = input_slice.clone()
        if trg_len < target_slice.size(1):
            target_slice[:, :-trg_len] = -100
        with torch.no_grad():
            loss = model(input_slice, labels=target_slice).loss
            nlls.append(loss * trg_len)
        prev_end = end_loc
        if end_loc == seq_len:
            break

    ppl = math.exp(torch.stack(nlls).sum().item() / prev_end)
    return ppl, prev_end


def evaluate_model(
    model_path: str,
    max_tokens: int = 5000,
    stride: int = 512,
    device: str = "cpu",
) -> EvalResult:
    """Load a model, compute Wikitext-2 sliding-window perplexity, then free memory."""
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Evaluating perplexity: %s", model_path)
    logging.getLogger("llmcompressor").setLevel(logging.WARNING)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=device,
        dtype=torch.bfloat16,
    )
    model.eval()

    test_data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    logger.info("Loaded %d test samples", len(test_data))

    with Timer("Perplexity eval", logger) as t:
        ppl, tokens_evaluated = calculate_perplexity(
            model,
            tokenizer,
            test_data,
            max_tokens=max_tokens,
            stride=stride,
        )

    del model, tokenizer
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    logger.info(
        "Perplexity: %.2f (%d tokens, %s)", ppl, tokens_evaluated, format_duration(t.elapsed)
    )

    return EvalResult(
        model_path=model_path,
        perplexity=ppl,
        num_tokens=tokens_evaluated,
        elapsed_seconds=t.elapsed,
    )


def run_evaluation(config: QuantConfig) -> tuple[EvalResult, EvalResult]:
    """Evaluate both the base and quantized models, returning ``(base, quantized)``."""
    output_dir = config.resolve_output_dir()

    base_result = evaluate_model(
        config.model,
        max_tokens=config.eval_max_tokens,
        stride=config.eval_stride,
        device=config.device,
    )

    quant_result = evaluate_model(
        output_dir,
        max_tokens=config.eval_max_tokens,
        stride=config.eval_stride,
        device=config.device,
    )

    if base_result.perplexity > 0 and math.isfinite(base_result.perplexity):
        delta = quant_result.perplexity - base_result.perplexity
        pct = (delta / base_result.perplexity) * 100.0
        logger.info("Perplexity delta: %+.2f (%+.1f%%)", delta, pct)

    return base_result, quant_result
