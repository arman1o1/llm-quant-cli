"""Perplexity evaluation via sliding-window NLL on Wikitext-2."""

from __future__ import annotations

import gc
import logging
import math
from dataclasses import dataclass

from .config import QuantConfig
from .utils import Timer, format_duration

logger = logging.getLogger("llm-quant")


@dataclass
class EvalResult:
    """Perplexity evaluation result for a single model."""

    model_path: str
    perplexity: float
    num_tokens: int
    elapsed_seconds: float


def calculate_perplexity(
    model,
    tokenizer,
    dataset,
    max_tokens: int = 5000,
    stride: int = 512,
) -> float:
    """Sliding-window perplexity on concatenated dataset text.

    Adapted from the course L4 notebook.
    """
    import torch

    encodings = tokenizer(
        "\n\n".join(dataset["text"]),
        return_tensors="pt",
        truncation=True,
        max_length=max_tokens,
    )
    input_ids = encodings.input_ids

    nlls: list = []
    prev_end = 0

    for begin_loc in range(0, input_ids.size(1), stride):
        end_loc = min(begin_loc + stride, input_ids.size(1))
        trg_len = end_loc - prev_end
        input_slice = input_ids[:, begin_loc:end_loc]
        target_slice = input_slice.clone()
        target_slice[:, :-trg_len] = -100
        with torch.no_grad():
            loss = model(input_slice, labels=target_slice).loss
            nlls.append(loss * trg_len)
        prev_end = end_loc

    return math.exp(torch.stack(nlls).sum().item() / prev_end)


def evaluate_model(
    model_path: str,
    max_tokens: int = 5000,
    stride: int = 512,
    device: str = "cpu",
) -> EvalResult:
    """Load a model, compute Wikitext-2 perplexity, then free memory.

    Designed to be called twice — once for the base model, once for the
    quantized model — loading and unloading each to avoid OOM.
    """
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Evaluating perplexity: %s", model_path)

    # Suppress llmcompressor decompression logs
    logging.getLogger("llmcompressor").setLevel(logging.WARNING)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map=device, dtype=torch.bfloat16,
    )
    model.eval()

    test_data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    logger.info("Loaded %d test samples", len(test_data))

    with Timer("Perplexity eval", logger) as t:
        ppl = calculate_perplexity(model, tokenizer, test_data, max_tokens, stride)

    tokens_evaluated = min(max_tokens, sum(len(tokenizer.encode(s)) for s in test_data["text"][:100]))

    # Free memory
    del model, tokenizer
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    logger.info("Perplexity: %.2f (%s)", ppl, format_duration(t.elapsed))

    return EvalResult(
        model_path=model_path,
        perplexity=ppl,
        num_tokens=tokens_evaluated,
        elapsed_seconds=t.elapsed,
    )


def run_evaluation(config: QuantConfig) -> tuple[EvalResult, EvalResult]:
    """Evaluate both the base and quantized models, return (base, quantized)."""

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

    delta = quant_result.perplexity - base_result.perplexity
    pct = (delta / base_result.perplexity) * 100
    logger.info(
        "Perplexity delta: %+.2f (%+.1f%%)",
        delta,
        pct,
    )

    return base_result, quant_result
