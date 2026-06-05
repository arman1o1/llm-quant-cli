"""Quantization engine — wraps llmcompressor oneshot()."""

from __future__ import annotations

import gc
import importlib
import logging
from dataclasses import dataclass

from .config import QuantConfig
from .utils import Timer, folder_size, format_duration, format_size

logger = logging.getLogger("llm-quant")

# ---------------------------------------------------------------------------
# Modifier registry
# ---------------------------------------------------------------------------

MODIFIER_MAP: dict[str, dict] = {
    "gptq": {
        "class": "GPTQModifier",
        "module": "llmcompressor.modifiers.quantization",
        "extra_params": {"block_size", "dampening_frac", "actorder"},
    },
    "awq": {
        "class": "AWQModifier",
        "module": "llmcompressor.modifiers.awq",
        "needs_quant_modifier": True,
    },
    "autoround": {
        "class": "AutoRoundModifier",
        "module": "llmcompressor.modifiers.autoround",
        "extra_params": set(),
    },
    "rtn": {
        "class": "QuantizationModifier",
        "module": "llmcompressor.modifiers.quantization",
    },
}


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class QuantResult:
    """Quantization outcome."""

    output_dir: str
    original_size_bytes: int
    quantized_size_bytes: int
    reduction_pct: float
    elapsed_seconds: float
    scheme: str
    algorithm: str
    model_name: str


# ---------------------------------------------------------------------------
# Recipe builder
# ---------------------------------------------------------------------------

def _import_class(module_path: str, class_name: str):
    """Dynamically import a class from a dotted module path."""
    try:
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)
    except (ModuleNotFoundError, AttributeError):
        # Fallback: some llmcompressor versions export all modifiers
        # from the quantization submodule
        fallback = "llmcompressor.modifiers.quantization"
        if module_path != fallback:
            mod = importlib.import_module(fallback)
            return getattr(mod, class_name)
        raise


def build_recipe(config: QuantConfig) -> list:
    """Assemble the correct modifier chain for the given config.

    Order: [SmoothQuant?] → main modifier → [QuantizationModifier for AWQ?]
    """
    recipe: list = []

    # 1. Optional SmoothQuant pre-processing (auto for W*A8 schemes)
    if config.smoothquant or "A8" in config.scheme:
        SmoothQuantModifier = _import_class(
            "llmcompressor.modifiers.smoothquant", "SmoothQuantModifier"
        )
        recipe.append(SmoothQuantModifier(smoothing_strength=config.smoothing_strength))
        logger.info(
            "SmoothQuant enabled (strength=%.2f)", config.smoothing_strength
        )

    # 2. Main modifier
    entry = MODIFIER_MAP[config.algorithm]
    ModClass = _import_class(entry["module"], entry["class"])

    # Build kwargs common to all modifiers
    kwargs: dict = {
        "targets": config.targets,
        "ignore": config.ignore_layers,
    }
    # Only modifiers with a 'scheme' param (GPTQ, AutoRound, RTN)
    # AWQ gets scheme via the trailing QuantizationModifier
    if config.algorithm != "awq":
        kwargs["scheme"] = config.scheme

    # GPTQ-specific params
    extra = entry.get("extra_params", set())
    if "block_size" in extra:
        kwargs["block_size"] = config.block_size
    if "dampening_frac" in extra:
        kwargs["dampening_frac"] = config.dampening_frac
    if "actorder" in extra:
        kwargs["actorder"] = config.actorder

    recipe.append(ModClass(**kwargs))

    # 3. AWQ needs a trailing QuantizationModifier
    if entry.get("needs_quant_modifier"):
        QuantizationModifier = _import_class(
            "llmcompressor.modifiers.quantization", "QuantizationModifier"
        )
        recipe.append(
            QuantizationModifier(
                targets=config.targets,
                scheme=config.scheme,
                ignore=config.ignore_layers,
            )
        )

    logger.info("Recipe: %s", " → ".join(type(m).__name__ for m in recipe))
    return recipe


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def run_quantization(config: QuantConfig) -> QuantResult:
    """Quantize a model according to *config* and return results.

    Steps:
        1. Measure original model size
        2. Build recipe (modifier chain)
        3. Run ``oneshot()``
        4. Measure quantized model size
        5. Return ``QuantResult``
    """
    from llmcompressor import oneshot  # lazy — heavy import

    output_dir = config.resolve_output_dir()

    # Measure original size
    original_size = folder_size(config.model)
    if original_size == 0:
        logger.info(
            "Model '%s' looks like an HF Hub ID — original size will be "
            "measured after download (may be approximate).",
            config.model,
        )

    # Build recipe
    recipe = build_recipe(config)

    # Determine calibration needs
    is_data_free = config.scheme in ("FP8", "FP8_DYNAMIC") and config.algorithm == "rtn"
    cal_samples = 0 if is_data_free else config.num_calibration_samples

    logger.info("Quantizing %s → %s with %s", config.model, config.scheme, config.algorithm)
    logger.info("Output: %s", output_dir)
    if is_data_free:
        logger.info("Data-free quantization (no calibration needed)")
    else:
        logger.info(
            "Calibration: %s (%d samples, seq_len=%d)",
            config.calibration_dataset,
            cal_samples,
            config.max_seq_length,
        )

    # Run oneshot
    oneshot_kwargs: dict = {
        "model": config.model,
        "recipe": recipe,
        "output_dir": output_dir,
        "max_seq_length": config.max_seq_length,
        "num_calibration_samples": cal_samples,
    }
    if not is_data_free:
        oneshot_kwargs["dataset"] = config.calibration_dataset
        if config.dataset_config_name:
            oneshot_kwargs["dataset_config_name"] = config.dataset_config_name

    if config.device == "cpu":
        oneshot_kwargs["device_map"] = "cpu"

    with Timer("Quantization", logger) as t:
        oneshot(**oneshot_kwargs)

    # Clean up GPU/CPU memory
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    # Measure sizes
    quantized_size = folder_size(output_dir)
    # Re-measure original if it was an HF ID (resolve cache path)
    if original_size == 0:
        try:
            from huggingface_hub import scan_cache_dir
            cache_info = scan_cache_dir()
            for repo in cache_info.repos:
                if repo.repo_id == config.model:
                    original_size = repo.size_on_disk
                    break
        except Exception:
            pass
        if original_size == 0:
            logger.warning(
                "Could not determine original model size for HF Hub model '%s'. "
                "Size reduction will be reported as 0%%.",
                config.model,
            )

    reduction = (1 - quantized_size / original_size) * 100 if original_size > 0 else 0

    result = QuantResult(
        output_dir=output_dir,
        original_size_bytes=original_size,
        quantized_size_bytes=quantized_size,
        reduction_pct=reduction,
        elapsed_seconds=t.elapsed,
        scheme=config.scheme,
        algorithm=config.algorithm,
        model_name=config.model,
    )

    logger.info(
        "Done. %s → %s (%.0f%% reduction) in %s",
        format_size(original_size),
        format_size(quantized_size),
        reduction,
        format_duration(t.elapsed),
    )
    return result
