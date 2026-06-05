"""YAML config loader with CLI-arg merging and typed dataclass."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Optional

import yaml

from .utils import model_name_from_path


# ---------------------------------------------------------------------------
# Typed config
# ---------------------------------------------------------------------------

@dataclass
class QuantConfig:
    """All parameters for a single quantize-evaluate-report run."""

    # Model
    model: str = "Qwen/Qwen3-0.6B"

    # Quantization
    scheme: str = "W4A16"
    algorithm: str = "gptq"
    targets: str = "Linear"
    ignore_layers: list[str] = field(default_factory=lambda: ["lm_head"])
    block_size: int = 128
    dampening_frac: float = 0.01
    actorder: str = "static"

    # SmoothQuant
    smoothquant: bool = False
    smoothing_strength: float = 0.8

    # Calibration
    calibration_dataset: str = "wikitext"
    dataset_config_name: str = "wikitext-2-raw-v1"
    num_calibration_samples: int = 256
    max_seq_length: int = 4096

    # Evaluation
    eval_max_tokens: int = 5000
    eval_stride: int = 512

    # Output
    output_dir: Optional[str] = None
    report_dir: str = "reports"

    # Hardware
    device: str = "cpu"

    # Flags
    skip_eval: bool = False
    skip_report: bool = False
    verbose: bool = False

    def resolve_output_dir(self) -> str:
        """Auto-generate output_dir if not explicitly set."""
        if self.output_dir:
            return self.output_dir
        name = model_name_from_path(self.model)
        return str(
            pathlib.Path("../models") / f"{name}-{self.scheme}-{self.algorithm.upper()}"
        )


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------

def _flatten_yaml(data: dict) -> dict:
    """Flatten nested YAML sections into flat QuantConfig field names.

    Maps the nested YAML structure (calibration.num_samples, etc.) to the
    flat dataclass fields (num_calibration_samples, etc.).
    """
    flat: dict = {}

    # Top-level scalars
    for key in ("model", "scheme", "algorithm", "device"):
        if key in data:
            flat[key] = data[key]

    # calibration.*
    cal = data.get("calibration", {})
    if "dataset" in cal:
        flat["calibration_dataset"] = cal["dataset"]
    if "dataset_config_name" in cal:
        flat["dataset_config_name"] = cal["dataset_config_name"]
    if "num_samples" in cal:
        flat["num_calibration_samples"] = cal["num_samples"]
    if "max_seq_length" in cal:
        flat["max_seq_length"] = cal["max_seq_length"]

    # evaluation.*
    ev = data.get("evaluation", {})
    if "max_tokens" in ev:
        flat["eval_max_tokens"] = ev["max_tokens"]
    if "stride" in ev:
        flat["eval_stride"] = ev["stride"]

    # quantization.*
    q = data.get("quantization", {})
    for key in ("targets", "block_size", "dampening_frac", "actorder",
                "smoothquant", "smoothing_strength"):
        if key in q:
            flat[key] = q[key]
    if "ignore" in q:
        flat["ignore_layers"] = q["ignore"]

    # output.*
    out = data.get("output", {})
    if "model_dir" in out and out["model_dir"] is not None:
        flat["output_dir"] = out["model_dir"]
    if "report_dir" in out:
        flat["report_dir"] = out["report_dir"]

    return flat


def load_config(config_path: str | None = None, **cli_overrides) -> QuantConfig:
    """Build a ``QuantConfig`` from optional YAML + CLI overrides.

    Priority: CLI args  >  YAML file  >  dataclass defaults.
    """
    merged: dict = {}

    if config_path and pathlib.Path(config_path).is_file():
        with open(config_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        merged.update(_flatten_yaml(raw))

    # CLI overrides (only non-None values)
    for k, v in cli_overrides.items():
        if v is not None:
            merged[k] = v

    return QuantConfig(**merged)
