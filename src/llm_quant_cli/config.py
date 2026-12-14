"""YAML config loader with CLI-arg merging and validated typed dataclass."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any

import yaml

from llm_quant_cli.utils import model_name_from_path

SUPPORTED_ALGORITHMS = frozenset({"gptq", "awq", "autoround", "rtn"})


@dataclass
class QuantConfig:
    """All validated parameters for a single quantize-evaluate-report run."""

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
    output_dir: str | None = None
    report_dir: str = "reports"

    # Hardware
    device: str = "cpu"

    # Flags
    skip_eval: bool = False
    skip_report: bool = False
    verbose: bool = False

    def __post_init__(self) -> None:
        self.algorithm = self.algorithm.lower()
        if self.algorithm not in SUPPORTED_ALGORITHMS:
            allowed = ", ".join(sorted(SUPPORTED_ALGORITHMS))
            raise ValueError(
                f"Unsupported algorithm {self.algorithm!r}. Must be one of: {allowed}."
            )
        if self.block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {self.block_size}.")
        if not (0.0 <= self.dampening_frac <= 1.0):
            raise ValueError(f"dampening_frac must be in [0.0, 1.0], got {self.dampening_frac}.")
        if not (0.0 <= self.smoothing_strength <= 1.0):
            raise ValueError(
                f"smoothing_strength must be in [0.0, 1.0], got {self.smoothing_strength}."
            )
        if self.num_calibration_samples < 0:
            raise ValueError(
                f"num_calibration_samples must be >= 0, got {self.num_calibration_samples}."
            )
        if self.max_seq_length <= 0:
            raise ValueError(f"max_seq_length must be > 0, got {self.max_seq_length}.")
        if self.eval_max_tokens <= 0:
            raise ValueError(f"eval_max_tokens must be > 0, got {self.eval_max_tokens}.")
        if self.eval_stride <= 0:
            raise ValueError(f"eval_stride must be > 0, got {self.eval_stride}.")

    def resolve_output_dir(self) -> str:
        """Auto-generate a repo-local ``models/`` output directory if not explicitly set."""
        if self.output_dir:
            return self.output_dir
        name = model_name_from_path(self.model)
        return str(pathlib.Path("models") / f"{name}-{self.scheme}-{self.algorithm.upper()}")


def _flatten_yaml(data: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested YAML sections into flat ``QuantConfig`` field names."""
    flat: dict[str, Any] = {}

    for key in ("model", "scheme", "algorithm", "device"):
        if key in data:
            flat[key] = data[key]

    cal = data.get("calibration") or {}
    if "dataset" in cal:
        flat["calibration_dataset"] = cal["dataset"]
    if "dataset_config_name" in cal:
        flat["dataset_config_name"] = cal["dataset_config_name"]
    if "num_samples" in cal:
        flat["num_calibration_samples"] = cal["num_samples"]
    if "max_seq_length" in cal:
        flat["max_seq_length"] = cal["max_seq_length"]

    ev = data.get("evaluation") or {}
    if "max_tokens" in ev:
        flat["eval_max_tokens"] = ev["max_tokens"]
    if "stride" in ev:
        flat["eval_stride"] = ev["stride"]

    q = data.get("quantization") or {}
    for key in (
        "targets",
        "block_size",
        "dampening_frac",
        "actorder",
        "smoothquant",
        "smoothing_strength",
    ):
        if key in q:
            flat[key] = q[key]
    if "ignore" in q:
        flat["ignore_layers"] = q["ignore"]

    out = data.get("output") or {}
    if "model_dir" in out and out["model_dir"] is not None:
        flat["output_dir"] = out["model_dir"]
    if "report_dir" in out:
        flat["report_dir"] = out["report_dir"]

    return flat


def load_config(config_path: str | pathlib.Path | None = None, **cli_overrides: Any) -> QuantConfig:
    """Build a ``QuantConfig`` from optional YAML + CLI overrides.

    Priority: CLI args > YAML file > dataclass defaults.
    Raises ``FileNotFoundError`` if ``config_path`` is explicitly provided but does not exist.
    """
    merged: dict[str, Any] = {}

    if config_path is not None:
        path = pathlib.Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config file '{path}' must contain a YAML mapping.")
        merged.update(_flatten_yaml(raw))

    for k, v in cli_overrides.items():
        if v is not None:
            merged[k] = v

    return QuantConfig(**merged)
