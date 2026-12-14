"""Tests for llm_quant_cli.quantize recipe builder and runner."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from llm_quant_cli.config import QuantConfig
from llm_quant_cli.quantize import build_recipe


def _fake_import_class(_module_path: str, class_name: str) -> Any:
    def _factory(**kwargs: Any) -> dict[str, Any]:
        return {"class": class_name, **kwargs}

    return _factory


def test_build_recipe_gptq_w4a16() -> None:
    cfg = QuantConfig(algorithm="gptq", scheme="W4A16", block_size=64)
    with patch("llm_quant_cli.quantize._import_class", side_effect=_fake_import_class):
        recipe = build_recipe(cfg)

    assert len(recipe) == 1
    assert recipe[0]["class"] == "GPTQModifier"
    assert recipe[0]["scheme"] == "W4A16"
    assert recipe[0]["block_size"] == 64


def test_build_recipe_awq_adds_trailing_quantization_modifier() -> None:
    cfg = QuantConfig(algorithm="awq", scheme="W4A16")
    with patch("llm_quant_cli.quantize._import_class", side_effect=_fake_import_class):
        recipe = build_recipe(cfg)

    assert [m["class"] for m in recipe] == ["AWQModifier", "QuantizationModifier"]
    assert "scheme" not in recipe[0]
    assert recipe[1]["scheme"] == "W4A16"


def test_build_recipe_auto_enables_smoothquant_for_a8_schemes() -> None:
    cfg = QuantConfig(algorithm="rtn", scheme="W8A8", smoothquant=False, smoothing_strength=0.75)
    with patch("llm_quant_cli.quantize._import_class", side_effect=_fake_import_class):
        recipe = build_recipe(cfg)

    assert [m["class"] for m in recipe] == ["SmoothQuantModifier", "QuantizationModifier"]
    assert recipe[0]["smoothing_strength"] == 0.75
    assert recipe[1]["scheme"] == "W8A8"
