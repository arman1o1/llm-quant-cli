"""Tests for llm_quant_cli.utils."""

from __future__ import annotations

from pathlib import Path

from llm_quant_cli.utils import (
    Timer,
    folder_size,
    format_duration,
    format_size,
    model_name_from_path,
)


def test_folder_size_and_format_size(tmp_path: Path) -> None:
    assert folder_size(tmp_path / "missing") == 0
    (tmp_path / "a.bin").write_bytes(b"x" * 512)
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.bin").write_bytes(b"y" * 1024)
    assert folder_size(tmp_path) == 1536

    assert format_size(0) == "0 B"
    assert format_size(500) == "500 B"
    assert format_size(2048) == "2.0 KB"
    assert format_size(5 * 1024**2) == "5.0 MB"
    assert format_size(2 * 1024**3) == "2.00 GB"


def test_format_duration_handles_60s_rounding_boundary() -> None:
    """Regression test: 59.96s must not become '60.0s' and 119.6s must not become '1m 60s'."""
    assert format_duration(12.34) == "12.3s"
    assert format_duration(59.96) == "1m 0s"
    assert format_duration(119.6) == "2m 0s"
    assert format_duration(125.0) == "2m 5s"


def test_model_name_from_path_and_timer() -> None:
    assert model_name_from_path("Qwen/Qwen3-0.6B") == "Qwen3-0.6B"
    assert model_name_from_path("models/Qwen3-0.6B/") == "Qwen3-0.6B"

    with Timer("test") as t:
        _ = sum(range(100))
    assert t.elapsed >= 0.0
