"""Shared utilities: sizing, formatting, logging, and timing."""

from __future__ import annotations

import logging
import pathlib
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


def folder_size(path: str | pathlib.Path) -> int:
    """Recursively sum file sizes under *path* (bytes). Returns 0 if missing."""
    p = pathlib.Path(path)
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def format_size(nbytes: int) -> str:
    """Human-readable size string (B / KB / MB / GB)."""
    if nbytes <= 0:
        return "0 B"
    if nbytes < 1024:
        return f"{nbytes} B"
    if nbytes < 1024**2:
        return f"{nbytes / 1024:.1f} KB"
    if nbytes < 1024**3:
        return f"{nbytes / 1024**2:.1f} MB"
    return f"{nbytes / 1024**3:.2f} GB"


def format_duration(seconds: float) -> str:
    """Format elapsed seconds as ``Xm Ys`` or ``Xs`` without 60s rounding overflow."""
    safe = max(0.0, float(seconds))
    if round(safe, 1) < 60.0:
        return f"{safe:.1f}s"
    total_whole_secs = round(safe)
    minutes, secs = divmod(total_whole_secs, 60)
    return f"{minutes}m {secs}s"


def model_name_from_path(path_or_id: str) -> str:
    """Extract a clean model name from an HF model ID or local path."""
    return pathlib.Path(path_or_id.rstrip("/\\")).name


def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure logger named ``llm-quant`` without clobbering existing handlers."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("llm-quant")
    logger.setLevel(level)
    return logger


@dataclass
class _TimerState:
    elapsed: float = 0.0


@contextmanager
def Timer(label: str = "", logger: logging.Logger | None = None) -> Iterator[_TimerState]:
    """Context manager that records elapsed wall-clock seconds."""
    state = _TimerState()
    start = time.perf_counter()
    try:
        yield state
    finally:
        state.elapsed = time.perf_counter() - start
        if logger is not None:
            logger.info("%s completed in %s", label, format_duration(state.elapsed))
