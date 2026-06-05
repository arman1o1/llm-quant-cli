"""Shared utilities: sizing, formatting, logging, timing."""

from __future__ import annotations

import logging
import pathlib
import time
from contextlib import contextmanager


# ---------------------------------------------------------------------------
# File / directory sizing
# ---------------------------------------------------------------------------

def folder_size(path: str | pathlib.Path) -> int:
    """Recursively sum file sizes under *path* (bytes). Returns 0 if missing."""
    p = pathlib.Path(path)
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def format_size(nbytes: int) -> str:
    """Human-readable size string (KB / MB / GB)."""
    if nbytes == 0:
        return "0 B"
    if nbytes < 1024**2:
        return f"{nbytes / 1024:.1f} KB"
    if nbytes < 1024**3:
        return f"{nbytes / 1024**2:.1f} MB"
    return f"{nbytes / 1024**3:.2f} GB"


# ---------------------------------------------------------------------------
# Duration formatting
# ---------------------------------------------------------------------------

def format_duration(seconds: float) -> str:
    """Format elapsed seconds as ``Xm Ys`` or ``Xs``."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.0f}s"


# ---------------------------------------------------------------------------
# Model name helpers
# ---------------------------------------------------------------------------

def model_name_from_path(path_or_id: str) -> str:
    """Extract a clean model name from an HF model ID or local path.

    ``Qwen/Qwen3-0.6B``  → ``Qwen3-0.6B``
    ``../models/Qwen3-0.6B`` → ``Qwen3-0.6B``
    """
    return pathlib.Path(path_or_id).name


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure root logger and return a logger named ``llm-quant``."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("llm-quant")


# ---------------------------------------------------------------------------
# Timer context manager
# ---------------------------------------------------------------------------

@contextmanager
def Timer(label: str = "", logger: logging.Logger | None = None):
    """Context manager that yields elapsed seconds on exit.

    Usage::

        with Timer("quantization", logger) as t:
            do_work()
        print(t.elapsed)
    """

    class _Timer:
        elapsed: float = 0.0

    t = _Timer()
    start = time.perf_counter()
    try:
        yield t
    finally:
        t.elapsed = time.perf_counter() - start
        if logger:
            logger.info("%s completed in %s", label, format_duration(t.elapsed))
