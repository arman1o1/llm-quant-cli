"""Tests for llm_quant_cli.evaluate."""

from __future__ import annotations

import contextlib
import math
import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest

from llm_quant_cli.evaluate import calculate_perplexity


class _FakeScalar:
    """Minimal scalar tensor supporting multiplication, sum(), and item()."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __mul__(self, other: int | float) -> _FakeScalar:
        return _FakeScalar(self.value * float(other))

    def sum(self) -> _FakeScalar:
        return self

    def item(self) -> float:
        return self.value


class _FakeTensor:
    """Minimal 2D integer tensor supporting slicing, cloning, masking, and .to()."""

    def __init__(self, rows: list[list[int]], device: str = "cpu") -> None:
        self.rows = rows
        self.device = device

    def size(self, dim: int) -> int:
        if dim == 0:
            return len(self.rows)
        if dim == 1:
            return len(self.rows[0]) if self.rows else 0
        raise IndexError(dim)

    def clone(self) -> _FakeTensor:
        return _FakeTensor([list(r) for r in self.rows], device=self.device)

    def to(self, device: Any) -> _FakeTensor:
        return _FakeTensor([list(r) for r in self.rows], device=str(device))

    def __getitem__(self, key: tuple[slice, slice]) -> _FakeTensor:
        row_slice, col_slice = key
        return _FakeTensor([r[col_slice] for r in self.rows[row_slice]], device=self.device)

    def __setitem__(self, key: tuple[slice, slice], value: int) -> None:
        row_slice, col_slice = key
        for row in self.rows[row_slice]:
            start, stop, step = col_slice.indices(len(row))
            for idx in range(start, stop, step):
                row[idx] = value


def _install_fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register a lightweight fake ``torch`` module for offline tests."""
    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_torch.stack = lambda items: _FakeScalar(sum(x.value for x in items))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


@dataclass
class _FakeEncoding:
    input_ids: _FakeTensor


class _FakeTokenizer:
    def __init__(self, token_count: int) -> None:
        self.token_count = token_count

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        truncation: bool = True,
        max_length: int = 5000,
    ) -> _FakeEncoding:
        del text, return_tensors, truncation
        n = min(self.token_count, max_length)
        return _FakeEncoding(input_ids=_FakeTensor([list(range(n))]))


class _FakeModel:
    def __init__(
        self,
        max_position_embeddings: int = 2048,
        device: str | None = "cpu",
        loss_value: float = 2.0,
    ) -> None:
        self.config = types.SimpleNamespace(max_position_embeddings=max_position_embeddings)
        self.device = device
        self.loss_value = loss_value
        self.calls: list[tuple[list[int], list[int], str]] = []

    def __call__(self, input_slice: _FakeTensor, labels: _FakeTensor) -> Any:
        self.calls.append((list(input_slice.rows[0]), list(labels.rows[0]), input_slice.device))
        assert input_slice.device == labels.device
        return types.SimpleNamespace(loss=_FakeScalar(self.loss_value))


def test_calculate_perplexity_sliding_window_and_device_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch)
    model = _FakeModel(max_position_embeddings=16, device="cuda:0", loss_value=2.0)
    tokenizer = _FakeTokenizer(token_count=10)

    ppl, num_tokens = calculate_perplexity(
        model,
        tokenizer,
        {"text": ["sample text"]},
        max_tokens=100,
        stride=3,
        window_size=4,
    )

    assert num_tokens == 10
    assert ppl == pytest.approx(math.exp(2.0))
    assert model.calls == [
        ([0, 1, 2, 3], [0, 1, 2, 3], "cuda:0"),
        ([3, 4, 5, 6], [-100, 4, 5, 6], "cuda:0"),
        ([6, 7, 8, 9], [-100, 7, 8, 9], "cuda:0"),
    ]


@pytest.mark.parametrize("token_count", [0, 1])
def test_calculate_perplexity_short_or_empty_returns_nan_zero(
    monkeypatch: pytest.MonkeyPatch,
    token_count: int,
) -> None:
    _install_fake_torch(monkeypatch)
    model = _FakeModel()
    tokenizer = _FakeTokenizer(token_count=token_count)

    ppl, num_tokens = calculate_perplexity(model, tokenizer, {"text": [""]})

    assert math.isnan(ppl)
    assert num_tokens == 0
    assert model.calls == []


def test_calculate_perplexity_validates_stride_and_window_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch)
    model = _FakeModel()
    tokenizer = _FakeTokenizer(token_count=8)

    with pytest.raises(ValueError, match="stride must be > 0"):
        calculate_perplexity(model, tokenizer, {"text": ["abc"]}, stride=0)

    with pytest.raises(ValueError, match="window_size must be > 0"):
        calculate_perplexity(model, tokenizer, {"text": ["abc"]}, window_size=0)


def test_calculate_perplexity_clamps_stride_to_model_max_len(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch)
    model = _FakeModel(max_position_embeddings=4, device=None, loss_value=1.5)
    tokenizer = _FakeTokenizer(token_count=10)

    ppl, num_tokens = calculate_perplexity(
        model,
        tokenizer,
        {"text": ["long text"]},
        stride=6,
        window_size=None,
    )

    assert num_tokens == 10
    assert ppl == pytest.approx(math.exp(1.5))
    assert all(len(inp) <= 4 for inp, _, _ in model.calls)
    assert model.calls == [
        ([0, 1, 2, 3], [0, 1, 2, 3], "cpu"),
        ([4, 5, 6, 7], [4, 5, 6, 7], "cpu"),
        ([8, 9], [8, 9], "cpu"),
    ]
