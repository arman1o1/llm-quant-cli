# LLM Quantization Sandbox CLI

[![CI](https://github.com/arman1o1/llm-quant-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/llm-quant-cli/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A command-line interface that automates the post-training quantization (PTQ) pipeline for Large Language Models using `llmcompressor`. It supports quantizing (GPTQ, AWQ, AutoRound, RTN + SmoothQuant), evaluating true sliding-window Wikitext-2 perplexity, measuring compression size reduction, and generating Markdown performance reports.

## Project Structure

- `configs/default.yaml`: Default YAML configuration.
- `src/llm_quant_cli/`
  - `cli.py`: `llm-quant` CLI (`quantize` and `compare` subcommands).
  - `config.py`: Validated `QuantConfig` dataclass and fail-fast YAML loader.
  - `quantize.py`: Modifier recipe builder (`GPTQModifier`, `AWQModifier`, `AutoRoundModifier`, `QuantizationModifier`, `SmoothQuantModifier`) and `oneshot()` runner.
  - `evaluate.py`: True context-windowed sliding-window perplexity evaluator.
  - `report.py`: Single-run and multi-variant Markdown report generator (NaN-safe when `--no-eval` is set).
  - `utils.py`: Directory sizing, formatting, logging, and timing helpers.
- `tests/`: Fast offline `pytest` suite (no GPU or model downloads required).

## Installation

### With `uv` (recommended)
```bash
git clone https://github.com/arman1o1/llm-quant-cli.git
cd llm-quant-cli
uv venv
uv pip install -e .
```

### With `pip`
```bash
git clone https://github.com/arman1o1/llm-quant-cli.git
cd llm-quant-cli
pip install -e .
```

## Usage

### Single Model Quantization (`quantize`)
```bash
# Default W4A16 GPTQ on Qwen/Qwen3-0.6B
llm-quant quantize --model Qwen/Qwen3-0.6B

# Custom scheme, algorithm, and calibration samples
llm-quant quantize \
  --config configs/default.yaml \
  --model Qwen/Qwen3-0.6B \
  --scheme W4A16 \
  --algorithm gptq \
  --calibration-samples 256 \
  --device cpu

# Quantize without perplexity evaluation
llm-quant quantize --model Qwen/Qwen3-0.6B --no-eval
```

### Multi-Variant Comparison (`compare`)
```bash
llm-quant compare \
  --model Qwen/Qwen3-0.6B \
  --schemes W4A16 W8A16 \
  --algorithms gptq rtn
```

## Development & Offline Testing

Run the full lint, type-check, and offline test suite without installing PyTorch or `llmcompressor`:

```bash
uv pip install --no-deps -e .
uv pip install "pyyaml>=6.0.0" "types-PyYAML>=6.0.12" "pytest>=8.0.0" "pytest-cov>=5.0.0" "ruff>=0.9.0" "mypy>=1.14.0"
ruff check .
ruff format --check .
mypy src tests
pytest --cov=llm_quant_cli --cov-report=term-missing
```

## License

This project is licensed under the MIT License – see [LICENSE](LICENSE) for details.
