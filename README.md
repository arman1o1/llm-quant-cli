# LLM Quantization Sandbox CLI

A command-line interface that automates the post-training quantization (PTQ) pipeline for Large Language Models using the llmcompressor library. It supports quantizing, evaluating perplexity on calibration datasets, and generating detailed markdown performance reports.

## Overview

The LLM Quantization Sandbox CLI provides a standardized workflow to experiment with, evaluate, and compare different post-training quantization schemes and algorithms (such as GPTQ, AWQ, AutoRound, and RTN). The tool automates model compression, performs evaluation (using Wikitext perplexity), measures size reduction, and outputs reports. It handles complex optimization paths like AWQ multi-step modifier staging and SmoothQuant activation scale smoothing.

## Project Structure

```
llm-quant-cli/
├── configs/
│   └── default.yaml      # Default configuration file (YAML)
├── llm_quant_cli/
│   ├── __init__.py       # Package version definition
│   ├── cli.py            # Command Line Interface (argparse)
│   ├── config.py         # YAML configuration loader and merger
│   ├── evaluate.py       # sliding-window perplexity evaluation engine
│   ├── quantize.py       # Quantization runner and modifier builder
│   ├── report.py         # Markdown report generator
│   └── utils.py          # Sizing, logging, formatting, and timing helpers
├── tests/
│   └── test_cli.py       # Command Line Interface and config unit tests
├── requirements.txt      # Core package dependencies
├── setup.py              # Packaging configuration
└── README.md             # Project documentation
```

## Setup and Installation

Follow these steps to set up a virtual environment and install the package:

1. **Create a Virtual Environment**:
   ```bash
   python -m venv .venv
   ```

2. **Activate the Virtual Environment**:
   * **Windows (PowerShell)**:
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   * **macOS / Linux**:
     ```bash
     source .venv/bin/activate
     ```

3. **Install the Package in Editable Mode**:
   ```bash
   pip install -e .
   ```

   Alternatively, you can install the dependencies directly:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

The CLI provides two main subcommands: `quantize` and `compare`.

### Single Model Quantization (`quantize`)

To run quantization, evaluation, and reporting for a single configuration:

```bash
# Basic run with default settings (W4A16 GPTQ on Qwen3-0.6B)
llm-quant quantize --model Qwen/Qwen3-0.6B

# Run with custom parameters
llm-quant quantize \
  --model Qwen/Qwen3-0.6B \
  --scheme W4A16 \
  --algorithm gptq \
  --calibration-samples 256 \
  --device cpu

# Quantize and skip perplexity evaluation
llm-quant quantize --model Qwen/Qwen3-0.6B --no-eval
```

### Multi-Variant Comparison (`compare`)

To sweep and compare multiple quantization combinations:

```bash
# Compare GPTQ vs RTN across W4A16 and W8A16 schemes
llm-quant compare \
  --model Qwen/Qwen3-0.6B \
  --schemes W4A16 W8A16 \
  --algorithms gptq rtn
```

## Testing

To run the project's unit test suite, use the Python standard library's `unittest` module:

```bash
python -m unittest discover -s tests
```
