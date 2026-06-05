from setuptools import setup, find_packages

setup(
    name="llm-quant-cli",
    version="0.1.0",
    description="Quantization Sandbox CLI - automate quantize, evaluate, report",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "transformers>=5.3.0",
        "torch",
        "datasets",
        "llmcompressor",
        "compressed-tensors",
        "pyyaml",
    ],
    entry_points={
        "console_scripts": [
            "llm-quant=llm_quant_cli.cli:main",
        ],
    },
)
