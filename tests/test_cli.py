import unittest
from unittest.mock import patch
import sys
from llm_quant_cli.config import QuantConfig, load_config
from llm_quant_cli.cli import build_parser

class TestQuantCli(unittest.TestCase):
    def test_config_defaults(self):
        config = load_config()
        self.assertEqual(config.model, "Qwen/Qwen3-0.6B")
        self.assertEqual(config.scheme, "W4A16")
        self.assertEqual(config.algorithm, "gptq")
        self.assertFalse(config.skip_eval)

    def test_config_overrides(self):
        config = load_config(scheme="W8A8", algorithm="rtn", skip_eval=True)
        self.assertEqual(config.scheme, "W8A8")
        self.assertEqual(config.algorithm, "rtn")
        self.assertTrue(config.skip_eval)

    def test_cli_parser(self):
        parser = build_parser()
        args = parser.parse_args(["quantize", "--model", "test-model", "--no-eval"])
        self.assertEqual(args.command, "quantize")
        self.assertEqual(args.model, "test-model")
        self.assertTrue(args.skip_eval)

if __name__ == "__main__":
    unittest.main()
