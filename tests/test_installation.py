import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from deslop_fullmode import cli
from ih_editor.unified_cli import main


class InstallationTests(unittest.TestCase):
    def test_preflight_lists_missing_data_without_loading_models(self):
        original_find = importlib.util.find_spec
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"DESLOPPER_CONFIG": str(Path(directory) / "config.json")}
        ), patch.object(cli.importlib.util, "find_spec") as find_spec:
            find_spec.side_effect = lambda name, *args, **kwargs: (
                None if name == "en_core_web_trf" else original_find(name, *args, **kwargs)
            )
            output = io.StringIO()
            with patch.object(cli, "make_analyzer") as init, contextlib.redirect_stdout(output):
                self.assertEqual(main(["doctor", "--deep"]), 1)
            report = json.loads(output.getvalue())
            self.assertEqual(report["deep_validation"]["status"], "blocked")
            self.assertIn("en_core_web_trf (python -m spacy download en_core_web_trf)", report["blockers"])
            init.assert_not_called()

    def test_deep_validation_reports_the_parser_initialization_error(self):
        error = "AttributeError: module 'torch.jit' has no attribute 'script'"
        analyzer = SimpleNamespace(engine=SimpleNamespace(nlp=None, errors={"spacy": error}))
        log = io.StringIO()
        with patch.object(cli, "make_analyzer", return_value=(analyzer, None)), \
                patch.object(cli, "analyze_document") as analyze, contextlib.redirect_stderr(log):
            result, errors = cli._deep_validation({})
        self.assertEqual(result["status"], "error")
        self.assertIn(error, result["error"])
        self.assertEqual(errors["spacy"], error)
        self.assertIn("Loading language parsers", log.getvalue())
        analyze.assert_not_called()

    @unittest.skipUnless(platform.system() == "Darwin" and platform.machine() == "arm64",
                         "Apple Silicon dependency check")
    def test_apple_silicon_analysis_dependencies(self):
        import torch
        from isanlp_rst.parser import Parser
        from isanlp import annotation
        from sentencepiece import sentencepiece_model_pb2

        self.assertEqual(torch.__version__.split("+")[0], "2.10.0")
        self.assertTrue(callable(torch.jit.script))
        self.assertTrue(callable(Parser))
        self.assertIsNotNone(sentencepiece_model_pb2.ModelProto())
        self.assertTrue(hasattr(annotation, "Token"))

    @unittest.skipIf(sys.platform == "win32", "macOS shell script")
    def test_installer_help_does_not_install(self):
        script = Path(__file__).resolve().parents[1] / "scripts/install-macos.sh"
        output = subprocess.check_output(["bash", str(script), "--help"], text=True)
        self.assertIn("6.6 GB", output)
        self.assertIn("CODEX_BIN", output)
