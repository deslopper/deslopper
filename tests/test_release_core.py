import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ih_editor import config, slop_index
from deslop_fullmode import coarse_to_fine
from deslop_fullmode.providers import FakeProvider


class HubDownloadTests(unittest.TestCase):
    def test_fetch_uses_the_requested_source_and_respects_offline_settings(self):
        from ih_editor.cli import main

        cases = [
            (["--repo", "Deslopper/deslopper-corpus"], None, None),
            (["--repo", "Deslopper/deslopper-corpus"], "1", "1"),
            (["--snapshot", "."], None, "1"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for source, initial, expected in cases:
                with self.subTest(source=source, initial=initial), patch.dict(os.environ):
                    os.environ.pop("TRANSFORMERS_OFFLINE", None)
                    os.environ.pop("HF_HUB_OFFLINE", None)
                    if initial is not None:
                        os.environ["HF_HUB_OFFLINE"] = initial
                    with patch("ih_editor.assets.restore") as restore:
                        main(["--config", str(Path(directory) / "settings.json"),
                              "--assets", directory, "fetch", "corpus", *source])
                        restore.assert_called_once()
                    self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), expected)
                    self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"),
                                     "1" if source[0] == "--snapshot" else None)


class SlopIndexTests(unittest.TestCase):
    def test_frozen_score_has_six_categories_and_162_used_features(self):
        co = slop_index.load_coefficients()
        self.assertEqual(len(co["columns"]), 177)
        self.assertEqual(len(co["clusters"]), 6)
        used = {j for groups in co["clusters"].values() for group in groups for j in group}
        self.assertEqual(len(used), 162)

    def test_score_formula_and_combined_mode(self):
        co = {"columns": [["a", "A"], ["b", "B"]], "signs": [1, -1],
              "clusters": {"A": [[0]], "B": [[1]]},
              "by_arxiv_field": {"x": [[0, 0, 0, 1], [0, 0, 0, 2]]}, "sha256": "x"}
        custom = {"columns": co["columns"],
                  "reference_params": [[1, 0, 0, 1], [0, 0, 0, 1]]}
        academic = slop_index.score_features([2, 2], 100, co, mode="academic_ml")
        self.assertAlmostEqual(academic["categories"]["A"], 2)
        self.assertAlmostEqual(academic["categories"]["B"], -1)
        self.assertAlmostEqual(academic["slop_index"], 0.5)
        combined = slop_index.score_features([2, 2], 100, co, custom, "combined")
        self.assertAlmostEqual(combined["references"]["user"]["slop_index"], -0.5)
        self.assertAlmostEqual(combined["slop_index"], 0.0)

    def test_custom_calibration_keeps_frozen_definitions(self):
        co = {"columns": [["a", "A"], ["b", "B"]], "signs": [1, -1],
              "clusters": {"A": [[0]], "B": [[1]]}, "sha256": "frozen"}
        words = np.arange(50, 75)
        vectors = [[3 + 0.2 * np.log(n) + (i % 3) * .1,
                    4 - 0.1 * np.log(n) + (i % 4) * .1]
                   for i, n in enumerate(words)]
        out = slop_index.fit_reference(vectors, words, co, "fixture")
        self.assertEqual(out["columns"], co["columns"])
        self.assertEqual(out["signs"], co["signs"])
        self.assertEqual(out["clusters"], co["clusters"])
        self.assertEqual(out["paragraphs"], 25)
        self.assertTrue(all(row is not None for row in out["reference_params"]))


class ConfigurationTests(unittest.TestCase):
    def test_config_round_trip_and_no_plain_email(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "config.json"
            config.save({"reference_mode": "academic_ml", "detectors": False}, target)
            got = config.load(target)
            self.assertEqual(got["reference_mode"], "academic_ml")
            self.assertNotIn("@gmail.com", target.read_text(encoding="utf-8"))


class WholeDocumentTests(unittest.TestCase):
    def _corpus(self, path):
        rows = []
        base = ("Human academic writing connects each claim to evidence and retains qualifications. "
                "The paragraph introduces a technical object before discussing its consequences. "
                "Its grammatical subjects carry information from one sentence to the next, which helps a reader follow the argument. "
                "The wording remains precise because each qualification stays attached to the claim it limits.")
        for i in range(3):
            rows.append({"doc_id": "paper%d" % i, "text": base, "side": "human",
                         "era": "2022", "field": "results"})
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    def test_five_passes_per_section_and_resume(self):
        document = ("# Results\n\nIt is worth noting that accuracy increased by 4.2 points on 3 tests.\n\n"
                    "# Limitations\n\nThe increase did not hold below 1B parameters.")
        analysis = {"findings": [{"id": "f1", "paragraph": 1, "source": "quick_scan"}],
                    "execution_failures": []}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); corpus = root / "reference.jsonl"; self._corpus(corpus)
            provider = FakeProvider()
            final, report = coarse_to_fine.rewrite_document(document, analysis, provider,
                                                             root / "run", corpus, max_words=80,
                                                             score_function=lambda text: {"slop_index": 0.0})
            self.assertNotEqual(final, document)
            self.assertEqual(len(provider.calls), 5 * report["summary"]["sections"])
            self.assertTrue(report["summary"]["complete"])
            for section in report["sections"]:
                self.assertEqual(len(section["passes"]), 5)
            provider2 = FakeProvider()
            final2, report2 = coarse_to_fine.rewrite_document(document, analysis, provider2,
                                                               root / "run", corpus, max_words=80,
                                                               score_function=lambda text: {"slop_index": 0.0})
            self.assertEqual(final2, final)
            self.assertEqual(provider2.calls, [])


if __name__ == "__main__":
    unittest.main()
