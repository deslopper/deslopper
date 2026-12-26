import csv
import hashlib
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReleaseContentsTests(unittest.TestCase):
    def test_seven_models_and_no_sloptotal_weight(self):
        if not (ROOT / "release-assets").exists():
            self.skipTest("Hugging Face assets are distributed separately")
        from ih_editor.detectors import MODELS
        self.assertEqual(len(MODELS), 7)
        self.assertNotIn("sloptotal", MODELS)
        rows = json.loads((ROOT / "release-assets/models/manifest.json").read_text(encoding="utf-8"))
        self.assertFalse(any(row["file"].startswith("sloptotal/") for row in rows))
        self.assertFalse((ROOT / "ih_editor/sloptotal.py").exists())

    def test_archiewood_is_linked_not_redistributed(self):
        if not (ROOT / "release-assets").exists():
            self.skipTest("Hugging Face assets are distributed separately")
        data = json.loads((ROOT / "release-assets/evidence/github_slop_lists.json").read_text(encoding="utf-8"))
        self.assertFalse(any(source["repository"] == "claudeisms" for source in data["sources"]))
        self.assertFalse(any(p["repository"] == "claudeisms" for row in data["terms"] for p in row["provenance"]))
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("https://github.com/archiewood/claudeisms", readme)

    def test_public_corpus_has_268_permissively_licensed_papers(self):
        if not (ROOT / "release-assets").exists():
            self.skipTest("Hugging Face assets are distributed separately")
        with (ROOT / "release-assets/corpus/attribution.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 268)
        self.assertEqual(len({row["arxiv_id"] for row in rows}), 268)
        allowed = ("creativecommons.org/licenses/by/4.0", "creativecommons.org/publicdomain/zero/1.0")
        self.assertTrue(all(any(token in row["paper_license_url"] for token in allowed) for row in rows))

    def test_manifest_digests(self):
        if not (ROOT / "release-assets").exists():
            self.skipTest("Hugging Face assets are distributed separately")
        for group in ("evidence", "corpus"):
            folder = ROOT / "release-assets" / group
            rows = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            for row in rows:
                path = folder / row["file"]
                self.assertEqual(path.stat().st_size, row["bytes"])
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["sha256"])

    def test_metadata_consistent_across_native_clients(self):
        manifests = [ROOT / "plugins/native/.claude-plugin/plugin.json",
                     ROOT / "plugins/native/.codex-plugin/plugin.json",
                     ROOT / "plugins/native/.antigravity-plugin/plugin.json"]
        for path in manifests:
            row = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(row["version"], "0.4.0-rc.2")
            self.assertEqual(row["license"], "LicenseRef-Deslopper-Noncommercial-1.0")
            self.assertEqual(row["author"]["name"], "Siva Rajesh Kasa, Santhosh Kasa, and Owais Makroo")
            self.assertEqual(row["repository"], "https://github.com/deslopper/deslopper")
        skill = (ROOT / "skills/deslopper/SKILL.md").read_bytes()
        self.assertEqual(skill, (ROOT / "plugins/native/skills/deslopper/SKILL.md").read_bytes())
        self.assertEqual(skill, (ROOT / "ih_editor/skill/SKILL.md").read_bytes())

    def test_public_metadata_has_no_raw_email_or_private_host(self):
        targets = [ROOT / "README.md", ROOT / "NOTICE", ROOT / "CITATION.cff",
                   ROOT / "RUNBOOK.md", ROOT / "release/huggingface-models/README.md",
                   ROOT / "release/huggingface-corpus/README.md"]
        bad = re.compile(r"@gmail\.com|/home/|dev-dsk|\.amazon\.com|#KiRoom", re.I)
        for path in targets:
            self.assertIsNone(bad.search(path.read_text(encoding="utf-8")), str(path))

    def test_release_assets_are_regular_files(self):
        if not (ROOT / "release-assets").exists():
            self.skipTest("Hugging Face assets are distributed separately")
        for path in (ROOT / "release-assets").rglob("*"):
            self.assertFalse(path.is_symlink(), str(path))

    def test_shared_skill_has_no_posix_only_shell_constructs(self):
        text = (ROOT / "skills/deslopper/SKILL.md").read_text(encoding="utf-8")
        for token in ("python -c", "python3", "export ", "&&", " | "):
            self.assertNotIn(token, text)


if __name__ == "__main__":
    unittest.main()
