import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from course.scripts.prepare_m1_run import code_revision, prepare
from course.src.measurement.contract import read_config


class PrepareRunTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        original = Path(__file__).resolve().parents[1] / "configs/m1-e00.validation.json"
        self.cfg = json.loads(original.read_text(encoding="utf-8-sig"))
        inputs = (original.parent / self.cfg["prompts_path"]).read_bytes()
        (self.root / "source.jsonl").write_bytes(inputs)
        self.cfg["prompts_path"] = "source.jsonl"
        self.template = self.root / "template.json"
        self.destination = self.root / "run"

    def write_template(self):
        self.template.write_text(json.dumps(self.cfg), encoding="utf-8")

    def prepare(self):
        self.write_template()
        with patch("course.scripts.prepare_m1_run.code_revision", return_value="a" * 40):
            return prepare(self.template, self.destination, "test-machine", "test-only conditions")

    def test_bundle_is_portable_preserves_input_and_binds_current_code(self):
        self.prepare()
        self.assertEqual((self.destination / "template.source.json").read_bytes(), self.template.read_bytes())
        (self.root / "source.jsonl").unlink()
        self.template.unlink()
        cfg, _, prompts = read_config(self.destination / "config.json")
        self.assertEqual(cfg["code_commit"], "a" * 40)
        self.assertEqual(cfg["machine_id"], "test-machine")
        self.assertEqual(cfg["prompts_sha256"], self.cfg["prompts_sha256"])
        self.assertEqual(len(prompts), 3)
        self.assertFalse(json.loads((self.destination / "preparation.json").read_bytes())["model_executed"])

    def test_existing_bundle_is_not_overwritten(self):
        self.prepare()
        before = (self.destination / "config.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual((self.destination / "config.json").read_bytes(), before)

    def test_draft_and_changed_inputs_leave_no_bundle(self):
        self.cfg["status"] = "draft_not_runnable"
        with self.assertRaisesRegex(ValueError, "Draft"):
            self.prepare()
        self.assertFalse(self.destination.exists())
        self.cfg["status"] = "ready"
        (self.root / "source.jsonl").write_bytes(b'changed input')
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.prepare()
        self.assertFalse(self.destination.exists())

    def test_dirty_runtime_cannot_be_claimed_as_clean_commit(self):
        with patch("course.scripts.prepare_m1_run.subprocess.check_output",
                   return_value=" M course/src/inference.py\n"):
            with self.assertRaisesRegex(ValueError, "Commit runtime"):
                code_revision()


if __name__ == "__main__":
    unittest.main()
