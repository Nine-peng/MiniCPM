"""CPU-only checks against accidentally comparing incompatible E01 runs."""
import copy
import json
from pathlib import Path
import unittest

from course.src.quantization.reference import compare_reference


class ReferenceTests(unittest.TestCase):
    def fixture(self, purpose="performance"):
        path = Path(__file__).resolve().parents[1] / "configs" / f"m2-e01-int8.{purpose}.json"
        cfg = json.loads(path.read_bytes())
        baseline = copy.deepcopy(cfg)
        baseline.update(phase="M1", experiment_id="E00", precision="fp16",
                        code_commit=cfg["baseline_code_commit"])
        return cfg, dict(config=baseline, synthetic=False, run_id=cfg["baseline_run_id"])

    def test_matching_draft_is_not_changed(self):
        cfg, header = self.fixture()
        before = copy.deepcopy(cfg)
        self.assertEqual(compare_reference(cfg, header, cfg["baseline_records_sha256"]), [])
        self.assertEqual(cfg, before)
        self.assertEqual(cfg["status"], "draft_not_runnable")

    def test_reject_workload_machine_and_observation_changes(self):
        for field, value in (("machine_id", "other"), ("max_new_tokens", 128),
                              ("prompts_sha256", "changed"), ("capture_events", False),
                              ("timing_boundary", "different"), ("use_cache", False)):
            with self.subTest(field=field):
                cfg, header = self.fixture()
                cfg[field] = value
                self.assertIn(field + " mismatch or missing",
                              compare_reference(cfg, header, cfg["baseline_records_sha256"]))

    def test_reject_wrong_hash_run_or_synthetic_reference(self):
        for field, value in (("run_id", "other"), ("synthetic", True)):
            cfg, header = self.fixture()
            header[field] = value
            self.assertTrue(compare_reference(cfg, header, cfg["baseline_records_sha256"]))
        cfg, header = self.fixture()
        self.assertIn("baseline_records_sha256 mismatch", compare_reference(cfg, header, "wrong"))

    def test_reject_old_quality_protocol(self):
        cfg, header = self.fixture("quality")
        header["config"]["quality_protocol"] = "ceval_final_line_v2"
        self.assertIn("quality_protocol mismatch",
                      compare_reference(cfg, header, cfg["baseline_records_sha256"]))


if __name__ == "__main__":
    unittest.main()
