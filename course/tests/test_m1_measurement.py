import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from course.src.measurement.contract import digest, read_config
from course.src.measurement.records import summarize, validate
from course.src.measurement.runner import token_diagnostics


class MeasurementTests(unittest.TestCase):
    def test_raw_token_events_survive_json_without_becoming_benchmark_metrics(self):
        @dataclass
        class Event:
            index: int
            time_ms: float

        result = SimpleNamespace(
            token_events=[Event(0, 4.0), Event(1, 6.0)], event_source="logits_processor",
            ttft_ms=4.0, request_latency_ms=6.0, decode_tokens_per_s=500.0,
            tokenize_ms=1.0, stop_reason="eos",
        )
        raw = token_diagnostics(result)
        rows = self.fixture()
        rows[1]["b_token_diagnostics"] = raw
        self.write_rows(rows)
        _, samples = validate(self.path)
        self.assertEqual(samples[0]["b_token_diagnostics"]["token_events"],
                         [{"index": 0, "time_ms": 4.0}, {"index": 1, "time_ms": 6.0}])
        self.assertIsNone(samples[0]["ttft_ms"])
        self.assertEqual(raw["measurement_status"], "diagnostic_only")
        self.assertFalse(raw["per_event_cuda_synchronized"])
        self.assertIsNone(token_diagnostics(None))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "fixture.jsonl"
        prompts = b'{"id":"a","prompt":"hello"}\n'
        (self.root / "prompts.jsonl").write_bytes(prompts)
        self.cfg = dict(
            phase="M1", experiment_id="E00", purpose="validation", status="ready",
            precision="fp16", use_cache=True, batch_size=1, do_sample=False,
            enable_thinking=False, truncation="none", repeat_unit="full_dataset",
            timing_boundary="synchronized_b_call", machine_id="test", model_id="test",
            device="cuda:0", prompts_path="prompts.jsonl", source_id="test",
            source_version="1", license="test", preprocessing="none", environment_notes="test",
            code_commit="a" * 40, model_revision="b" * 40, tokenizer_revision="b" * 40,
            warmup_runs=0, repeat_runs=2, seed=42, max_new_tokens=32, torch_threads=1,
            rss_sampling_interval_ms=10, prompts_sha256=digest(prompts),
        )

    def write_config(self):
        path = self.root / "config.json"
        path.write_text(json.dumps(self.cfg), encoding="utf-8")
        return path

    def test_config_accepts_smoke_ids(self):
        self.assertEqual(read_config(self.write_config())[2][0]["request_id"], "a")

    def test_draft_rejected_before_reading_input(self):
        self.cfg.update(status="draft_not_runnable", prompts_path="missing.jsonl")
        with self.assertRaisesRegex(ValueError, "Draft"):
            read_config(self.write_config())

    def test_config_rejects_changed_input(self):
        self.cfg["prompts_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            read_config(self.write_config())

    def fixture(self):
        header = dict(config=self.cfg, phase="M1", experiment_id="E00", synthetic=True,
                      run_id="synthetic-test", config_sha256="a" * 64, evidence_path="fixture.jsonl",
                      started_utc="2026-01-01T00:00:00Z")
        sample = dict(kind="request", purpose="validation", repeat=1, request_id="a",
                      status="ok", error=None, text="x", prompt_tokens=3, generated_tokens=1,
                      finish_reason="eos", ttft_ms=None, decode_tokens_per_s=None,
                      request_latency_ms=None, token_timing_reason="No events", call_wall_ms=10,
                      batch_tokens_per_s=100, peak_rss_mib=2, peak_cuda_allocated_mib=1,
                      peak_cuda_reserved_mib=1, score=None)
        return [header | row for row in [
            dict(kind="load", status="ok"), sample,
            sample | dict(repeat=2, status="error", error="OOM", batch_tokens_per_s=None),
            dict(kind="complete", status="error", failures=1, request_ids=["a"]),
        ]]

    def write_rows(self, rows):
        self.path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def test_single_token_and_failed_repeat(self):
        self.write_rows(self.fixture())
        report = summarize(self.path)
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["requests"]["a"]["failures"], 1)
        self.assertEqual(report["requests"]["a"]["metrics"]["call_wall_ms"]["n"], 1)
        self.assertIsNone(report["rounds"][1]["batch_tokens_per_s"])

    def test_rejects_missing_metric_or_duplicate(self):
        rows = self.fixture()
        del rows[1]["call_wall_ms"]
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "call_wall_ms"):
            validate(self.path)
        rows = self.fixture()
        rows.insert(2, rows[1])
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(self.path)
