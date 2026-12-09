import json
import tempfile
import unittest
from pathlib import Path

from course.src.measurement.records import validate, summarize


class QualityContractTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "quality.jsonl"

    def make_rows(self):
        cfg = dict(
            purpose="quality",
            scoring="ceval_option_accuracy",
            warmup_runs=0,
            repeat_runs=1,
            machine_id="test",
            code_commit="a" * 40,
            model_revision="b" * 40,
            tokenizer_revision="b" * 40,
            prompts_sha256="c" * 64,
        )

        header = dict(
            kind="load",
            status="ok",
            config=cfg,
            phase="M1",
            experiment_id="E00",
            synthetic=True,
            run_id="quality-test",
            config_sha256="a" * 64,
            evidence_path="quality.jsonl",
            started_utc="2026-12-09T00:00:00Z",
            machine_id="test",
            code_commit="a" * 40,
            model_revision="b" * 40,
            tokenizer_revision="b" * 40,
            prompts_sha256="c" * 64,
        )

        rows = [header]

        for i in range(520):
            rows.append(header | dict(
                kind="request",
                purpose="quality",
                repeat=1,
                request_id=f"q{i:03}",
                status="ok",
                error=None,
                text="A",
                reference_answer="A",
                prediction_option="A",
                prediction_valid=True,
                score=1,
                prompt_tokens=20,
                generated_tokens=1,
                finish_reason="eos",
                ttft_ms=None,
                decode_tokens_per_s=None,
                request_latency_ms=None,
                token_timing_reason="Diagnostic only",
                call_wall_ms=10.0,
                batch_tokens_per_s=100.0,
                peak_rss_mib=100.0,
                peak_cuda_allocated_mib=100.0,
                peak_cuda_reserved_mib=100.0,
            ))

        rows.append(header | dict(
            kind="complete",
            status="ok",
            failures=0,
            request_ids=[f"q{i:03}" for i in range(520)],
        ))

        return rows

    def write_rows(self, rows):
        self.path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )

    def test_full_520_denominator(self):
        rows = self.make_rows()
        self.write_rows(rows)

        report = summarize(self.path)

        self.assertEqual(report["quality"]["denominator"], 520)
        self.assertEqual(report["quality"]["correct"], 520)
        self.assertEqual(report["quality"]["accuracy"], 1.0)

    def test_invalid_answer_remains_in_denominator(self):
        rows = self.make_rows()
        rows[1]["text"] = "A，因为正确"
        rows[1]["prediction_option"] = None
        rows[1]["prediction_valid"] = False
        rows[1]["score"] = 0

        self.write_rows(rows)
        report = summarize(self.path)

        self.assertEqual(report["quality"]["denominator"], 520)
        self.assertEqual(report["quality"]["correct"], 519)
        self.assertEqual(report["quality"]["invalid_outputs"], 1)
        self.assertAlmostEqual(report["quality"]["accuracy"], 519 / 520)

    def test_failed_question_remains_in_denominator(self):
        rows = self.make_rows()
        rows[1].update(
            status="error",
            error="CUDA out of memory",
            text=None,
            score=0,
            prediction_option=None,
            prediction_valid=False,
            batch_tokens_per_s=None,
            call_wall_ms=10.0,
            peak_rss_mib=100.0,
            peak_cuda_allocated_mib=100.0,
            peak_cuda_reserved_mib=100.0,
        )
        rows[-1]["status"] = "error"
        rows[-1]["failures"] = 1

        self.write_rows(rows)
        report = summarize(self.path)

        self.assertEqual(report["quality"]["denominator"], 520)
        self.assertEqual(report["quality"]["correct"], 519)
        self.assertEqual(report["quality"]["failures"], 1)
        self.assertAlmostEqual(report["quality"]["accuracy"], 519 / 520)

    def test_missing_question_rejected(self):
        rows = self.make_rows()
        rows.pop(1)

        self.write_rows(rows)

        with self.assertRaisesRegex(ValueError, "Missing request samples"):
            validate(self.path)


if __name__ == "__main__":
    unittest.main()
