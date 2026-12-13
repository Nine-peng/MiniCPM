import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch

from course.src.measurement.m2 import analyze, check_variant, execute
from course.scripts.compare_e06 import compare
from course.src.measurement.contract import read_config, digest


class E06Tests(unittest.TestCase):
    def test_smoke_passes_full_config_reader_without_relaxing_formal_runs(self):
        for purpose, count in (("performance", 3), ("quality", 4)):
            cfg = self.config(purpose)
            source = Path("course/configs") / cfg["prompts_path"]
            raw = b"\n".join(source.read_bytes().splitlines()[:count]) + b"\n"
            cfg.update(run_scope="smoke", expected_samples=count, warmup_runs=0,
                       repeat_runs=1, prompts_path="inputs.jsonl", prompts_sha256=digest(raw))
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / "inputs.jsonl").write_bytes(raw)
                config = folder / "config.json"
                config.write_text(json.dumps(cfg), encoding="utf-8")
                self.assertEqual(len(read_config(config)[2]), count)
                cfg["run_scope"] = "formal"
                config.write_text(json.dumps(cfg), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_config(config)

    def config(self, purpose):
        path = Path("course/configs") / f"m3-e06-nf4-batch2.{purpose}.json"
        return json.loads(path.read_bytes()) | dict(status="frozen", code_commit="a"*40, pending_agreement=[])

    def test_formal_limits(self):
        for purpose in ("performance", "quality"):
            cfg = self.config(purpose)
            check_variant(cfg)
            for invalid in (dict(batch_size=1), dict(expected_samples=4),
                            dict(capture_events=not cfg["capture_events"]), dict(phase="M2")):
                with self.assertRaises(ValueError):
                    check_variant(cfg | invalid)

    def test_quality_pair_and_failed_pair(self):
        cfg = self.config("quality") | dict(run_scope="smoke", expected_samples=4)
        shared = dict(config=cfg, phase="M3", experiment_id="E06", synthetic=True,
                      config_sha256="b"*64, run_id="test")
        rows = [shared | dict(kind="load", status="ok", metadata={})]

        def infer(model, tokenizer, group, config, **kwargs):
            ids = [r.request_id for r in group]
            self.assertEqual(kwargs["batch_plan"], [ids])
            if ids[0] == "2":
                raise RuntimeError("Failed pair")
            results = [SimpleNamespace(request_id=rid, status="ok", text=option,
                        batch_id=0, prompt_tokens=2, generated_tokens=1, finish_reason="eos")
                       for rid, option in zip(ids, "AB")]
            return dict(cache_enabled=True, results=results,
                        batches=[dict(batch_id=0, request_ids=ids, size=2, padded_length=2,
                                      padding_tokens=0, generated_tokens=2, batch_elapsed_ms=999)])

        def timed(call):
            return call(), None, dict(call_wall_ms=10, peak_rss_mib=1,
                                      peak_cuda_allocated_mib=1, peak_cuda_reserved_mib=1)

        prompts = [dict(request_id=str(i), prompt="instruction\n\nquestion", reference_answer="A")
                   for i in range(4)]
        execute(cfg, prompts, None, lambda *a, **kw: {"input_ids":[0, 1]}, infer,
                lambda rid, prompt: SimpleNamespace(request_id=rid, prompt=prompt),
                timed, lambda **row: rows.append(shared | row), lambda r: None)
        with patch("course.src.measurement.m2.check_loader"):
            samples, report = analyze(rows)
        self.assertEqual([r["score"] for r in samples], [1, 0, 0, 0])
        self.assertEqual(report["quality"]["denominator"], 4)
        self.assertEqual(report["quality"]["failures"], 2)
        self.assertIsNone(report["rounds"][0]["batch_tokens_per_s"])
        self.assertEqual([r["batch_tokens_per_s"] for r in rows if r["kind"] == "batch"], [200, None])

    def test_smoke_cannot_enter_formal_comparisons(self):
        cfg = self.config("quality") | dict(run_scope="smoke")
        with patch("course.scripts.compare_e06.validate", return_value=({"config": cfg}, [])):
            with self.assertRaisesRegex(ValueError, "Expected formal E06"):
                compare(None, None, None)
