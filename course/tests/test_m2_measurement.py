import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

from course.src.measurement.m2 import analyze, check_variant, execute, prepare
from course.src.measurement.scoring import OPTION_PROTOCOL


class BatchTests(unittest.TestCase):
    def config(self, exp):
        name = "m2-e01-int8.quality.json" if exp == "E01" else f"m2-{exp.lower()}.performance.draft.json"
        path = Path(__file__).resolve().parents[1] / "configs" / name
        return json.loads(path.read_bytes()) | dict(
            status="frozen", pending_agreement=[], code_commit="a"*40, baseline_run_id="base",
            baseline_code_commit="b"*40, baseline_records_sha256="c"*64)

    def test_matrix(self):
        for exp in ("E01", "E02", "E04", "E05"):
            cfg = self.config(exp)
            check_variant(cfg)
            with self.assertRaises(ValueError):
                check_variant(cfg | {"use_cache": not cfg["use_cache"]})
            with self.assertRaises(ValueError):
                check_variant(cfg | {"status": "draft_not_runnable"})

    @staticmethod
    def request(rid, prompt):
        return SimpleNamespace(request_id=rid, prompt=prompt)

    @staticmethod
    def tokenize(text, **kwargs):
        return {"input_ids": list(range(len(text)))}

    def make(self, exp="E04", fail=False):
        cfg = self.config(exp)
        rows = []
        prompts = [dict(request_id=str(i), prompt="x"*(1+i%3), reference_answer="B")
                   for i in range(cfg["expected_samples"])]
        if exp == "E01":
            for p in prompts:
                p["prompt"] = "instruction\n\nquestion"
        common = dict(config=cfg, phase="M2", experiment_id=exp, run_id="test",
                      config_sha256="d"*64, synthetic=True)

        def write(**row):
            rows.append(common | row)

        def infer(model, tokenizer, group, config, **kwargs):
            ids = [r.request_id for r in group]
            if exp in ("E04", "E05"):
                self.assertEqual(kwargs["batch_plan"], [ids])
            if fail and "0" in ids:
                raise RuntimeError("synthetic OOM")
            lengths = [len(r.prompt) for r in group]
            results = [SimpleNamespace(request_id=r.request_id, status="ok", text="A",
                        batch_id=0, prompt_tokens=len(r.prompt), generated_tokens=1,
                        finish_reason="eos") for r in reversed(group)]
            batch = dict(batch_id=0, request_ids=ids, size=len(ids), padded_length=max(lengths),
                         padding_tokens=max(lengths)*len(ids)-sum(lengths), generated_tokens=len(ids),
                         batch_elapsed_ms=8000)
            return dict(cache_enabled=kwargs["cache_enabled"], results=results, batches=[batch])

        def timed(call):
            return call(), None, dict(call_wall_ms=10, peak_rss_mib=100,
                                      peak_cuda_allocated_mib=2, peak_cuda_reserved_mib=3)

        metadata = dict(precision=cfg["precision"], actual_parameter_devices=[cfg["device"]])
        if exp == "E01":
            metadata.update({k: cfg[k] for k in ("model_id", "model_revision", "tokenizer_revision")})
            metadata.update(quantization_config=cfg["expected_quantization"],
                quantized_module_count=1, actual_floating_parameter_dtypes=["torch.float16"],
                cache_probe=dict(devices=[cfg["device"]], dtypes=["torch.float16"]),
                quantized_modules=[dict(name="synthetic_linear", type="Linear8bitLt",
                                        device=cfg["device"], weight_dtype="torch.int8")])
        write(kind="load", status="ok", metadata=metadata)
        execute(cfg, prompts, None, self.tokenize, infer, self.request, timed, write, lambda r: None)
        return rows

    def test_batch_denominator(self):
        rows = self.make()
        report = analyze(rows)[1]
        self.assertEqual(report["rounds"][0]["call_wall_ms"], 480)
        self.assertEqual(report["statistics"]["batch_tokens_per_s"]["mean"], 200)
        self.assertEqual(report["statistics"]["batch_tokens_per_s"]["n"], 5)
        self.assertEqual(analyze(self.make("E02"))[1]["rounds"][0]["call_wall_ms"], 960)

    def test_preparation_and_inverse_order(self):
        rows = self.make("E05")
        for row in rows:
            if row["kind"] == "plan":
                row["prepare_ms"] = 120
        samples, report = analyze(rows)
        self.assertEqual(samples[0]["request_id"], "0")
        self.assertEqual(report["rounds"][0]["including_preparation_tokens_per_s"], 160)
        self.assertEqual(report["rounds"][0]["padding_tokens"], 0)

    def test_duplicate_missing_and_copied_wall_rejected(self):
        rows = self.make()
        for change in ("duplicate", "missing", "wall"):
            modified = deepcopy(rows)
            if change == "duplicate":
                modified[4]["request_id"] = modified[3]["request_id"]
            elif change == "missing":
                modified.pop(3)
            else:
                modified[3]["call_wall_ms"] = 10
            with self.assertRaises(ValueError):
                analyze(modified)

    def test_failed_batch(self):
        _, report = analyze(self.make(fail=True))
        self.assertEqual(report["failures"], 14)
        self.assertEqual(report["rounds"][0]["failures"], 2)
        self.assertIsNone(report["rounds"][0]["batch_tokens_per_s"])

    def test_tail(self):
        prompts = [dict(request_id=str(i), prompt="abc") for i in range(3)]
        groups, _ = prepare(self.config("E04"), prompts, self.tokenize, self.request)
        self.assertEqual([members for _, members in groups], [["0", "1"], ["2"]])

    def test_quality(self):
        rows = self.make("E01")
        self.assertEqual(rows[0]["config"]["quality_protocol"], OPTION_PROTOCOL)
        report = analyze(rows)[1]["quality"]
        self.assertEqual(report["denominator"], 520)
        self.assertEqual(report["valid_wrong"], 520)
        self.assertEqual(report["option_distribution"]["A"], 520)


class IntegratedQualityTests(unittest.TestCase):
    config = BatchTests.config
    request = staticmethod(BatchTests.request)
    tokenize = staticmethod(BatchTests.tokenize)
    make = BatchTests.make
    def test_v3_quality_and_actual_module_evidence(self):
        rows = self.make("E01")
        report = analyze(rows)[1]
        self.assertEqual(report["quality"]["denominator"], 520)
        self.assertEqual(report["quality"]["option_distribution"]["A"], 520)
        rows[0]["metadata"]["quantized_modules"][0]["device"] = "cpu"
        with self.assertRaisesRegex(ValueError, "wrong device"):
            analyze(rows)
