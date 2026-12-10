"""CPU-only checks for refusing misleading E01 loading evidence."""
import copy
import hashlib
import json
from pathlib import Path
import unittest

from course.src.quantization.e01 import expected_quantization, validate_e01_loading
from course.src.measurement.contract import read_config


class E01LoadingTests(unittest.TestCase):
    def fixture(self, precision="nf4"):
        cfg = dict(phase="M2", experiment_id="E01", precision=precision, device="cuda:0",
                   model_id="test", model_revision="a" * 40, tokenizer_revision="a" * 40,
                   expected_quantization=expected_quantization(precision))
        module = dict(name="layer", device="cuda:0", type="Linear4bit", weight_dtype="torch.uint8",
                      quant_type="nf4", compute_dtype="torch.float16", double_quant=False)
        if precision == "int8":
            module = dict(name="layer", device="cuda:0", type="Linear8bitLt", weight_dtype="torch.int8")
        meta = {key: cfg[key] for key in ("precision", "model_id", "model_revision", "tokenizer_revision")}
        meta.update(quantization_config=copy.deepcopy(cfg["expected_quantization"]),
                    quantized_modules=[module], quantized_module_count=1,
                    actual_parameter_devices=["cuda:0"], actual_floating_parameter_dtypes=["torch.float16"],
                    cache_probe=dict(devices=["cuda:0"], dtypes=["torch.float16"]))
        return cfg, meta

    def test_accept_supported_profiles(self):
        for precision in ("int8", "nf4"):
            cfg, meta = self.fixture(precision)
            self.assertTrue(validate_e01_loading(cfg, meta)["evidence_checked"])

    def test_reject_changed_settings(self):
        for precision, field, value in (("int8", "llm_int8_threshold", 5.0),
                                        ("int8", "llm_int8_enable_fp32_cpu_offload", True),
                                        ("nf4", "bnb_4bit_compute_dtype", "bfloat16"),
                                        ("nf4", "bnb_4bit_use_double_quant", True)):
            with self.subTest(precision=precision, field=field):
                cfg, meta = self.fixture(precision)
                meta["quantization_config"][field] = value
                with self.assertRaises(ValueError): validate_e01_loading(cfg, meta)

    def test_reject_runtime_mismatch_even_when_settings_match(self):
        for field, value in (("device", "cpu"), ("type", "Linear"),
                              ("weight_dtype", "torch.float16"), ("double_quant", True)):
            with self.subTest(field=field):
                cfg, meta = self.fixture()
                meta["quantized_modules"][0][field] = value
                with self.assertRaises(ValueError): validate_e01_loading(cfg, meta)

    def test_reject_missing_modules_and_revision_mismatch(self):
        for field, value in (("quantized_modules", []), ("model_revision", "b" * 40),
                              ("cache_probe", {}), ("actual_parameter_devices", ["cpu"])):
            with self.subTest(field=field):
                cfg, meta = self.fixture()
                meta[field] = value
                with self.assertRaises(ValueError): validate_e01_loading(cfg, meta)

    def test_drafts_preserve_inputs_and_cannot_run_as_m1(self):
        paths = list((Path(__file__).resolve().parents[1] / "configs").glob("m2-e01-*.json"))
        self.assertEqual(len(paths), 4)
        for path in paths:
            cfg = json.loads(path.read_bytes())
            self.assertEqual(hashlib.sha256((path.parent / cfg["prompts_path"]).read_bytes()).hexdigest(),
                             cfg["prompts_sha256"])
            self.assertEqual(cfg["expected_quantization"], expected_quantization(cfg["precision"]))
            self.assertIsNone(cfg["code_commit"])
            self.assertTrue(cfg["pending_agreement"])
            with self.assertRaisesRegex(ValueError, "Draft or unapproved"):
                read_config(path)


if __name__ == "__main__":
    unittest.main()
