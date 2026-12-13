"""Targeted CPU tests for the new E06 gate, without replaying M2 tests."""
import copy
import unittest

from course.src.quantization.e06 import validate_e06_loading
from course.tests import test_e01_loading as fixtures


class E06LoadingTests(unittest.TestCase):
    def fixture(self):
        cfg, meta = fixtures.E01LoadingTests().fixture()
        cfg.update(phase="M3", experiment_id="E06", use_cache=True,
                   batch_size=2, order="original")
        return cfg, meta

    def test_valid_evidence_does_not_relabel_original_config(self):
        cfg, meta = self.fixture()
        before = copy.deepcopy((cfg, meta))
        result = validate_e06_loading(cfg, meta)
        self.assertTrue(result["evidence_checked"])
        self.assertEqual(result["phase"], "M3")
        self.assertEqual((cfg, meta), before)

    def test_reject_out_of_scope_combination(self):
        for key, value in (("phase", "M2"), ("experiment_id", "E01"),
                           ("precision", "fp16"), ("use_cache", False),
                           ("use_cache", 1), ("batch_size", 1),
                           ("batch_size", 2.0), ("order", "length")):
            with self.subTest(key=key, value=value):
                cfg, meta = self.fixture()
                cfg[key] = value
                with self.assertRaises(ValueError):
                    validate_e06_loading(cfg, meta)

    def test_reject_fallback_despite_nf4_label(self):
        for key, value in (("quantized_modules", []),
                           ("actual_parameter_devices", ["cpu"]),
                           ("actual_floating_parameter_dtypes", ["torch.bfloat16"]),
                           ("cache_probe", {})):
            with self.subTest(key=key):
                cfg, meta = self.fixture()
                meta[key] = value
                with self.assertRaises(ValueError):
                    validate_e06_loading(cfg, meta)

    def test_reject_changed_quantization_profile(self):
        cfg, meta = self.fixture()
        meta["quantized_modules"][0]["quant_type"] = "fp4"
        with self.assertRaises(ValueError):
            validate_e06_loading(cfg, meta)


if __name__ == "__main__":
    unittest.main()
