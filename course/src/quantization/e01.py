"""Check E01 loader evidence before measurement, without importing GPU libraries.

This is an integration helper for C's M2 runner, not a replacement config contract.
The existing loader retains ownership of model construction and runtime checks.
"""


def expected_quantization(precision):
    """Parameters already used by the M0-tested loader; return a fresh mapping."""
    if precision == "int8":
        return dict(load_in_8bit=True, load_in_4bit=False, llm_int8_threshold=6.0,
                    llm_int8_enable_fp32_cpu_offload=False, llm_int8_has_fp16_weight=False)
    if precision == "nf4":
        return dict(load_in_8bit=False, load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype="float16", bnb_4bit_use_double_quant=False,
                    bnb_4bit_quant_storage="uint8")
    raise ValueError(f"E01 expects int8 or nf4, got {precision!r}")


def validate_e01_loading(config, metadata):
    """Raise ValueError on mismatched/missing evidence; return a compact summary.

Call immediately after load_model, outside timed requests. Preserve the original
metadata in the load row. Quantization parameters are serialized loading settings;
module/storage/device checks below refer to the loader's runtime observations.
"""
    def require(condition, message):
        if not condition:
            raise ValueError("E01 loading evidence: " + message)

    require(config.get("phase") == "M2" and config.get("experiment_id") == "E01",
            "expected M2/E01")
    precision = config.get("precision")
    expected = expected_quantization(precision)
    require(config.get("expected_quantization") == expected, "unexpected quantization profile")
    for key in ("model_id", "model_revision", "tokenizer_revision", "precision"):
        require(bool(config.get(key)) and metadata.get(key) == config[key], key + " differs")
    actual = metadata.get("quantization_config")
    require(isinstance(actual, dict), "missing quantization_config")
    for key, value in expected.items():
        observed = actual.get(key)
        require(observed == value and (not isinstance(value, bool) or type(observed) is bool),
                key + " differs")
    device = config.get("device")
    require(isinstance(device, str) and device.startswith("cuda:") and device[5:].isdigit(),
            "explicit CUDA device required")
    require(metadata.get("actual_parameter_devices") == [device], "parameter device differs")
    require(metadata.get("actual_floating_parameter_dtypes") == ["torch.float16"],
            "floating parameter dtype differs")
    modules = metadata.get("quantized_modules")
    require(isinstance(modules, list) and bool(modules), "missing quantized modules")
    require(metadata.get("quantized_module_count") == len(modules), "module count differs")
    names = set()
    for module in modules:
        require(isinstance(module, dict), "invalid module entry")
        name = module.get("name")
        require(isinstance(name, str) and name and name not in names, "invalid/duplicate module name")
        names.add(name)
        require(module.get("device") == device, "module on wrong device")
        if precision == "int8":
            require(module.get("type") == "Linear8bitLt" and module.get("weight_dtype") == "torch.int8",
                    "invalid INT8 module storage")
        else:
            require(module.get("type") == "Linear4bit" and module.get("weight_dtype") == "torch.uint8"
                    and module.get("quant_type") == "nf4" and module.get("compute_dtype") == "torch.float16"
                    and module.get("double_quant") is False, "invalid NF4 module state")
    cache = metadata.get("cache_probe") or {}
    require(cache.get("devices") == [device] and cache.get("dtypes") == ["torch.float16"],
            "cache probe device/dtype differs")
    return dict(precision=precision, device=device, quantized_module_count=len(modules),
                quantization_settings=expected, cache_dtypes=cache["dtypes"],
                evidence_checked=True)
