"""M0 shared CUDA loader: FP16, LLM.int8(), and NF4."""

import importlib.metadata

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_model(config):
    """Return model, tokenizer, and actual loading metadata."""

    precision = config["precision"]
    if precision not in {"fp16", "int8", "nf4"}:
        raise ValueError(f"Unsupported precision: {precision}")
    quantization = None
    if precision == "int8":
        quantization = BitsAndBytesConfig(
            load_in_8bit=True, llm_int8_threshold=6.0,
            llm_int8_enable_fp32_cpu_offload=False,
            llm_int8_has_fp16_weight=False,
        )
    elif precision == "nf4":
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False,
            bnb_4bit_quant_storage=torch.uint8,
        )

    device = torch.device(config["device"])

    if device.type != "cuda":
        raise ValueError("This smoke check requires an explicit CUDA device.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU fallback is not allowed.")

    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()

    if not 0 <= device_index < torch.cuda.device_count():
        raise RuntimeError(f"CUDA device does not exist: {device}")

    expected_device = torch.device("cuda", device_index)

    # 模型与分词器都固定到指定 revision。
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_id"],
        revision=config["tokenizer_revision"],
        trust_remote_code=False,
    )

    # 原模型配置声明 BF16，此处显式转换为 FP16。
    # 整个模型放到指定 GPU，不使用自动 CPU 分配。
    loading_options = {} if quantization is None else {"quantization_config": quantization}
    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"],
        revision=config["model_revision"],
        dtype=torch.float16,
        device_map={"": str(expected_device)},
        trust_remote_code=False,
        **loading_options,
    )

    model.eval()

    # 检查实际参数，而不是只相信配置文件。
    actual_devices = sorted(
        {str(parameter.device) for parameter in model.parameters()}
    )
    floating_dtypes = sorted(
        {
            str(parameter.dtype)
            for parameter in model.parameters()
            if parameter.is_floating_point()
        }
    )

    if actual_devices != [str(expected_device)]:
        raise RuntimeError(
            f"Unexpected parameter devices: {actual_devices}"
        )

    if floating_dtypes != ["torch.float16"]:
        raise RuntimeError(
            f"Unexpected floating parameter dtypes: {floating_dtypes}"
        )

    if tokenizer.chat_template is None:
        raise RuntimeError("The tokenizer has no chat template.")

    # Inspect actual bitsandbytes modules; configuration alone is not proof.
    import bitsandbytes as bnb
    quantized = []
    unquantized = []
    for name, module in model.named_modules():
        if isinstance(module, (bnb.nn.Linear8bitLt, bnb.nn.Linear4bit)):
            weight = module.weight
            item = {"name": name, "type": type(module).__name__,
                    "weight_dtype": str(weight.dtype), "device": str(weight.device)}
            if precision == "int8":
                if not isinstance(module, bnb.nn.Linear8bitLt) or weight.dtype != torch.int8:
                    raise RuntimeError(f"Invalid INT8 module: {name}")
            elif precision == "nf4":
                state = getattr(weight, "quant_state", None)
                if (not isinstance(module, bnb.nn.Linear4bit) or state is None
                        or state.quant_type != "nf4" or weight.dtype != torch.uint8
                        or module.compute_dtype != torch.float16):
                    raise RuntimeError(f"Invalid NF4 module: {name}")
                item.update(quant_type=state.quant_type,
                            compute_dtype=str(module.compute_dtype),
                            double_quant=bool(state.nested))
            quantized.append(item)
        elif hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
            unquantized.append({"name": name, "type": type(module).__name__,
                                "dtype": str(module.weight.dtype),
                                "device": str(module.weight.device)})
    if (precision == "fp16" and quantized) or (precision != "fp16" and not quantized):
        raise RuntimeError(f"Quantization did not match requested precision {precision}")

    # A one-token forward probe records actual cache dtype (not a benchmark).
    token_id = tokenizer.bos_token_id
    if token_id is None:
        token_id = tokenizer.eos_token_id
    with torch.inference_mode():
        probe = model(input_ids=torch.tensor([[token_id]], device=expected_device), use_cache=True)
    cache_layers = probe.past_key_values.layers
    cache_dtypes = sorted({str(t.dtype) for layer in cache_layers
                           for t in (layer.keys, layer.values) if t is not None})
    cache_devices = sorted({str(t.device) for layer in cache_layers
                            for t in (layer.keys, layer.values) if t is not None})
    if not cache_dtypes or cache_devices != [str(expected_device)]:
        raise RuntimeError("Cache probe did not stay on the requested CUDA device")
    del probe, cache_layers

    metadata = {
        "model_id": config["model_id"],
        "model_revision": config["model_revision"],
        "tokenizer_revision": config["tokenizer_revision"],
        "precision": precision,
        "quantization_config": quantization.to_dict() if quantization else None,
        "quantized_module_count": len(quantized),
        "quantized_modules": quantized,
        "unquantized_weight_modules": unquantized,
        "cache_probe": {"input_tokens": 1, "dtypes": cache_dtypes,
                        "devices": cache_devices, "purpose": "dtype_check_not_benchmark"},
        "actual_parameter_devices": actual_devices,
        "actual_floating_parameter_dtypes": floating_dtypes,
        "gpu_name": torch.cuda.get_device_name(device_index),
        "cuda_runtime": torch.version.cuda,
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "accelerate",
                "bitsandbytes",
            )
        },
    }

    return model, tokenizer, metadata
