"""M0 shared model loader: FP16 only."""

import importlib.metadata

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(config):
    """Return model, tokenizer, and actual loading metadata."""

    # 当前仅实现 FP16，不能把其他配置悄悄当成 FP16。
    precision = config["precision"]
    if precision != "fp16":
        raise ValueError(
            f"Unsupported precision: {precision}. "
            "This M0 implementation currently supports fp16 only."
        )

    device = torch.device(config["device"])

    if device.type != "cuda":
        raise ValueError("This smoke check requires an explicit CUDA device.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU fallback is not allowed.")

    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()

    if device_index >= torch.cuda.device_count():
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
    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"],
        revision=config["model_revision"],
        dtype=torch.float16,
        device_map={"": str(expected_device)},
        trust_remote_code=False,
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

    metadata = {
        "model_id": config["model_id"],
        "model_revision": config["model_revision"],
        "tokenizer_revision": config["tokenizer_revision"],
        "precision": precision,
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