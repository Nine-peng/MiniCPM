"""M0 environment smoke check; no model download or performance measurement."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone, timedelta


def main():
    report = {
        "phase": "M0", "purpose": "smoke", "machine_id": "local-laptop-01",
        "timestamp": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "core_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
        ).strip(),
        "core_worktree_status": subprocess.check_output(
            ["git", "status", "--short"], cwd=Path(__file__).resolve().parents[2], text=True
        ).strip(),
        "checks": [],
    }
    try:
        import torch
        import transformers
        import accelerate
        import bitsandbytes as bnb
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        report["versions"] = {name: importlib.metadata.version(name) for name in
                              ("torch", "transformers", "accelerate", "bitsandbytes", "huggingface-hub")}
        report["cuda_available"] = torch.cuda.is_available()
        if not report["cuda_available"]:
            raise RuntimeError("CUDA is required; CPU fallback is not allowed")
        report.update(cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                      gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
                      compiled_arches=torch.cuda.get_arch_list())
        torch.manual_seed(0)
        with torch.inference_mode():
            # Exactly representable integer products: compare GPU results to CPU float32.
            cpu_a = (torch.arange(4096).reshape(64, 64) % 3 - 1).float()
            cpu_b = (torch.arange(4096).reshape(64, 64) % 5 - 2).float()
            expected = cpu_a @ cpu_b
            for dtype in (torch.float32, torch.float16):
                result = cpu_a.to(device="cuda", dtype=dtype) @ cpu_b.to(device="cuda", dtype=dtype)
                torch.cuda.synchronize()
                torch.testing.assert_close(result.float().cpu(), expected, rtol=0, atol=0)
                report["checks"].append({"name": "matmul", "dtype": str(dtype),
                                          "device": str(result.device), "status": "passed"})
            # Small synthetic layers check CUDA kernels only, not MiniCPM compatibility.
            inputs = torch.randn(2, 64, device="cuda", dtype=torch.float16)
            for mode in ("int8", "nf4"):
                layer = (bnb.nn.Linear8bitLt(64, 32, bias=False, has_fp16_weights=False)
                         if mode == "int8" else bnb.nn.Linear4bit(
                             64, 32, bias=False, compute_dtype=torch.float16, quant_type="nf4"))
                reference_weight = layer.weight.detach().float().clone()
                layer = layer.eval().to("cuda")
                result = layer(inputs)
                torch.cuda.synchronize()
                if result.device.type != "cuda" or result.shape != (2, 32) or not torch.isfinite(result).all():
                    raise RuntimeError(f"Invalid {mode} CUDA output")
                reference = inputs.float().cpu() @ reference_weight.T
                relative_error = ((result.float().cpu() - reference).norm() / reference.norm()).item()
                if relative_error > 0.3:
                    raise RuntimeError(f"Unexpected {mode} synthetic relative error: {relative_error}")
                report["checks"].append({"name": "synthetic_linear", "quantization": mode,
                    "module": type(layer).__name__, "weight_dtype": str(layer.weight.dtype),
                    "output_dtype": str(result.dtype), "device": str(result.device),
                    "relative_l2_error": relative_error, "status": "passed"})
        report["status"] = "passed"
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
