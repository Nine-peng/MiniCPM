"""Small GPU integration check, never a formal M2 benchmark or quality score."""
import argparse
import gc
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import psutil
    import torch
    from course.src.model_loader import load_model
    from course.src.inference import Request, run_inference
    from course.src.measurement.runner import measure
    from course.src.measurement.m2 import check_loader, unpack
    from course.src.measurement.scoring import OPTION_PROTOCOL, option_token_ids, quality_prompt

    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    changes = subprocess.check_output(["git", "status", "--porcelain", "--", "course/src", "course/scripts"],
                                      cwd=root, text=True).strip()
    if changes:
        raise ValueError("Commit runtime changes before GPU validation")
    input_path = root / "course/benchmarks/prompts.smoke.jsonl"
    prompts = [json.loads(line) for line in input_path.read_text(encoding="utf-8-sig").splitlines()][:2]
    prompts = [dict(request_id=p.get("request_id", p.get("id")), prompt=p["prompt"]) for p in prompts]
    quality_path = root / "course/benchmarks/ceval_quality.smoke4.jsonl"
    quality = [json.loads(line) for line in quality_path.read_text(encoding="utf-8-sig").splitlines()][:2]
    failed = False
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        def write(**row):
            stream.write(json.dumps(dict(code_commit=commit, purpose="integration_validation_only",
                formal_benchmark=False, **row), ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
        write(kind="start", input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
              quality_input_sha256=hashlib.sha256(quality_path.read_bytes()).hexdigest(),
              note="GPU background load present; timings are diagnostics only; no full dataset execution.")
        for precision in ("int8", "nf4", "fp16"):
            model = tokenizer = None
            try:
                template = (f"m2-e01-{precision}.performance.json" if precision != "fp16"
                            else "m2-e02.performance.draft.json")
                cfg = json.loads((root / "course/configs" / template).read_bytes())
                torch.manual_seed(cfg["seed"])
                torch.set_num_threads(cfg["torch_threads"])
                model, tokenizer, meta = load_model(cfg)
                check_loader(cfg, meta)
                write(kind="load", precision=precision, status="passed", metadata=meta)
                def invoke(prompt, cache, limit, options=None):
                    request = Request(prompt["request_id"], prompt["prompt"])
                    call_cfg = cfg | dict(max_new_tokens=limit, capture_events=True,
                                          use_chat_template=True, use_cache=cache)
                    if options is not None:
                        call_cfg.update(allowed_option_token_ids=options, capture_events=False)
                    response, error, metrics = measure(
                        lambda: run_inference(model, tokenizer, [request], call_cfg,
                                              cache_enabled=cache, batch_size=1),
                        torch, psutil.Process(), torch.device(cfg["device"]), .01)
                    if error:
                        raise RuntimeError(error)
                    results, _ = unpack(response, [request.request_id], call_cfg)
                    result = results[request.request_id]
                    if result.status != "ok" or not 0 < result.generated_tokens <= limit:
                        raise ValueError("Invalid validation response")
                    if options is not None and (result.text.strip() not in "ABCD"
                                                or len(result.text.strip()) != 1
                                                or result.generated_tokens != 1):
                        raise ValueError("Constrained option generation failed")
                    write(kind="request", precision=precision, cache=cache, limit=limit,
                          constrained=options is not None, result=asdict(result),
                          diagnostic_measurement=metrics, batch_checks=response["batch_checks"])
                    return result
                for prompt in prompts:
                    if precision == "fp16":
                        enabled = invoke(prompt, True, 8)
                        disabled = invoke(prompt, False, 8)
                        same = (enabled.text, enabled.generated_tokens, enabled.finish_reason) == (
                            disabled.text, disabled.generated_tokens, disabled.finish_reason)
                        write(kind="cache_comparison", request_id=prompt["request_id"], passed=same)
                        if not same:
                            raise ValueError("Cache output differs; review before formal E02")
                    else:
                        invoke(prompt, True, 8)
                if precision != "fp16":
                    ids = option_token_ids(tokenizer)
                    for item in quality:
                        invoke(dict(request_id=item["request_id"],
                                    prompt=quality_prompt(item["prompt"], OPTION_PROTOCOL)), True, 1, ids)
                write(kind="configuration_complete", precision=precision, status="passed")
            except Exception as exc:
                failed = True
                write(kind="configuration_complete", precision=precision, status="failed",
                      error=f"{type(exc).__name__}: {exc}")
                break
            finally:
                del model, tokenizer
                gc.collect()
                torch.cuda.empty_cache()
        write(kind="complete", passed=not failed)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
