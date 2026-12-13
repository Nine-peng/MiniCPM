"""Measure synchronized B calls and score M1 quality datasets."""

import json
import random
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from uuid import uuid4

from .contract import read_config
from .scoring import OPTION_PROTOCOL, option_token_ids, parse_quality_answer, quality_prompt

MIB = 1024 ** 2

METRIC_DEFAULTS = {
    "call_wall_ms": None,
    "peak_rss_mib": None,
    "peak_cuda_allocated_mib": None,
    "peak_cuda_reserved_mib": None,
}


def token_diagnostics(result):
    """Preserve B's raw callback output without promoting it to benchmark metrics.

    Raw event timestamps and B-derived timing fields remain diagnostic only.
    """
    if result is None or not hasattr(result, "token_events"):
        return None
    return dict(
        measurement_status="diagnostic_only",
        boundary=("cuda_start_before_generate_to_stopping_criteria_after_token_append"
                  if result.event_source == "cuda_event" else "unsynchronized_host_callback"),
        final_cuda_synchronized=result.event_source == "cuda_event",
        per_event_cuda_synchronized=False,
        event_source=result.event_source,
        token_events=[asdict(event) for event in result.token_events],
        ttft_ms=result.ttft_ms,
        request_latency_ms=result.request_latency_ms,
        decode_tokens_per_s=result.decode_tokens_per_s,
        tokenize_ms=result.tokenize_ms,
        stop_reason=result.stop_reason,
    )


def measure(call, torch, process, device, interval):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    rss = [process.memory_info().rss]
    stop = threading.Event()

    def sample():
        while not stop.wait(interval):
            rss.append(process.memory_info().rss)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    started = time.perf_counter()
    result, error = None, None

    try:
        result = call()
        torch.cuda.synchronize(device)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        elapsed = (time.perf_counter() - started) * 1000
        stop.set()
        sampler.join()

    rss.append(process.memory_info().rss)

    return result, error, dict(
        call_wall_ms=elapsed,
        peak_rss_mib=max(rss) / MIB,
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device) / MIB,
        peak_cuda_reserved_mib=torch.cuda.max_memory_reserved(device) / MIB,
    )


def run(config_path, output_path):
    cfg, config_hash, prompts = read_config(config_path)

    if cfg["phase"] in ("M2", "M3"):
        import subprocess
        from pathlib import Path
        from .m2 import check_loader, execute
        root = Path(__file__).resolve().parents[3]
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        if head != cfg["code_commit"]:
            raise ValueError("Measurement code_commit differs from the execution checkout")

    import psutil
    import torch

    from course.src.inference import Request, run_inference
    from course.src.model_loader import load_model

    torch.set_num_threads(cfg["torch_threads"])
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    device = torch.device(cfg["device"])
    is_quality_dataset = cfg["purpose"] == "quality"

    common = dict(
        run_id=uuid4().hex,
        phase=cfg["phase"],
        experiment_id=cfg["experiment_id"],
        synthetic=False,
        config=cfg,
        config_sha256=config_hash,
        evidence_path=str(output_path.resolve()),
        started_utc=datetime.now(timezone.utc).isoformat(),
        versions={
            name: version(name)
            for name in ("torch", "transformers", "psutil")
        },
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    failures = 0

    with output_path.open("x", encoding="utf-8", newline="\n") as stream:

        def write(**row):
            stream.write(
                json.dumps(
                    common | row,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )
            stream.flush()

        started = time.perf_counter()

        try:
            model, tokenizer, metadata = load_model(cfg)
            if cfg["phase"] in ("M2", "M3"):
                check_loader(cfg, metadata)
            inference_cfg = cfg | {"use_chat_template": True}
            if cfg.get("quality_protocol") == OPTION_PROTOCOL:
                ids = option_token_ids(tokenizer)
                if set(ids).intersection(model.generation_config.eos_token_id
                                         if isinstance(model.generation_config.eos_token_id, list)
                                         else [model.generation_config.eos_token_id]):
                    raise ValueError("An option token is also a model EOS")
                inference_cfg["allowed_option_token_ids"] = ids
                common["option_token_ids"] = ids
            common["gpu_name"] = torch.cuda.get_device_name(device)

        except Exception as exc:
            write(
                kind="load",
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )
            return 1

        write(
            kind="load",
            status="ok",
            metadata=metadata,
            load_wall_ms=(time.perf_counter() - started) * 1000,
        )

        if cfg["phase"] in ("M2", "M3"):
            def timed(call):
                return measure(call, torch, psutil.Process(), device,
                               cfg["rss_sampling_interval_ms"] / 1000)

            return execute(inference_cfg, prompts, model, tokenizer, run_inference,
                           Request, timed, write, token_diagnostics)

        for purpose, rounds in (
            ("warmup", cfg["warmup_runs"]),
            (cfg["purpose"], cfg["repeat_runs"]),
        ):
            for repeat in range(1, rounds + 1):
                for item in prompts:

                    request = Request(
                        item["request_id"],
                        quality_prompt(item["prompt"], cfg.get("quality_protocol")),
                    )

                    response = None
                    result = None
                    error = None
                    metrics = dict(METRIC_DEFAULTS)

                    try:
                        response, error, measured = measure(
                            lambda: run_inference(
                                model,
                                tokenizer,
                                [request],
                                inference_cfg,
                                cache_enabled=cfg["use_cache"],
                                batch_size=cfg["batch_size"],
                            ),
                            torch,
                            psutil.Process(),
                            device,
                            cfg["rss_sampling_interval_ms"] / 1000,
                        )
                        metrics.update(measured)

                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"

                    warnings = []

                    if response is not None:
                        try:
                            results = response["results"]

                            if (
                                len(results) != 1
                                or results[0].request_id != request.request_id
                            ):
                                error = "B returned a mismatched request_id or result count"
                            else:
                                result = results[0]

                                if (
                                    result.status != "ok"
                                    or not isinstance(result.text, str)
                                    or not result.text.strip()
                                    or result.generated_tokens < 1
                                ):
                                    error = (
                                        result.error
                                        or f"B returned {result.status} or empty output"
                                    )

                            warnings = response.get("warnings", [])

                            if warnings:
                                error = "; ".join(
                                    filter(None, [error, *warnings])
                                )

                        except Exception as exc:
                            error = (
                                f"B response contract error: "
                                f"{type(exc).__name__}: {exc}"
                            )

                    status = "error" if error else "ok"
                    failures += int(status == "error")

                    # Quality scoring only applies to official quality repeats.
                    scored_quality = (
                        is_quality_dataset and purpose == "quality"
                    )

                    diagnostics = token_diagnostics(result)

                    prediction_option = None
                    prediction_valid = None
                    score = None

                    reference_answer = (
                        item["reference_answer"]
                        if is_quality_dataset
                        else None
                    )

                    if scored_quality:
                        if status == "error":
                            # Failed inference remains in the fixed denominator.
                            prediction_valid = False
                            score = 0
                        else:
                            prediction_option = parse_quality_answer(
                                result.text, cfg.get("quality_protocol")
                            )
                            prediction_valid = prediction_option is not None

                            # Invalid or ambiguous output receives zero.
                            score = int(prediction_option == reference_answer)

                    call_wall_ms = metrics["call_wall_ms"]

                    batch_throughput = None
                    if (
                        status == "ok"
                        and call_wall_ms is not None
                        and call_wall_ms > 0
                    ):
                        batch_throughput = (
                            result.generated_tokens * 1000 / call_wall_ms
                        )

                    timing_reason = (
                        "B event timing is diagnostic only; official TTFT, "
                        "decode throughput and request latency are not accepted. "
                        "call_wall_ms measures the synchronized B call and "
                        "includes tokenization inside B, generation and output decoding; excludes model loading."
                        if diagnostics and diagnostics["token_events"]
                        else
                        "No token events captured; official TTFT, decode "
                        "throughput and request latency remain unavailable. "
                        "call_wall_ms measures the synchronized B call."
                    )

                    write(
                        kind="request",
                        purpose=purpose,
                        repeat=repeat,
                        request_id=request.request_id,
                        status=status,
                        error=error,

                        text=result.text if result is not None else None,
                        prompt_tokens=(
                            result.prompt_tokens if result is not None else None
                        ),
                        generated_tokens=(
                            result.generated_tokens if result is not None else None
                        ),
                        finish_reason=(
                            result.finish_reason if result is not None else None
                        ),

                        ttft_ms=None,
                        decode_tokens_per_s=None,
                        request_latency_ms=None,

                        b_token_diagnostics=diagnostics,
                        b_warnings=warnings,
                        event_source=response.get("event_source", "none") if response else "none",
                        sync_total_ms=response.get("sync_total_ms") if response else None,
                        b_batch_checks=response.get("batch_checks", []) if response else [],
                        subject=item.get("subject"),
                        token_timing_reason=timing_reason,

                        batch_tokens_per_s=batch_throughput,

                        reference_answer=reference_answer,
                        prediction_option=prediction_option,
                        prediction_valid=prediction_valid,
                        score=score,

                        **metrics,
                    )

        write(
            kind="complete",
            status="error" if failures else "ok",
            failures=failures,
            request_ids=[item["request_id"] for item in prompts],
        )

    return int(bool(failures))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("output")
    args = parser.parse_args()

    raise SystemExit(run(args.config, args.output))
