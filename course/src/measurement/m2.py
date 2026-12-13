"""One synchronous call per physical batch. M1 retains its original schema."""
import math
import re
import time
from collections import Counter
from statistics import mean, stdev

from .contract import require
from .scoring import OPTION_PROTOCOL, parse_quality_answer, quality_prompt

PEAKS = ("peak_rss_mib", "peak_cuda_allocated_mib", "peak_cuda_reserved_mib")
VARIANTS = {
    "E01": ("weight_quantization", ("int8", "nf4"), True, (1,), "original"),
    "E02": ("use_cache", ("fp16",), False, (1,), "original"),
    "E04": ("batch_size", ("fp16",), True, (2, 4), "original"),
    "E05": ("order", ("fp16",), True, (2,), "length"),
}


def check_variant(cfg):
    exp = cfg.get("experiment_id")
    combo = cfg.get("phase") == "M3"
    require((combo and exp == "E06") or (cfg.get("phase") == "M2" and exp in VARIANTS),
            "Unknown batched experiment")
    variant = ("quantization_and_batching", ("nf4",), True, (2,), "original") if combo else VARIANTS[exp]
    variable, precisions, cache, sizes, order = variant
    require(cfg.get("status") == "frozen" and not cfg.get("pending_agreement"),
            "Unapproved M2 configuration")
    require(cfg.get("precision") in precisions and cfg.get("use_cache") is cache
            and type(cfg.get("batch_size")) is int and cfg["batch_size"] in sizes
            and cfg.get("order", "original") == order
            and cfg.get("experiment_variable") == variable, "Invalid M2 combination")
    require(isinstance(cfg.get("baseline_run_id"), str) and cfg["baseline_run_id"].strip(),
            "Missing baseline_run_id")
    for key, length in (("baseline_code_commit", 40), ("baseline_records_sha256", 64),
                        ("code_commit", 40), ("prompts_sha256", 64)):
        require(re.fullmatch(f"[0-9a-f]{{{length}}}", str(cfg.get(key))), f"Invalid {key}")
    quality = cfg.get("purpose") == "quality"
    if quality:
        require(exp in ("E01", "E06") and cfg.get("quality_protocol") == OPTION_PROTOCOL
                and cfg.get("scoring") == "ceval_option_accuracy"
                and not cfg.get("quality_smoke") and cfg.get("capture_events") is False,
                "Expected v3 quality")
    else:
        require(cfg.get("purpose") == "performance" and not cfg.get("quality_protocol"),
                "Expected M2 performance")
    expected = (520, 1, 0, 1) if quality else (96, 64, 2, 5)
    if combo:
        require(cfg.get("order") == "original" and cfg.get("run_scope") in ("formal", "smoke"),
                "Expected explicit E06 order and run scope")
        require(cfg.get("capture_events") is (not quality)
                and cfg.get("event_mode", "auto") == "auto", "Invalid E06 event policy")
        if cfg["run_scope"] == "smoke":
            expected = (4, 1, 0, 1) if quality else (3, 64, 0, 1)
        elif quality:
            require(cfg.get("quality_acceptance") == {"min_correct": 123, "max_invalid": 0, "max_failures": 0},
                    "Missing formal quality acceptance criteria")
    for key, value in zip(("expected_samples", "max_new_tokens", "warmup_runs", "repeat_runs"), expected):
        require(type(cfg.get(key)) is int and cfg[key] == value, f"Invalid {key}")
    if exp in ("E01", "E06"):
        expected_quant = cfg.get("expected_quantization")
        require(isinstance(expected_quant, dict)
                and expected_quant.get("load_in_8bit") is (cfg["precision"] == "int8")
                and expected_quant.get("load_in_4bit") is (cfg["precision"] == "nf4"),
                "Missing quantization expectations")


def check_loader(cfg, metadata):
    require(metadata.get("precision") == cfg["precision"]
            and metadata.get("actual_parameter_devices") == [cfg["device"]],
            "Actual precision/device mismatch")
    if cfg["experiment_id"] == "E06":
        from course.src.quantization.e06 import validate_e06_loading
        validate_e06_loading(cfg, metadata)
    elif cfg["experiment_id"] == "E01":
        from course.src.quantization.e01 import validate_e01_loading
        validate_e01_loading(cfg, metadata)



def prepare(cfg, prompts, tokenizer, request_type):
    start = time.perf_counter()
    requests = [request_type(p["request_id"], quality_prompt(p["prompt"], cfg.get("quality_protocol")))
                for p in prompts]
    if cfg["batch_size"] == 1:
        groups = [[request] for request in requests]
    else:
        from course.src.batching.planner import measure_prompt_lengths, plan_batches
        lengths = measure_prompt_lengths(tokenizer, [r.prompt for r in requests])
        plan = plan_batches(lengths, cfg["batch_size"], cfg.get("order", "original"))
        groups = [[requests[i] for i in batch] for batch in plan.batches]
    calls = [(group, [r.request_id for r in group]) for group in groups]
    return calls, (time.perf_counter() - start) * 1000


def unpack(payload, ids, cfg):
    require(payload["cache_enabled"] is cfg["use_cache"], "Unexpected cache mode")
    require(not payload.get("warnings"), str(payload.get("warnings")))
    results = {r.request_id: r for r in payload["results"]}
    require(len(payload["results"]) == len(ids) and set(results) == set(ids), "Result ID mismatch")
    if cfg["batch_size"] > 1:
        batch, = payload["batches"]
        require(batch["request_ids"] == ids and batch["size"] == len(ids)
                and all(r.batch_id == batch["batch_id"] for r in results.values()),
                "B batch membership mismatch")
        padded = max(r.prompt_tokens for r in results.values())
        require(batch["padded_length"] == padded
                and batch["padding_tokens"] == padded * len(ids) - sum(r.prompt_tokens for r in results.values())
                and batch["generated_tokens"] == sum(r.generated_tokens for r in results.values()),
                "B batch totals mismatch")
    else:
        batch = None
    return results, batch


def execute(cfg, prompts, model, tokenizer, infer, request_type, timed, write, diagnostics):
    ids = [p["request_id"] for p in prompts]
    references = {p["request_id"]: p.get("reference_answer") for p in prompts}
    failures = 0
    for purpose, count in (("warmup", cfg["warmup_runs"]), (cfg["purpose"], cfg["repeat_runs"])):
        for repeat in range(1, count + 1):
            groups, prepare_ms = prepare(cfg, prompts, tokenizer, request_type)
            write(kind="plan", purpose=purpose, repeat=repeat, prepare_ms=prepare_ms,
                  batch_plan=[members for _, members in groups])
            for index, (group, members) in enumerate(groups):
                key = dict(purpose=purpose, repeat=repeat, batch_id=index)
                options = dict(cache_enabled=cfg["use_cache"], batch_size=cfg["batch_size"])
                if cfg["batch_size"] > 1:
                    options["batch_plan"] = [members]
                metrics = {}
                results, batch = {}, None
                try:
                    payload, error, metrics = timed(lambda: infer(model, tokenizer, group, cfg, **options))
                    if not error:
                        results, batch = unpack(payload, members, cfg)
                        require(metrics["call_wall_ms"] > 0, "Invalid wall time")
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                rows = []
                for rid in members:
                    result = results.get(rid)
                    reason = error
                    if not reason and (result.status != "ok" or not result.text.strip()
                                       or result.generated_tokens < 1):
                        reason = result.error or "Unusable response"
                    valid = not reason
                    option = None
                    score = None
                    if purpose == "quality":
                        if valid:
                            option = parse_quality_answer(result.text, OPTION_PROTOCOL)
                        score = int(option == references[rid])
                    rows.append(dict(
                        **key, kind="request", request_id=rid, status="ok" if valid else "error",
                        error=reason, text=getattr(result, "text", None),
                        prompt_tokens=getattr(result, "prompt_tokens", None),
                        generated_tokens=getattr(result, "generated_tokens", None),
                        finish_reason=getattr(result, "finish_reason", None),
                        stop_reason=getattr(result, "stop_reason", None),
                        b_token_diagnostics=diagnostics(result), ttft_ms=None,
                        request_latency_ms=None, decode_tokens_per_s=None,
                        reference_answer=references[rid], prediction_option=option,
                        prediction_valid=(option is not None) if purpose == "quality" else None,
                        score=score))
                failed = sum(row["status"] == "error" for row in rows)
                failures += failed
                tokens = sum(row["generated_tokens"] for row in rows if row["status"] == "ok")
                write(**key, kind="batch", request_ids=members, size=len(members),
                      status="error" if failed else "ok", b_batch=batch, generated_tokens=tokens,
                      padded_length=batch["padded_length"] if batch else rows[0]["prompt_tokens"],
                      padding_tokens=batch["padding_tokens"] if batch else (None if failed else 0),
                      batch_tokens_per_s=None if failed else tokens * 1000 / metrics["call_wall_ms"],
                      **metrics)
                for row in rows:
                    write(**row)
    write(kind="complete", status="error" if failures else "ok", failures=failures, request_ids=ids)
    return int(bool(failures))


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def analyze(rows):
    first, *body, last = rows
    cfg = first["config"]
    check_variant(cfg)
    require(first["kind"] == "load" and first["status"] == "ok" and last["kind"] == "complete",
            "Incomplete batched run")
    check_loader(cfg, first["metadata"])
    ids = last["request_ids"]
    require(len(ids) == len(set(ids)) == cfg["expected_samples"], "Invalid request manifest")
    require(first["phase"] == cfg["phase"] and first["experiment_id"] == cfg["experiment_id"]
            and re.fullmatch("[0-9a-f]{64}", first["config_sha256"]), "Invalid run identity")
    for row in rows:
        for key in ("run_id", "config", "config_sha256", "phase", "experiment_id", "synthetic"):
            require(row[key] == first[key], f"Inconsistent {key}")
    stream = iter(body)
    samples, rounds = [], []
    failures = 0
    for purpose, count in (("warmup", cfg["warmup_runs"]), (cfg["purpose"], cfg["repeat_runs"])):
        for repeat in range(1, count + 1):
            def take(kind):
                row = next(stream, None)
                require(row and row.get("kind") == kind and row.get("purpose") == purpose
                        and row.get("repeat") == repeat, f"Missing or misplaced {kind}")
                return row

            plan = take("plan")
            groups = plan["batch_plan"]
            order = [rid for group in groups for rid in group]
            require(Counter(order) == Counter(ids), "Duplicate, missing or unknown request")
            if cfg.get("order") != "length":
                require(order == ids, "Unexpected reorder")
            prep = plan["prepare_ms"]
            require(nonnegative(prep), "Invalid preparation time")
            calls, tokens, failed, pads, positions = 0, 0, 0, 0, 0
            peaks = {name: 0 for name in PEAKS}
            by_id = {}
            for index, group in enumerate(groups):
                batch = take("batch")
                size = min(cfg["batch_size"], len(ids) - index * cfg["batch_size"])
                require(size > 0 and batch["batch_id"] == index and batch["request_ids"] == group
                        and len(group) == batch["size"] == size, "Bad batch membership")
                bad = generated = 0
                for rid in group:
                    row = take("request")
                    require(row["request_id"] == rid and row["batch_id"] == index, "Bad request mapping")
                    require(all(row.get(k) is None for k in ("call_wall_ms", "batch_tokens_per_s",
                            "ttft_ms", "decode_tokens_per_s", "request_latency_ms", *PEAKS)),
                            "Batch metric copied to request")
                    by_id[rid] = row
                    if row["status"] == "error":
                        require(row["error"], "Missing error")
                        bad += 1
                    else:
                        require(row["status"] == "ok" and row["error"] is None
                                and row["text"].strip() and row["finish_reason"]
                                and type(row["generated_tokens"]) is int
                                and 0 < row["generated_tokens"] <= cfg["max_new_tokens"]
                                and type(row["prompt_tokens"]) is int and row["prompt_tokens"] > 0,
                                "Invalid request output")
                        generated += row["generated_tokens"]
                    if purpose == "quality":
                        prediction = parse_quality_answer(row["text"], OPTION_PROTOCOL) if row["status"] == "ok" else None
                        require(row["reference_answer"] in ("A", "B", "C", "D")
                                and row["prediction_option"] == prediction
                                and row["prediction_valid"] is (prediction is not None)
                                and row["score"] == int(prediction == row["reference_answer"]),
                                "Invalid quality score")
                    else:
                        require(row.get("score") is None, "Unexpected quality score")
                require(batch["generated_tokens"] == generated
                        and batch["status"] == ("error" if bad else "ok"), "Invalid batch totals")
                tokens += generated
                failed += bad
                if bad:
                    require(batch["batch_tokens_per_s"] is None, "Failed batch has throughput")
                    continue
                wall = batch["call_wall_ms"]
                require(nonnegative(wall) and wall > 0
                        and math.isclose(batch["batch_tokens_per_s"], generated * 1000 / wall),
                        "Bad batch throughput")
                lengths = [by_id[rid]["prompt_tokens"] for rid in group]
                require(batch["padded_length"] == max(lengths)
                        and batch["padding_tokens"] == size * max(lengths) - sum(lengths),
                        "Invalid padding")
                calls += wall
                pads += batch["padding_tokens"]
                positions += size * max(lengths)
                for name in peaks:
                    require(nonnegative(batch[name]), f"Invalid {name}")
                    peaks[name] = max(peaks[name], batch[name])
            if cfg.get("order") == "length" and not failed:
                require(order == sorted(ids, key=lambda rid: -by_id[rid]["prompt_tokens"]),
                        "Invalid stable length order")
            samples.extend(by_id[rid] for rid in ids)
            failures += failed
            if purpose == "warmup":
                continue
            rounds.append(dict(
                repeat=repeat, failures=failed, successes=len(ids)-failed, generated_tokens=tokens,
                prepare_ms=prep, call_wall_ms=None if failed else calls,
                batch_tokens_per_s=None if failed else 1000*tokens/calls,
                including_preparation_tokens_per_s=None if failed else 1000*tokens/(calls+prep),
                padding_tokens=None if failed else pads, padding_ratio=None if failed else pads/positions,
                **{k: None if failed else v for k,v in peaks.items()}))
    require(next(stream, None) is None and last["failures"] == failures
            and last["status"] == ("error" if failures else "ok"), "Invalid completion")
    summary = {}
    for name in ("call_wall_ms", "prepare_ms", "batch_tokens_per_s",
                 "including_preparation_tokens_per_s", "generated_tokens", "padding_ratio", *PEAKS):
        values = [r[name] for r in rounds if r[name] is not None]
        summary[name] = dict(n=len(values), mean=mean(values) if values else None,
                             stdev=stdev(values) if len(values) > 1 else None)
    quality = None
    if cfg["purpose"] == "quality":
        correct = sum(row["score"] for row in samples)
        counts = Counter(row["prediction_option"] for row in samples)
        denominator = cfg["expected_samples"]
        quality = dict(denominator=denominator, correct=correct, accuracy=correct/denominator,
                       failures=failures, invalid_outputs=counts[None]-failures,
                       valid_wrong=denominator-counts[None]-correct,
                       option_distribution={k: counts[k] for k in "ABCD"})
    return samples, dict(run_id=first["run_id"], config=cfg, config_sha256=first["config_sha256"],
                         synthetic=first["synthetic"], status=last["status"], failures=failures,
                         rounds=rounds, statistics=summary, quality=quality)
