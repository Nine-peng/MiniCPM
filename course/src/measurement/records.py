"""Validate and summarize complete M1 measurement records."""

import math
import re
from collections import defaultdict
from statistics import mean, median, stdev

from .contract import read_jsonl, require
from .scoring import OPTION_PROTOCOL, QUALITY_PROTOCOL, parse_quality_answer

METRICS = (
    "call_wall_ms",
    "batch_tokens_per_s",
    "peak_rss_mib",
    "peak_cuda_allocated_mib",
    "peak_cuda_reserved_mib",
    "score",
)


def validate(path):
    rows = read_jsonl(path.read_bytes())

    require(
        len(rows) >= 2 and all(isinstance(row, dict) for row in rows),
        "Incomplete run",
    )

    if rows[0].get("phase") in ("M2", "M3"):
        from .m2 import analyze
        return rows[0], analyze(rows)[0]

    first, *samples, last = rows

    require(
        first.get("kind") == "load"
        and first.get("status") == "ok"
        and last.get("kind") == "complete",
        "Load failed or run incomplete",
    )

    cfg = first.get("config")
    require(isinstance(cfg, dict), "Missing config")

    purpose = cfg.get("purpose")
    require(
        purpose in ("validation", "quality", "performance"),
        "Invalid purpose",
    )

    for key in (
        "run_id", "config_sha256", "evidence_path", "started_utc"
    ):
        require(
            isinstance(first.get(key), str) and first[key].strip(),
            f"Missing {key}",
        )

    require(
        re.fullmatch(r"[0-9a-f]{64}", first["config_sha256"]) is not None,
        "Invalid config SHA256",
    )

    require(
        type(first.get("synthetic")) is bool,
        "Missing synthetic flag",
    )

    require(
        first.get("phase") == "M1"
        and first.get("experiment_id") == "E00",
        "Invalid phase",
    )

    for key in (
        "machine_id", "code_commit", "model_revision",
        "tokenizer_revision", "prompts_sha256",
    ):
        require(cfg.get(key), f"Missing config {key}")

    for row in rows:
        for key in (
            "run_id", "config_sha256", "config", "synthetic",
            "evidence_path", "phase", "experiment_id",
        ):
            require(
                key in row and row[key] == first[key],
                f"Inconsistent {key}",
            )

    ids = last.get("request_ids")

    require(
        isinstance(ids, list)
        and ids
        and all(isinstance(i, str) and i for i in ids)
        and len(set(ids)) == len(ids),
        "Invalid request manifest",
    )

    if purpose == "performance":
        require(len(ids) == 96, "Performance run must contain 96 requests")

    if purpose == "quality":
        protocol = cfg.get("quality_protocol")
        smoke = cfg.get("quality_smoke", False)
        require(type(smoke) is bool, "Invalid quality_smoke")
        require(protocol in (None, QUALITY_PROTOCOL, OPTION_PROTOCOL), "Unknown quality protocol")
        require(not smoke or protocol in (QUALITY_PROTOCOL, OPTION_PROTOCOL), "Invalid quality smoke protocol")
        require(len(ids) == (4 if smoke else 520), "Invalid quality question count")
        require(
            cfg.get("scoring") == "ceval_option_accuracy",
            "Invalid quality scoring contract",
        )

    expected = set()

    for label, key, minimum in (
        ("warmup", "warmup_runs", 0),
        (purpose, "repeat_runs", 1),
    ):
        count = cfg.get(key)

        require(
            type(count) is int and count >= minimum,
            f"Invalid {key}",
        )

        expected.update(
            (label, repeat, request_id)
            for repeat in range(1, count + 1)
            for request_id in ids
        )

    failures = 0

    for row in samples:
        require(
            row.get("kind") == "request"
            and type(row.get("repeat")) is int
            and isinstance(row.get("request_id"), str),
            "Invalid request row",
        )

        key = (
            row.get("purpose"),
            row["repeat"],
            row["request_id"],
        )

        require(
            key in expected,
            f"Unexpected or duplicate sample {key}",
        )

        expected.remove(key)

        require(
            row.get("status") in ("ok", "error")
            and "error" in row,
            f"Invalid status {key}",
        )

        for metric in (
            "ttft_ms", "decode_tokens_per_s", "request_latency_ms"
        ):
            require(
                metric in row and row[metric] is None,
                f"Unsupported official timing metric {metric} {key}",
            )

        require(
            isinstance(row.get("token_timing_reason"), str)
            and row["token_timing_reason"].strip(),
            f"Missing timing explanation {key}",
        )

        is_scored_quality = (
            purpose == "quality" and row["purpose"] == "quality"
        )

        if is_scored_quality:
            reference = row.get("reference_answer")

            require(
                isinstance(reference, str)
                and reference in ("A", "B", "C", "D"),
                f"Invalid reference_answer {key}",
            )

        if row["status"] == "error":
            require(
                isinstance(row.get("error"), str) and row["error"].strip(),
                f"Missing failure reason {key}",
            )

            require(
                row.get("batch_tokens_per_s") is None,
                f"Failed request cannot have throughput {key}",
            )

            if is_scored_quality:
                require(
                    row.get("score") == 0
                    and row.get("prediction_valid") is False
                    and row.get("prediction_option") is None,
                    f"Failed quality question must score zero {key}",
                )
            else:
                require(
                    row.get("score") is None,
                    f"Unexpected score on unscored request {key}",
                )

            failures += 1
            continue

        require(
            row["error"] is None
            and isinstance(row.get("text"), str)
            and row["text"].strip()
            and row.get("finish_reason"),
            f"Invalid output {key}",
        )

        for name in ("prompt_tokens", "generated_tokens"):
            require(
                type(row.get(name)) is int and row[name] > 0,
                f"Invalid {name} {key}",
            )

        for name in METRICS[:-1]:
            value = row.get(name)

            require(
                type(value) in (int, float)
                and math.isfinite(value)
                and value >= 0,
                f"Invalid {name} {key}",
            )

        require(
            row["call_wall_ms"] > 0
            and math.isclose(
                row["batch_tokens_per_s"],
                row["generated_tokens"] * 1000 / row["call_wall_ms"],
            ),
            f"Inconsistent throughput {key}",
        )

        if is_scored_quality:
            predicted = parse_quality_answer(row["text"], cfg.get("quality_protocol"))

            require(
                row.get("prediction_option") == predicted,
                f"Inconsistent prediction_option {key}",
            )

            require(
                row.get("prediction_valid") is (predicted is not None),
                f"Inconsistent prediction_valid {key}",
            )

            expected_score = int(
                predicted is not None
                and predicted == row["reference_answer"]
            )

            require(
                type(row.get("score")) is int
                and row["score"] == expected_score,
                f"Invalid C-Eval score {key}",
            )
        else:
            require(
                row.get("score") is None,
                f"Unexpected score {key}",
            )

    require(
        not expected,
        f"Missing request samples: {len(expected)}",
    )

    require(
        last.get("failures") == failures
        and last.get("status") == ("error" if failures else "ok"),
        "Inconsistent failure count",
    )

    return first, samples


def describe(values):
    return dict(
        n=len(values),
        mean=mean(values) if values else None,
        median=median(values) if values else None,
        stdev=stdev(values) if len(values) > 1 else None,
    )


def summarize(path):
    rows = read_jsonl(path.read_bytes())
    if rows and isinstance(rows[0], dict) and rows[0].get("phase") in ("M2", "M3"):
        from .m2 import analyze
        return analyze(rows)[1]
    header, samples = validate(path)
    cfg = header["config"]
    purpose = cfg["purpose"]

    groups = defaultdict(list)
    rounds = defaultdict(list)

    for row in samples:
        if row["purpose"] != "warmup":
            groups[row["request_id"]].append(row)
            rounds[row["repeat"]].append(row)

    requests = {}

    for request_id, rows in groups.items():
        ok = [row for row in rows if row["status"] == "ok"]

        requests[request_id] = dict(
            failures=len(rows) - len(ok),
            metrics={
                name: describe([
                    row[name]
                    # for row in ok
                    for row in (rows if name == "score" else ok)
                    if row.get(name) is not None
                ])
                for name in METRICS
            },
        )

    per_round = []
    quality_total = dict(
        denominator=0,
        correct=0,
        incorrect=0,
        invalid_outputs=0,
        failures=0,
        accuracy=None,
    )

    for repeat, rows in sorted(rounds.items()):
        ok = [row for row in rows if row["status"] == "ok"]
        failed = [row for row in rows if row["status"] == "error"]

        tokens = sum(row["generated_tokens"] for row in ok)
        elapsed = sum(row["call_wall_ms"] for row in ok)

        round_report = dict(
            repeat=repeat,
            successes=len(ok),
            failures=len(failed),
            generated_tokens=tokens,
            batch_tokens_per_s=(
                tokens * 1000 / elapsed
                if elapsed and len(ok) == len(rows)
                else None
            ),
        )

        if purpose == "quality":
            denominator = len(rows)
            correct = sum(row["score"] == 1 for row in rows)
            invalid = sum(
                row["status"] == "ok"
                and row["prediction_valid"] is False
                for row in rows
            )

            incorrect = denominator - correct

            round_report["quality"] = dict(
                denominator=denominator,
                correct=correct,
                incorrect=incorrect,
                invalid_outputs=invalid,
                failures=len(failed),
                accuracy=correct / denominator if denominator else None,
            )

            quality_total["denominator"] += denominator
            quality_total["correct"] += correct
            quality_total["incorrect"] += incorrect
            quality_total["invalid_outputs"] += invalid
            quality_total["failures"] += len(failed)

        else:
            round_report["quality"] = None

        per_round.append(round_report)

    if purpose == "quality":
        denominator = quality_total["denominator"]
        quality_total["accuracy"] = (
            quality_total["correct"] / denominator
            if denominator else None
        )
        quality_report = quality_total
    else:
        quality_report = None

    return dict(
        run_id=header["run_id"],
        synthetic=header["synthetic"],
        config=cfg,
        config_sha256=header["config_sha256"],
        requests=requests,
        rounds=per_round,
        quality=quality_report,
    )
