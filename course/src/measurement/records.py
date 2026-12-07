"""Validate M1 evidence independently of the M0 validator."""
import math
import re
from collections import defaultdict
from statistics import mean, median, stdev

from .contract import read_jsonl, require

METRICS = ("call_wall_ms", "batch_tokens_per_s", "peak_rss_mib",
           "peak_cuda_allocated_mib", "peak_cuda_reserved_mib", "score")


def validate(path):
    rows = read_jsonl(path.read_bytes())
    require(len(rows) >= 2 and all(isinstance(row, dict) for row in rows), "Incomplete run")
    first, *samples, last = rows
    require(first.get("kind") == "load" and first.get("status") == "ok"
            and last.get("kind") == "complete", "Load failed or run incomplete")
    cfg = first.get("config")
    require(isinstance(cfg, dict), "Missing config")
    purpose = cfg.get("purpose")
    require(purpose in ("validation", "quality", "performance"), "Invalid purpose")
    for key in ("run_id", "config_sha256", "evidence_path", "started_utc"):
        require(isinstance(first.get(key), str) and first[key].strip(), f"Missing {key}")
    require(re.fullmatch(r"[0-9a-f]{64}", first["config_sha256"]), "Invalid config SHA256")
    require(type(first.get("synthetic")) is bool, "Missing synthetic flag")
    require(first.get("phase") == "M1" and first.get("experiment_id") == "E00", "Invalid phase")
    for key in ("machine_id", "code_commit", "model_revision", "tokenizer_revision",
                "prompts_sha256"):
        require(cfg.get(key), f"Missing config {key}")
    for row in rows:
        for key in ("run_id", "config_sha256", "config", "synthetic", "evidence_path",
                    "phase", "experiment_id"):
            require(key in row and row[key] == first[key], f"Inconsistent {key}")
    ids = last.get("request_ids")
    require(isinstance(ids, list) and ids and all(isinstance(i, str) and i for i in ids)
            and len(set(ids)) == len(ids), "Invalid request manifest")
    expected = set()
    for label, key, minimum in (("warmup", "warmup_runs", 0), (purpose, "repeat_runs", 1)):
        count = cfg.get(key)
        require(type(count) is int and count >= minimum, f"Invalid {key}")
        expected.update((label, repeat, request_id)
                        for repeat in range(1, count + 1) for request_id in ids)
    failures = 0
    for row in samples:
        require(row.get("kind") == "request" and type(row.get("repeat")) is int
                and isinstance(row.get("request_id"), str), "Invalid request row")
        key = (row.get("purpose"), row["repeat"], row["request_id"])
        require(key in expected, f"Unexpected or duplicate sample {key}")
        expected.remove(key)
        require(row.get("status") in ("ok", "error") and "error" in row, f"Invalid status {key}")
        for metric in ("ttft_ms", "decode_tokens_per_s", "request_latency_ms"):
            require(metric in row and row[metric] is None, f"Unsupported {metric}")
        require(row.get("token_timing_reason"), "Missing explanation for token timing")
        if row["status"] == "error":
            require(row["error"] and row.get("score") is None
                    and row.get("batch_tokens_per_s") is None, f"Invalid failure {key}")
            failures += 1
            continue
        require(row["error"] is None and isinstance(row.get("text"), str)
                and row["text"].strip() and row.get("finish_reason"), f"Invalid output {key}")
        for name in ("prompt_tokens", "generated_tokens"):
            require(type(row.get(name)) is int and row[name] > 0, f"Invalid {name} {key}")
        for name in METRICS[:-1]:
            value = row.get(name)
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                    f"Invalid {name} {key}")
        require(row["call_wall_ms"] > 0 and math.isclose(
            row["batch_tokens_per_s"], row["generated_tokens"] * 1000 / row["call_wall_ms"]),
            f"Inconsistent throughput {key}")
        if row["purpose"] == "quality":
            require(isinstance(row.get("answer"), str) and row["answer"].strip()
                    and type(row.get("score")) is int
                    and row["score"] == int(row["answer"].strip() == row["text"].strip()),
                    f"Invalid score {key}")
        else:
            require(row.get("score") is None, f"Unexpected score {key}")
    require(not expected, "Missing request samples")
    require(last.get("failures") == failures and last.get("status") == ("error" if failures else "ok"),
            "Inconsistent failure count")
    return first, samples


def describe(values):
    return dict(n=len(values), mean=mean(values) if values else None,
                median=median(values) if values else None,
                stdev=stdev(values) if len(values) > 1 else None)


def summarize(path):
    header, samples = validate(path)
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
            metrics={name: describe([row[name] for row in ok if row.get(name) is not None])
                     for name in METRICS},
        )
    per_round = []
    for repeat, rows in rounds.items():
        ok = [row for row in rows if row["status"] == "ok"]
        tokens = sum(row["generated_tokens"] for row in ok)
        elapsed = sum(row["call_wall_ms"] for row in ok)
        per_round.append(dict(repeat=repeat, successes=len(ok), failures=len(rows) - len(ok),
                              generated_tokens=tokens,
                              quality=describe([row["score"] for row in ok if row["score"] is not None]),
                              batch_tokens_per_s=tokens * 1000 / elapsed if elapsed and len(ok) == len(rows) else None))
    return dict(run_id=header["run_id"], synthetic=header["synthetic"], config=header["config"],
                config_sha256=header["config_sha256"], requests=requests, rounds=per_round)
