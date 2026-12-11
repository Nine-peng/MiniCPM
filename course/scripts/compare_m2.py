"""Generate a same-machine M2 comparison table and text chart from JSONL."""
import argparse
import hashlib
from pathlib import Path
from statistics import mean, stdev

from course.src.measurement.contract import require
from course.src.measurement.records import summarize, validate


def compare(baseline, candidate):
    base, old_rows = validate(baseline)
    current, new_rows = validate(candidate)
    cfg, reference = current["config"], base["config"]
    require(current["phase"] == "M2", "Expected an M2 candidate")
    require(base["synthetic"] == current["synthetic"], "Synthetic and real evidence differ")
    require(base["run_id"] == cfg["baseline_run_id"]
            and reference["code_commit"] == cfg["baseline_code_commit"]
            and hashlib.sha256(baseline.read_bytes()).hexdigest() == cfg["baseline_records_sha256"],
            "Baseline identity mismatch")
    for key in ("machine_id", "model_id", "model_revision", "tokenizer_revision", "device",
                "prompts_sha256", "purpose", "max_new_tokens", "quality_protocol", "scoring",
                "do_sample", "enable_thinking", "seed", "torch_threads", "truncation",
                "timing_boundary", "warmup_runs", "repeat_runs", "repeat_unit",
                "rss_sampling_interval_ms", "capture_events"):
        require(cfg.get(key) == reference.get(key), f"Noncomparable {key}")
    require(cfg.get("event_mode", "auto") == reference.get("event_mode", "auto"),
            "Different event modes")
    bucket = cfg["experiment_id"] == "E05"
    require(reference["precision"] == "fp16" and reference["use_cache"] is True
            and reference["batch_size"] == (2 if bucket else 1)
            and reference.get("order", "original") == "original", "Unexpected comparator")
    require(all(r["status"] == "ok" for r in old_rows + new_rows), "Failures prevent speedup claims")
    old, new = summarize(baseline), summarize(candidate)
    def outputs(rows):
        return {(r["repeat"], r["request_id"]): r["text"] for r in rows if r["purpose"] != "warmup"}
    before, after = outputs(old_rows), outputs(new_rows)
    require(before.keys() == after.keys(), "Different request sets")
    changes = sum(before[key] != after[key] for key in before)
    print("run_id", base["run_id"], current["run_id"])
    print("changed outputs", changes)
    if cfg["purpose"] == "quality":
        a, b = old["quality"]["accuracy"], new["quality"]["accuracy"]
        print(f"accuracy {a:.2%} -> {b:.2%}, {(b-a)*100:+.2f} pp")
        print(new["quality"])
        return
    metric = "including_preparation_tokens_per_s" if bucket else "batch_tokens_per_s"
    if bucket:
        require(base["phase"] == "M2", "E05 requires a baseline with preparation costs")
    series = [[r[metric] for r in report["rounds"]] for report in (old, new)]
    maximum = max(map(mean, series))
    print("run       generated tokens    mean tok/s    sample SD    " + metric)
    for label, report, values in zip(("baseline", "candidate"), (old, new), series):
        tokens = sum(r["generated_tokens"] for r in report["rounds"])
        bar = "#" * round(mean(values) * 32 / maximum)
        print(f"{label:10}{tokens:16} {mean(values):12.3f} {stdev(values):12.3f}    {bar}")
    if changes and cfg["experiment_id"] in ("E02", "E04", "E05"):
        print("Output differences require review before interpreting speedup.")
    else:
        print(f"Observed throughput change {mean(series[1])/mean(series[0])-1:+.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.candidate)
