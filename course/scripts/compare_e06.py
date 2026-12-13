"""Compare a formal E06 record with all applicable A-indexed references."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from course.src.measurement.contract import require
from course.src.measurement.records import summarize, validate

SHARED = ("machine_id", "model_id", "model_revision", "tokenizer_revision", "device",
          "prompts_sha256", "purpose", "max_new_tokens", "quality_protocol", "scoring",
          "do_sample", "enable_thinking", "seed", "torch_threads", "truncation",
          "timing_boundary", "warmup_runs", "repeat_runs", "repeat_unit",
          "rss_sampling_interval_ms", "capture_events")


def performance(report, samples):
    result = {}
    for name in ("batch_tokens_per_s", "including_preparation_tokens_per_s", "prepare_ms",
                 "call_wall_ms", "generated_tokens", "peak_rss_mib",
                 "peak_cuda_allocated_mib", "peak_cuda_reserved_mib", "padding_ratio"):
        values = [row.get(name) for row in report["rounds"]]
        if name in ("call_wall_ms", "peak_rss_mib", "peak_cuda_allocated_mib", "peak_cuda_reserved_mib") and all(v is None for v in values):
            for index, round_row in enumerate(report["rounds"]):
                requests = [r for r in samples if r["purpose"] != "warmup" and r["repeat"] == round_row["repeat"]]
                if requests and all(r["status"] == "ok" and r.get(name) is not None for r in requests):
                    reducer = sum if name == "call_wall_ms" else max
                    values[index] = reducer(r[name] for r in requests)
        result[name] = dict(rounds=values, mean=mean(values) if values and None not in values else None,
                            stdev=stdev(values) if len(values) > 1 and None not in values else None)
    return result


def compare(record, docs_root, index_path):
    header, rows = validate(record)
    cfg = header["config"]
    require((cfg["phase"], cfg["experiment_id"], cfg["run_scope"]) == ("M3", "E06", "formal"),
            "Expected formal E06")
    index = json.loads(index_path.read_bytes())["references"]
    quality = cfg["purpose"] == "quality"
    keys = ("quality_primary_without_batching", "quality_fp16_project_reference") if quality else (
        "performance_primary_without_quantization", "performance_without_batching", "performance_e00")
    result = summarize(record)
    candidate = result["quality"] if quality else performance(result, rows)
    if quality:
        result["quality_candidate_pass"] = (candidate["correct"] >= cfg["quality_acceptance"]["min_correct"]
                                            and candidate["invalid_outputs"] == candidate["failures"] == 0)
    result["comparisons"] = []
    for key in keys:
        entry = index[key]
        path = docs_root / entry["path"]
        ref, ref_rows = validate(path)
        ref_cfg = ref["config"]
        require(hashlib.sha256(path.read_bytes()).hexdigest() == entry["records_sha256"]
                and ref["run_id"] == entry["run_id"] and ref_cfg["code_commit"] == entry["code_commit"],
                f"Reference identity mismatch: {key}")
        require(ref["synthetic"] == header["synthetic"], f"Evidence type mismatch: {key}")
        if key == keys[0]:
            for field, expected in (("run_id", entry["run_id"]), ("code_commit", entry["code_commit"]),
                                    ("records_sha256", entry["records_sha256"])):
                require(cfg["baseline_" + field] == expected, f"Primary binding mismatch: {field}")
        for field in (*SHARED, "precision", "batch_size", "use_cache", "order"):
            require(ref_cfg.get(field) == entry["config"].get(field), f"Index mismatch: {key}/{field}")
        for field in SHARED:
            require(cfg.get(field) == ref_cfg.get(field), f"Noncomparable: {key}/{field}")
        require(cfg.get("event_mode", "auto") == ref_cfg.get("event_mode", "auto"),
                f"Event mode mismatch: {key}")
        old = {(r["repeat"], r["request_id"]): r for r in ref_rows if r["purpose"] != "warmup"}
        new = {(r["repeat"], r["request_id"]): r for r in rows if r["purpose"] != "warmup"}
        require(old.keys() == new.keys(), f"Different request sets: {key}")
        reference_report = summarize(path)
        change = {"reference": key, "run_id": ref["run_id"],
                  "changed_outputs": sum(old[k]["text"] != new[k]["text"] for k in old)}
        if quality:
            require(all(old[k]["reference_answer"] == new[k]["reference_answer"] for k in old),
                    f"Reference answer mismatch: {key}")
            baseline = reference_report["quality"]
            change.update(accuracy_delta_pp=100 * (candidate["accuracy"] - baseline["accuracy"]),
                          changed_requests=[k[1] for k in old if old[k]["prediction_option"] != new[k]["prediction_option"]],
                          reference_options={letter: sum(r["prediction_option"] == letter for r in old.values())
                                             for letter in "ABCD"})
        else:
            baseline = performance(reference_report, ref_rows)
            for metric in ("batch_tokens_per_s", "including_preparation_tokens_per_s"):
                a, b = baseline[metric]["mean"], candidate[metric]["mean"]
                change[metric + "_change_pct"] = 100 * (b / a - 1) if a and b is not None else None
        change["reference_metrics"] = baseline
        result["comparisons"].append(change)
    result["candidate_metrics"] = candidate
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--docs-root", required=True, type=Path)
    parser.add_argument("--index", type=Path, default=Path("course/configs/m3-e06.references.json"))
    args = parser.parse_args()
    print(json.dumps(compare(args.record, args.docs_root, args.index), indent=2, allow_nan=False))
