"""Offline E01 reference matching, separate from C's execution contract."""
from .e01 import expected_quantization


MATCH_FIELDS = (
    "purpose", "machine_id", "model_id", "model_revision", "tokenizer_revision",
    "device", "use_cache", "batch_size", "max_new_tokens", "do_sample",
    "enable_thinking", "seed", "prompts_sha256", "source_id", "source_version",
    "warmup_runs", "repeat_runs", "repeat_unit", "timing_boundary", "truncation",
    "torch_threads", "rss_sampling_interval_ms", "capture_events", "expected_samples",
)


def compare_reference(config, header, records_sha256):
    """Return mismatches instead of changing/freezing the candidate configuration.

    Caller must validate the reference JSONL and verify candidate input bytes.
    Matching configuration alone cannot establish unchanged runtime or hardware
    conditions. Those remain execution-time prerequisites.
    """
    issues = []
    baseline = header.get("config", {})
    for key, value in (("phase", "M2"), ("experiment_id", "E01"),
                       ("experiment_variable", "weight_quantization")):
        if config.get(key) != value:
            issues.append(f"candidate {key} must be {value}")
    try:
        expected = expected_quantization(config.get("precision"))
        if config.get("expected_quantization") != expected:
            issues.append("candidate quantization profile differs from supported loader")
    except ValueError as exc:
        issues.append(str(exc))
    for key, value in (("phase", "M1"), ("experiment_id", "E00"), ("precision", "fp16")):
        if baseline.get(key) != value:
            issues.append(f"reference {key} must be {value}")
    if header.get("synthetic") is not False:
        issues.append("reference must be a real model run")
    for key, actual in (("baseline_run_id", header.get("run_id")),
                        ("baseline_code_commit", baseline.get("code_commit")),
                        ("baseline_records_sha256", records_sha256)):
        if not config.get(key) or config[key] != actual:
            issues.append(f"{key} mismatch")
    for key in MATCH_FIELDS:
        if key not in config or key not in baseline or config[key] != baseline[key]:
            issues.append(f"{key} mismatch or missing")
    for key in ("event_mode", "scoring", "quality_protocol", "quality_smoke"):
        if config.get(key) != baseline.get(key):
            issues.append(f"{key} mismatch")
    if config.get("purpose") not in ("quality", "performance"):
        issues.append("expected performance or quality candidate")
    return issues
