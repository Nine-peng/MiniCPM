"""M1 input contract for validation, performance and quality datasets."""

import hashlib
import json
import re
from pathlib import Path

from .scoring import OPTION_PROTOCOL, QUALITY_PROTOCOL

OPTIONS = {"A", "B", "C", "D"}
PURPOSES = {"validation", "performance", "quality"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(data):
    rows = []
    for line_number, line in enumerate(
        data.decode("utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSONL at line {line_number}: {exc}"
            ) from exc
    return rows


def read_config(path):
    path = Path(path)
    raw = path.read_bytes()

    try:
        cfg = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid configuration: {exc}") from exc

    require(isinstance(cfg, dict), "Expected a JSON object")

    purpose = cfg.get("purpose")
    require(purpose in PURPOSES, "Invalid purpose")

    expected_status = "ready" if purpose == "validation" else "frozen"
    require(
        cfg.get("status") == expected_status
        and not cfg.get("pending_agreement"),
        "Draft or unapproved configuration",
    )

    expected = dict(
        phase="M1",
        experiment_id="E00",
        precision="fp16",
        use_cache=True,
        batch_size=1,
        do_sample=False,
        enable_thinking=False,
        truncation="none",
        repeat_unit="full_dataset",
        timing_boundary="synchronized_b_call",
    )

    if cfg.get("phase") in ("M2", "M3"):
        from .m2 import check_variant
        check_variant(cfg)
        for key in ("phase", "experiment_id", "precision", "use_cache", "batch_size"):
            del expected[key]

    for key, value in expected.items():
        require(
            type(cfg.get(key)) is type(value) and cfg[key] == value,
            f"Expected {key}={value}",
        )

    for key in (
        "machine_id", "model_id", "device", "prompts_path",
        "source_id", "source_version", "license",
        "preprocessing", "environment_notes",
    ):
        require(
            isinstance(cfg.get(key), str) and cfg[key].strip(),
            f"Missing {key}",
        )

    require(
        re.fullmatch(r"cuda:[0-9]+", cfg["device"]) is not None,
        "Measurement requires an explicit CUDA device",
    )

    for key in ("code_commit", "model_revision", "tokenizer_revision"):
        require(
            isinstance(cfg.get(key), str)
            and re.fullmatch(r"[0-9a-f]{40}", cfg[key]) is not None,
            f"{key} must be a full SHA",
        )

    combo_smoke = cfg.get("phase") == "M3" and cfg.get("run_scope") == "smoke"
    for key, minimum in (
        ("warmup_runs", 2 if purpose == "performance" and not combo_smoke else 0),
        ("repeat_runs", 5 if purpose == "performance" and not combo_smoke else 1),
        ("seed", 0),
        ("max_new_tokens", 1),
        ("torch_threads", 1),
        ("rss_sampling_interval_ms", 1),
    ):
        require(
            type(cfg.get(key)) is int and cfg[key] >= minimum,
            f"Invalid {key}",
        )

    # Dataset-specific scoring contract.
    if purpose == "quality":
        require(
            cfg.get("scoring") == "ceval_option_accuracy",
            "Quality scoring must be ceval_option_accuracy",
        )
    else:
        require(
            cfg.get("scoring") in (None, ""),
            "Scoring is only supported for quality runs",
        )

    protocol = cfg.get("quality_protocol")
    smoke = cfg.get("quality_smoke", False)
    require(type(smoke) is bool, "Invalid quality_smoke")
    if protocol is not None or smoke:
        require(
            purpose == "quality" and protocol in (QUALITY_PROTOCOL, OPTION_PROTOCOL),
            "Invalid quality protocol",
        )
        expected_limit = 1 if protocol == OPTION_PROTOCOL else 256
        require(cfg["max_new_tokens"] == expected_limit, "Invalid quality output limit")
    if smoke:
        require(
            cfg.get("expected_samples") == 4
            and cfg["repeat_runs"] == 1 and cfg["warmup_runs"] == 0,
            "Quality smoke requires four questions, one repeat and no warmup",
        )

    # Read and verify the exact input bytes.
    input_path = (path.parent / cfg["prompts_path"]).resolve()
    require(input_path.is_file(), f"Input file does not exist: {input_path}")

    inputs = input_path.read_bytes()
    actual_hash = digest(inputs)

    require(
        actual_hash == cfg.get("prompts_sha256"),
        "Input SHA256 mismatch",
    )

    prompts = read_jsonl(inputs)
    require(prompts, "Empty input dataset")

    # Fixed sample counts for the approved M1 proposal.
    expected_counts = {
        "performance": 96,
        "quality": 4 if smoke else 520,
    }

    if cfg.get("phase") == "M3" and cfg.get("run_scope") == "smoke":
        expected_counts[purpose] = 3 if purpose == "performance" else 4

    if purpose in expected_counts:
        require(
            len(prompts) == expected_counts[purpose],
            f"{purpose} dataset must contain exactly "
            f"{expected_counts[purpose]} samples; got {len(prompts)}",
        )

    if "expected_samples" in cfg:
        require(
            type(cfg["expected_samples"]) is int
            and cfg["expected_samples"] == len(prompts),
            "expected_samples does not match actual dataset size",
        )

    seen = set()

    for index, item in enumerate(prompts, start=1):
        require(
            isinstance(item, dict),
            f"Expected a prompt object at row {index}",
        )

        if "request_id" not in item and "id" in item:
            item["request_id"] = item["id"]

        require(
            "max_new_tokens" not in item,
            "Set max_new_tokens only in the config",
        )

        for key in ("request_id", "prompt"):
            require(
                isinstance(item.get(key), str) and item[key].strip(),
                f"Invalid {key} at row {index}",
            )

        request_id = item["request_id"]

        require(
            request_id not in seen,
            f"Duplicate request_id: {request_id}",
        )
        seen.add(request_id)

        if purpose == "quality":
            require(
                "answer" not in item,
                f"Use reference_answer instead of answer at row {index}",
            )

            reference = item.get("reference_answer")

            require(
                isinstance(reference, str)
                and reference.strip().upper() in OPTIONS,
                f"Invalid reference_answer at row {index}: "
                "expected A, B, C or D",
            )

            item["reference_answer"] = reference.strip().upper()

    return cfg, digest(raw), prompts
