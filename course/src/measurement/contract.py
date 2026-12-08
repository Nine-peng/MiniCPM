"""M1 input contract. All dataset paths are relative to the config file."""
import hashlib
import json
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(data):
    return [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]


def read_config(path):
    raw = path.read_bytes()
    cfg = json.loads(raw.decode("utf-8-sig"))
    require(isinstance(cfg, dict), "Expected a JSON object")
    purpose = cfg.get("purpose")
    require(purpose in ("validation", "performance", "quality"), "Invalid purpose")
    require(cfg.get("status") == ("ready" if purpose == "validation" else "frozen")
            and not cfg.get("pending_agreement"), "Draft or unapproved configuration")
    expected = dict(phase="M1", experiment_id="E00", precision="fp16", use_cache=True,
                    batch_size=1, do_sample=False, enable_thinking=False,
                    truncation="none", repeat_unit="full_dataset",
                    timing_boundary="synchronized_b_call")
    for key, value in expected.items():
        require(type(cfg.get(key)) is type(value) and cfg[key] == value, f"Expected {key}={value}")
    for key in ("machine_id", "model_id", "device", "prompts_path", "source_id",
                "source_version", "license", "preprocessing", "environment_notes"):
        require(isinstance(cfg.get(key), str) and cfg[key].strip(), f"Missing {key}")
    require(re.fullmatch(r"cuda:[0-9]+", cfg["device"]), "E00 requires an explicit CUDA device")
    for key in ("code_commit", "model_revision", "tokenizer_revision"):
        require(isinstance(cfg.get(key), str) and re.fullmatch(r"[0-9a-f]{40}", cfg[key]),
                f"{key} must be a full SHA")
    for key, minimum in (("warmup_runs", 2 if purpose == "performance" else 0),
                         ("repeat_runs", 5 if purpose == "performance" else 1),
                         ("seed", 0), ("max_new_tokens", 1), ("torch_threads", 1),
                         ("rss_sampling_interval_ms", 1)):
        require(type(cfg.get(key)) is int and cfg[key] >= minimum, f"Invalid {key}")
    if purpose == "quality":
        require(cfg.get("scoring") == "strip_exact_match", "Unsupported scoring")
    inputs = (path.parent / cfg["prompts_path"]).read_bytes()
    require(digest(inputs) == cfg.get("prompts_sha256"), "Input SHA256 mismatch")
    prompts = read_jsonl(inputs)
    require(prompts, "Empty input dataset")
    seen = set()
    for item in prompts:
        require(isinstance(item, dict), "Expected a prompt object")
        if "request_id" not in item and "id" in item:
            item["request_id"] = item["id"]
        require("max_new_tokens" not in item, "Set max_new_tokens only in the config")
        for key in ("request_id", "prompt") + (("answer",) if purpose == "quality" else ()):
            require(isinstance(item.get(key), str) and item[key].strip(), f"Invalid {key}")
        require(item["request_id"] not in seen, "Duplicate request_id")
        seen.add(item["request_id"])
    return cfg, digest(raw), prompts
