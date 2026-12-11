"""Check E01 draft/reference compatibility offline. Never unlocks or runs a config."""
import argparse
import hashlib
import json
from pathlib import Path

from course.src.measurement.records import validate
from course.src.quantization.reference import compare_reference


def check(config_path, reference_path):
    config = json.loads(config_path.read_bytes())
    header, samples = validate(reference_path)
    digest = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    issues = compare_reference(config, header, digest)
    input_path = (config_path.parent / config["prompts_path"]).resolve()
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != config.get("prompts_sha256"):
        issues.append("candidate input bytes do not match recorded hash")
    if any(row["status"] != "ok" for row in samples):
        issues.append("reference contains failed requests; explicit analysis required")
    return dict(config_path=str(config_path), reference_path=str(reference_path),
                config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                baseline_run_id=header["run_id"], baseline_records_sha256=digest,
                configuration_matches_reference=not issues, issues=issues,
                candidate_status=config.get("status"),
                pending_agreement=config.get("pending_agreement", []),
                execution_authorized_by_this_check=False,
                remaining_checks=["C M2 runtime contract and actual loading evidence",
                                  "A review of changes to execution/timing/observation path",
                                  "Same runtime environment and comparable live machine conditions",
                                  "Freeze configuration and bind actual execution commit"],
                model_executed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = check(args.config, args.reference)
        text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
        print(text, end="")
        return int(bool(report["issues"]))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
