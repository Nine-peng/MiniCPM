"""Check A's E06 drafts against archived references without loading a model.

This reads already accepted records; it does not repeat their complete schema
validation or establish current machine conditions. C owns the M3 run contract.
"""
import argparse
import hashlib
import json
from pathlib import Path

from course.src.quantization.e06 import validate_e06_loading
from course.src.quantization.reference import MATCH_FIELDS


ROLES = {
    "performance_e00": ("M1", "E00", "fp16", 1),
    "performance_without_batching": ("M2", "E01", "nf4", 1),
    "performance_primary_without_quantization": ("M2", "E04", "fp16", 2),
    "quality_fp16_project_reference": ("M1", "E00", "fp16", 1),
    "quality_primary_without_batching": ("M2", "E01", "nf4", 1),
}


def check(docs_root, configs_dir):
    manifest = json.loads((configs_dir / "m3-e06.references.json").read_bytes())
    refs = manifest["references"]
    if set(refs) != set(ROLES):
        raise ValueError("Missing or unexpected reference role")
    configs = {purpose: json.loads((configs_dir / f"m3-e06-nf4-batch2.{purpose}.json").read_bytes())
               for purpose in ("performance", "quality")}
    results = []
    for role, shape in ROLES.items():
        ref = refs[role]
        data = (docs_root / ref["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != ref["records_sha256"]:
            raise ValueError(f"{role}: reference hash mismatch")
        header = json.loads(data.splitlines()[0])
        old = header["config"]
        if (header.get("synthetic") is not False or header.get("status") != "ok"
                or header["run_id"] != ref["run_id"] or old != ref["config"]
                or old["code_commit"] != ref["code_commit"]):
            raise ValueError(f"{role}: reference provenance mismatch")
        if tuple(old.get(k) for k in ("phase", "experiment_id", "precision", "batch_size")) != shape:
            raise ValueError(f"{role}: unexpected reference configuration")
        purpose = role.split("_")[0]
        cfg = configs[purpose]
        if old.get("purpose") != purpose:
            raise ValueError(f"{role}: reference purpose mismatch")
        fields = [k for k in MATCH_FIELDS if k != "batch_size"]
        fields += ["scoring", "quality_protocol", "quality_smoke", "event_mode"]
        issues = [k for k in fields if cfg.get(k) != old.get(k)]
        if cfg.get("order") != "original" or old.get("order", "original") != "original":
            issues.append("order")
        if "primary" in role:
            for name, ref_key in (("baseline_run_id", "run_id"),
                                  ("baseline_code_commit", "code_commit"),
                                  ("baseline_records_sha256", "records_sha256")):
                if cfg.get(name) != ref[ref_key]:
                    issues.append(name)
        if issues:
            raise ValueError(f"{role}: mismatched fields: {issues}")
        if old["precision"] == "nf4":
            # Historical evidence only; the runner must check its NEW model too.
            validate_e06_loading(cfg, header["metadata"])
        results.append(dict(role=role, run_id=ref["run_id"], records_sha256=ref["records_sha256"],
                            capture_events=cfg["capture_events"], configuration_matches=True))
    for purpose, cfg in configs.items():
        data = (configs_dir / cfg["prompts_path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != cfg["prompts_sha256"]:
            raise ValueError(f"{purpose}: candidate input hash mismatch")
    return dict(model_executed=False, runtime_contract_integrated=False,
                current_environment_verified=False,
                historical_loading_evidence_checked=True, comparisons=results,
                remaining=["C M3/E06 contract and runtime loader-gate integration",
                           "B combination-path handoff and A integration review",
                           "Actual environment and execution snapshot freeze",
                           "One new GPU combination validation, then formal runs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-root", required=True, type=Path)
    parser.add_argument("--configs-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = check(args.docs_root, args.configs_dir)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
