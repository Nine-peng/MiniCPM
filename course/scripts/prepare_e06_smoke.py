"""Derive one fixed smoke pair from A's frozen full configurations."""
import argparse
import json
from pathlib import Path

from course.src.measurement.contract import digest, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("performance", type=Path)
    parser.add_argument("quality", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    snapshots = []
    for purpose, template, indices in (
        ("performance", args.performance, (0, 10, 95)),
        ("quality", args.quality, (0, 130, 260, 390)),
    ):
        cfg, _, prompts = read_config(template)
        if (cfg["phase"], cfg["experiment_id"], cfg["purpose"], cfg["run_scope"]) != ("M3", "E06", purpose, "formal"):
            parser.error(f"Expected formal E06 {purpose} configuration")
        selected = [prompts[i] for i in indices]
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected).encode()
        cfg.update(run_scope="smoke", expected_samples=len(selected), warmup_runs=0,
                   repeat_runs=1, prompts_path=f"{purpose}.inputs.jsonl", prompts_sha256=digest(raw))
        snapshots.append((purpose, cfg, raw))
    args.output.mkdir(parents=True, exist_ok=False)
    for purpose, cfg, raw in snapshots:
        (args.output / f"{purpose}.inputs.jsonl").write_bytes(raw)
        (args.output / f"{purpose}.json").write_bytes((json.dumps(cfg, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
