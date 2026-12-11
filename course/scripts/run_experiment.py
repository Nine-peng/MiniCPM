"""Run from the MiniCPM root with python -m course.scripts.run_experiment."""
import argparse
from pathlib import Path

from course.src.measurement.contract import read_config
from course.src.measurement.runner import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    try:
        if args.check_config:
            cfg, config_hash, prompts = read_config(args.config)
            print(f"{cfg['phase']}/{cfg['experiment_id']} {cfg['purpose']}: {len(prompts)} prompts, config SHA256={config_hash}")
            return 0
        if args.output is None:
            parser.error("--output is required for a run")
        return run(args.config, args.output)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
