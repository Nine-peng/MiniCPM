"""Prepare an immutable M1 input/config bundle; does not load or run the model."""
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from course.src.measurement.contract import digest, read_config, require

REPO = Path(__file__).resolve().parents[2]


def code_revision():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()

    changes = git("status", "--porcelain", "--untracked-files=all", "--",
                  "course/src", "course/scripts", "course/requirements-m0.txt",
                  "course/requirements-m0-lock.txt")
    require(not changes, "Commit runtime code/dependency changes before preparing a run:\n" + changes)
    return git("rev-parse", "HEAD")


def prepare(template, destination, machine_id, environment_notes):
    require(machine_id.strip() and environment_notes.strip(), "Machine and execution conditions are required")
    # Reuse C's contract: never approve a draft or silently accept changed input.
    cfg, template_hash, _ = read_config(template)
    template_bytes = template.read_bytes()
    inputs = (template.parent / cfg["prompts_path"]).read_bytes()
    require(digest(template_bytes) == template_hash, "Template changed while preparing")
    require(digest(inputs) == cfg["prompts_sha256"], "Input changed while preparing")
    commit = code_revision()
    packages = {}
    for name in ("torch", "transformers", "accelerate", "bitsandbytes", "psutil"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    cfg = cfg | dict(code_commit=commit, prompts_path="inputs.jsonl",
                     machine_id=machine_id, environment_notes=environment_notes)
    # Existing directories are refused, including incomplete previous attempts.
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "template.source.json").write_bytes(template_bytes)
    (destination / "inputs.jsonl").write_bytes(inputs)
    config_path = destination / "config.json"
    config_path.write_bytes((json.dumps(cfg, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    _, config_hash, prompts = read_config(config_path)
    provenance = dict(
        phase="M1", preparation_only=True, model_executed=False,
        prepared_utc=datetime.now(timezone.utc).isoformat(), code_commit=commit,
        template_path=str(template.resolve()), template_sha256=template_hash,
        config_sha256=config_hash, prompts_sha256=digest(inputs), request_count=len(prompts),
        machine_id=machine_id, environment_notes=environment_notes,
        python_executable=sys.executable, python_version=platform.python_version(), packages=packages,
        runtime_worktree_clean=True,
        note="Package metadata is not an installation/GPU validation. If code, inputs or execution "
             "conditions change, prepare a new directory; do not edit this snapshot.",
    )
    (destination / "preparation.json").write_bytes(
        (json.dumps(provenance, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--machine-id", required=True)
    parser.add_argument("--environment-notes", required=True)
    args = parser.parse_args()
    try:
        report = prepare(args.template, args.output_dir, args.machine_id, args.environment_notes)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
