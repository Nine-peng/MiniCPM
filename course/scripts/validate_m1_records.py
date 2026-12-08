"""Validate one complete M1 JSONL run."""
import argparse
from pathlib import Path

from course.src.measurement.records import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        header, rows = validate(args.records)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"{header['run_id']}: {len(rows)} request rows; synthetic={header['synthetic']}")


if __name__ == "__main__":
    main()
