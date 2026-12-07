"""Summarize one validated M1 run as JSON on stdout."""
import argparse
import json
from pathlib import Path

from course.src.measurement.records import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.records), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
