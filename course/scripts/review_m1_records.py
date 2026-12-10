"""Review existing M1 JSONL without loading a model or executing CUDA."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from course.src.measurement.records import summarize, validate
from course.src.measurement.scoring import OPTION_PROTOCOL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument("--require-quality-smoke", action="store_true")
    args = parser.parse_args()
    failed = False
    for path in args.records:
        try:
            header, rows = validate(path)
            report = summarize(path)
            cfg = header["config"]
            official = [row for row in rows if row["purpose"] != "warmup"]
            callbacks = [row.get("b_token_diagnostics") or {} for row in official]
            invalid = sum(row.get("prediction_valid") is False for row in official)
            capped = sum(row.get("finish_reason") == "max_new_tokens"
                         or row.get("generated_tokens") == cfg.get("max_new_tokens")
                         for row in official)
            quality = report["quality"]
            if quality is not None:
                quality["valid_wrong"] = (
                    quality["incorrect"] - quality["invalid_outputs"] - quality["failures"]
                )
            summary = dict(
                path=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                synthetic=header["synthetic"],
                quality_protocol=cfg.get("quality_protocol"),
                quality_smoke=cfg.get("quality_smoke", False),
                finish_reasons=Counter(str(r.get("finish_reason")) for r in official),
                capped_requests=capped,
                rounds=report["rounds"],
                quality=quality,
                callbacks=sum(bool(d.get("token_events")) for d in callbacks),
                ttft_ms=None,
                decode_tokens_per_s=None,
                request_latency_ms=None,
                cuda_event_elapsed_ms=None,
                limits={
                    "call_wall_ms": "Steady clock around synchronized B call, including encoding inside B.",
                    "batch_tokens_per_s": "Generated tokens divided by summed synchronized B call times; round requires all calls to succeed.",
                    "peak_rss_mib": "Process RSS sampled periodically; short peaks can be missed.",
                    "peak_cuda_memory": "PyTorch allocator high-water marks, including baseline allocations.",
                    "token_events": "Inspect recorded event_source and boundary: current B CUDA events are after token append; CPU fallbacks are unsynchronized. Diagnostic only until metric contract is accepted.",
                    "cuda_event_elapsed_ms": "Requires matched start/end events, stream and synchronization evidence. No inference from host callbacks.",
                },
            )
            if args.require_quality_smoke:
                constrained = cfg.get("quality_protocol") == OPTION_PROTOCOL
                option_ids = header.get("option_token_ids", [])
                budget_ok = (
                    len(option_ids) == len(set(option_ids)) == 4
                    and all(row.get("generated_tokens") == 1 for row in official)
                    if constrained else capped == 0
                )
                summary["smoke_passed"] = (
                    not header["synthetic"]
                    and cfg.get("quality_smoke") is True
                    and len(official) == 4 and invalid == 0 and budget_ok
                    and all(row["status"] == "ok" and row.get("prediction_valid") is True
                            for row in official)
                )
                failed |= not summary["smoke_passed"]
        except (ValueError, OSError, KeyError, TypeError) as exc:
            summary = {"path": str(path), "error": str(exc)}
            failed = True
        print(json.dumps(summary, ensure_ascii=True, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
