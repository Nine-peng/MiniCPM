# M2 measurement handoff

Apply this change to A's integrated measurement sources (compared with 5e8ccc5).
For E04/E05 integrate B's planner and inference batch API (2102248 or the reviewed
successor). Keep the v3 option constraint in the merged generation path. A's
E01 templates are consumed directly. The E02/E04/E05 templates here are drafts.
Freeze a new snapshot per run, with status frozen, pending_agreement empty,
actual code_commit, operator and power/load conditions in environment_notes,
matching input SHA and baseline_run_id, baseline_code_commit, baseline_records_sha256.
Resolve prompts_path relative to the snapshot. Verify the input bytes after checkout.
For E05 use a matching E04 original-order batch=2 baseline including preparation.

| ID | experiment_variable | precision | cache | batch | order |
|---|---|---|---|---|---|
| E01 | weight_quantization | int8 or nf4 | true | 1 | original |
| E02 | use_cache | fp16 | false | 1 | original |
| E04 | batch_size | fp16 | true | 2 or 4 | original |
| E05 | order | fp16 | true | 2 | length |

C invokes B once per actual batch with a single nested list of request IDs for
multi-request configurations. B's batch_id is local to the call. Use purpose,
repeat and C's batch_id for aggregation. The original ID sequence is restored on
read. B's elapsed fields are diagnostic. Official call_wall_ms covers the host
call after pre-sync and through post-sync, including in-call tokenization.
Round call throughput uses total generated tokens over the sum of successful
synchronized calls in a complete round. Failure invalidates that round's speed.
The enclosing preparation timer includes request construction, template
processing, length measurement, stable planning and ID grouping once per round.
Do not add B's nested prepare_ms again. E05 comparison includes preparation on
both sides. File writing, validation, model load and sampler setup lie outside
these times. RSS is sampled. CUDA allocated and reserved are separate peaks.
Independent latency, TTFT and decode rate remain null.

E01 quality uses 520 fixed v3 options, one token, no warmup and one repeat.
Proposed for A's pre-run review only: at most 2 percentage points below 133/520
(at least 123 correct), zero invalid and zero failed. Compare all four option
frequencies against 487/14/14/5. A strong A bias limits interpretation even when
the threshold is met. Report every result regardless of sign or threshold.

Run from the integrated repository root. Use only the offline tests before approval.

```powershell
python -B -m unittest course.tests.test_m2_measurement course.tests.test_m1_measurement course.tests.test_ceval_scoring course.tests.test_quality_contract
python -B -m course.scripts.run_experiment $config --check-config
python -B -m course.scripts.run_experiment $config --output $newRecord
python -B -m course.scripts.summarize_m1_records $newRecord
python -B -m course.scripts.compare_m2 $baseline $newRecord
```

The legacy summary entry accepts M1 and M2. New output files use exclusive creation.
Retain config, raw inputs and output hashes, machine and dependency versions, exit
code, preparation evidence, implementation and execution identities. The comparison
prints a text chart and table. Confirm matching equipment and background conditions
before interpreting it. Changed output lengths can change apparent throughput.
