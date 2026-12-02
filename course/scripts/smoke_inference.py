"""M0-B 冒烟检查：三种精度 × 缓存开关 × batch=1/2。

执行前提：
  - 由 A 的 model_loader 提供 model/tokenizer（core 仓库 course/src/model_loader.py）
  - 输入为 core 仓库 course/benchmarks/prompts.smoke.jsonl 三条短输入
  - 生成上限 32 tokens、确定性生成、非思考模式

本机（无 CUDA）不能执行，只在代码层面检查；实际运行由 A 在 local-laptop-01 上完成，
日志记录实现人 = 童晓涵，执行人 = 彭丽诚。

用法：
    python -m course.scripts.smoke_inference --out logs/m0-b-smoke.jsonl
    python -m course.scripts.smoke_inference --precision fp16 --cache on --batch 1
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import subprocess
import hashlib
from pathlib import Path

from course.src.inference import Request, run_inference


def load_smoke_prompts(path: Path) -> list[Request]:
    reqs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        reqs.append(Request(item["id"], item["prompt"]))
    return reqs


def get_loader(spec: str):
    """spec 形如 course.src.model_loader:load_model，默认取同名字段。"""
    module_name, _, func_name = spec.partition(":")
    module = importlib.import_module(module_name)
    return getattr(module, func_name or "load_model")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M0-B cache/batch smoke check")
    parser.add_argument("--prompts", default="course/benchmarks/prompts.smoke.jsonl")
    parser.add_argument("--loader", default="course.src.model_loader:load_model")
    parser.add_argument("--config", default="course/configs/m0-fp16.json")
    parser.add_argument("--precisions", default="fp16,int8,nf4")
    parser.add_argument("--cache", default="on,off")
    parser.add_argument("--batch", default="1,2")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--out", default="logs/m0-b-smoke.jsonl")
    parser.add_argument("--single", action="store_true", help="只跑一个组合，需同时给 --precision/--cache/--batch")
    parser.add_argument("--precision")
    parser.add_argument("--batch-size", type=int, dest="batch_size")
    parser.add_argument("--cache-flag", dest="cache_flag")
    args = parser.parse_args(argv)

    prompts = load_smoke_prompts(Path(args.prompts))
    if len(prompts) < 2:
        print("冒烟输入不足两条，batch=2 无法检查", file=sys.stderr)
        return 2

    if args.single:
        if not (args.precision and args.cache_flag and args.batch_size):
            print("--single 需要 --precision/--cache-flag/--batch-size", file=sys.stderr)
            return 2
        combos = [(args.precision, args.cache_flag, args.batch_size)]
    else:
        combos = [
            (p, c, int(b))
            for p in args.precisions.split(",")
            for c in args.cache.split(",")
            for b in args.batch.split(",")
        ]

    load_model = get_loader(args.loader)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite or append to existing evidence: {out_path}")
    base_config = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    worktree = subprocess.check_output(["git", "status", "--short"], text=True).strip()
    print(f"core_commit={commit}\nworktree={worktree!r}\nargv={sys.argv!r}")
    loaded_precision = None

    rows = []
    for precision, cache, batch in combos:
        # 缓存关闭 + batch=2 不在 M0 范围（m0-tasks 明确不要求），跳过并记录
        if cache == "off" and batch == 2:
            print(f"skip  precision={precision} cache=off batch=2 (M0 不要求)")
            continue
        if precision != loaded_precision:
            if loaded_precision is not None:
                del model, tokenizer
                import gc
                import torch
                gc.collect()
                torch.cuda.empty_cache()
            model_config = {**base_config, "precision": precision}
            model, tokenizer, meta = load_model(model_config)
            loaded_precision = precision
        reqs = prompts if batch == 1 else prompts[:2]
        payload = run_inference(
            model,
            tokenizer,
            reqs,
            config={"max_new_tokens": args.max_new_tokens, "precision": precision,
                    "use_chat_template": True},
            cache_enabled=(cache == "on"),
            batch_size=batch,
        )
        ok = (all(r.status == "ok" for r in payload["results"])
              and not payload["warnings"]
              and [r.request_id for r in payload["results"]] == [r.request_id for r in reqs])
        if batch == 2:
            ok = ok and any(x["padding_tokens"] > 0 for x in payload["batch_checks"])
        row = {
            "phase": "M0", "purpose": "smoke", "machine_id": "local-laptop-01",
            "implemented_by": "B 童晓涵", "executed_by": "A 彭丽诚",
            "adapted_by": "A (Codex assisted)", "core_commit": commit,
            "worktree_status": worktree, "model_config": model_config,
            "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
            "generation_config": payload["config"],
            "batch_checks": payload["batch_checks"],
            "precision": precision,
            "cache": cache,
            "batch": batch,
            "all_ok": ok,
            "warnings": payload["warnings"],
            "meta": meta if isinstance(meta, (dict, str)) else str(meta),
            "results": [r.__dict__ for r in payload["results"]],
        }
        rows.append(row)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{'OK ' if ok else 'FAIL'} precision={precision:<5} cache={cache:<3} batch={batch}")
        for r in payload["results"]:
            print(
                f"     {r.request_id}: status={r.status} tokens={r.generated_tokens} "
                f"finish={r.finish_reason} text={r.text[:40]!r}"
            )
        if payload["warnings"]:
            for w in payload["warnings"]:
                print(f"     warning: {w}")

    failed = [r for r in rows if not r["all_ok"]]
    print(f"\n{len(rows) - len(failed)}/{len(rows)} 组通过；结果写入 {out_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
