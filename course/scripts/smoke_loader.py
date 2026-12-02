"""Run one FP16 generation per smoke prompt; no performance benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import traceback
from datetime import datetime, timezone, timedelta

import torch

from course.src.model_loader import load_model


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_output(*args):
    return subprocess.check_output(
        ["git", *args],
        text=True,
        encoding="utf-8",
    ).strip()


def write_record(output_file, record):
    output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    output_file.flush()


def generate_one(model, tokenizer, request, config):
    messages = [
        {"role": "user", "content": request["prompt"]}
    ]

    # 模板负责添加模型要求的对话格式。
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=config["enable_thinking"],
        return_dict=True,
        return_tensors="pt",
    ).to(config["device"])

    input_tokens = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config["max_new_tokens"],
            do_sample=config["do_sample"],
            use_cache=config["use_cache"],
        )

    torch.cuda.synchronize()

    # generate 返回“输入 + 新生成内容”，只截取新生成部分。
    new_tokens = outputs[0, input_tokens:]

    text = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
    )

    if new_tokens.numel() == 0 or not text.strip():
        raise RuntimeError("The model produced an empty answer.")

    return {
        "request_id": request["id"],
        "prompt": request["prompt"],
        "input_tokens": input_tokens,
        "generated_tokens": new_tokens.numel(),
        "generated_token_ids": new_tokens.tolist(),
        "output_text": text,
        "status": "passed",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config_path = Path(args.config)
    output_path = Path(args.output)

    config = json.loads(config_path.read_text(encoding="utf-8-sig"))

    if config["batch_size"] != 1:
        raise ValueError("This script supports batch_size=1 only.")

    prompts_path = Path(config["prompts_path"])
    requests = [
        json.loads(line)
        for line in prompts_path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    request_ids = [request["id"] for request in requests]
    if len(request_ids) != len(set(request_ids)):
        raise ValueError("Duplicate request IDs.")

    if len(requests) != 3:
        raise ValueError("Expected the three existing M0 smoke prompts.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 使用 x 模式，防止覆盖已有实验记录。
    with output_path.open("x", encoding="utf-8") as output_file:
        run_info = {
            "record_type": "run",
            "timestamp": datetime.now(
                timezone(timedelta(hours=8))
            ).isoformat(),
            "config": config,
            "config_sha256": sha256(config_path),
            "prompts_sha256": sha256(prompts_path),
            "core_commit": git_output("rev-parse", "HEAD"),
            "core_worktree_status": git_output("status", "--short"),
            "script_sha256": sha256(__file__),
            "loader_sha256": sha256("course/src/model_loader.py"),
        }
        write_record(output_file, run_info)

        torch.manual_seed(config["seed"])

        print("Loading model...", flush=True)

        try:
            model, tokenizer, metadata = load_model(config)
        except Exception:
            error = traceback.format_exc()
            write_record(
                output_file,
                {
                    "record_type": "load",
                    "status": "failed",
                    "error": error,
                },
            )
            print(error, flush=True)
            return 1

        write_record(
            output_file,
            {
                "record_type": "load",
                "status": "passed",
                "metadata": metadata,
            },
        )

        failed = False

        for request in requests:
            try:
                result = generate_one(
                    model, tokenizer, request, config
                )
            except Exception:
                failed = True
                result = {
                    "request_id": request["id"],
                    "prompt": request["prompt"],
                    "status": "failed",
                    "error": traceback.format_exc(),
                }

            result["record_type"] = "generation"
            write_record(output_file, result)
            print(json.dumps(result, ensure_ascii=False), flush=True)

            # CUDA 出错后继续使用同一进程可能不可靠，首次失败即停止。
            if failed:
                break

        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())