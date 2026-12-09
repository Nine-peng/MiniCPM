import csv
import hashlib
import json
from pathlib import Path

from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import HfApi
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "course" / "benchmarks"
OUT.mkdir(parents=True, exist_ok=True)

MODEL = "openbmb/MiniCPM5-1B"
TOKENIZER_REV = "ac83f813ba7da263c51a9f3ec37c2072597e54af"

WIKI_ID = "Salesforce/wikitext"
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI_CONFIG = "wikitext-2-raw-v1"

CEVAL_ID = "ceval/ceval-exam"
CEVAL_REV = "85ae558"

PERF_COUNT = 96
QUALITY_PER_SUBJECT = 10
QUALITY_COUNT = 520
PERF_OUTPUT = 64
QUALITY_OUTPUT = 8


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def evenly_spaced(rows, count):
    if len(rows) < count:
        raise ValueError(
            f"候选数量不足：需要 {count}，实际 {len(rows)}"
        )
    n = len(rows)
    indices = [
        min(n - 1, int((i + 0.5) * n / count))
        for i in range(count)
    ]
    return [rows[i] for i in indices]


# def encode_chat(tokenizer, prompt):
#     result = tokenizer.apply_chat_template(
#         [{"role": "user", "content": prompt}],
#         tokenize=True,
#         add_generation_prompt=True,
#     )
#     ids = result["input_ids"] if isinstance(result, dict) else result
#     return len(ids)
def encode_chat(tokenizer, prompt):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = tokenizer(
        [rendered],
        padding=True,
        truncation=False,
        add_special_tokens=False,
    )
    return len(encoded["input_ids"][0])


def main():
    print("1. 加载固定版本 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        revision=TOKENIZER_REV,
        trust_remote_code=False,
    )

    if tokenizer.chat_template is None:
        raise RuntimeError("Tokenizer 缺少 Chat Template")

    print("2. 检查模型上下文容量...")
    model_config = AutoConfig.from_pretrained(
        MODEL,
        revision=TOKENIZER_REV,
        trust_remote_code=False,
    )
    config_dict = model_config.to_dict()

    context_limit = next(
        (
            config_dict[k]
            for k in (
                "max_position_embeddings",
                "max_sequence_length",
                "seq_length",
                "n_positions",
            )
            if isinstance(config_dict.get(k), int)
            and 0 < config_dict[k] < 10**9
        ),
        None,
    )

    if context_limit is None:
        raise RuntimeError(
            "无法从模型配置确认上下文容量，禁止猜测"
        )

    api = HfApi()
    wiki_sha = api.dataset_info(
        WIKI_ID, revision=WIKI_REV
    ).sha
    ceval_sha = api.dataset_info(
        CEVAL_ID, revision=CEVAL_REV
    ).sha

    print("WikiText revision:", wiki_sha)
    print("C-Eval revision:", ceval_sha)
    print("上下文容量:", context_limit)

    # --------------------------------------------------
    # A. WikiText-2 Raw 性能数据
    # --------------------------------------------------
    print("\n3. 下载 WikiText-2 Raw train split...")
    wiki = load_dataset(
        WIKI_ID,
        WIKI_CONFIG,
        split="train",
        revision=wiki_sha,
    )

    candidates = []
    for index, row in enumerate(wiki):
        text = row["text"].strip()

        # 排除空行、标题行和过短文本
        if (
            len(text) >= 200
            and not text.startswith("=")
        ):
            candidates.append((index, text))

    selected = evenly_spaced(candidates, PERF_COUNT)

    performance = []
    for index, text in selected:
        performance.append({
            "request_id": f"wikitext2-train-{index:05d}",
            "prompt": (
                "Continue the following passage naturally. "
                "Preserve its language and writing style.\n\n"
                + text
            ),
            "source_index": index,
            "max_new_tokens": PERF_OUTPUT,
        })

    # --------------------------------------------------
    # B. C-Eval 质量数据
    # --------------------------------------------------
    print("\n4. 下载 C-Eval 52 个学科的 test split...")
    subjects = sorted(
        get_dataset_config_names(
            CEVAL_ID,
            revision=ceval_sha,
        )
    )

    if len(subjects) != 52:
        raise RuntimeError(
            f"预期 52 个学科，实际 {len(subjects)}"
        )

    quality = []

    for subject in subjects:
        print("处理学科:", subject)

        ds = load_dataset(
            CEVAL_ID,
            name=subject,
            split="test",
            revision=ceval_sha,
        )

        rows = list(ds)
        chosen = evenly_spaced(rows, QUALITY_PER_SUBJECT)

        for row in chosen:
            answer = str(row["answer"]).strip().upper()

            if answer not in {"A", "B", "C", "D"}:
                raise ValueError(
                    f"{subject} 存在无效参考答案: {answer}"
                )

            question = str(row["question"]).strip()

            options = "\n".join(
                f"{letter}. {str(row[letter]).strip()}"
                for letter in "ABCD"
            )

            prompt = (
                "请回答下面的单项选择题。"
                "只输出一个选项字母（A、B、C 或 D），"
                "不要输出解释。\n\n"
                f"题目：{question}\n"
                f"{options}\n"
                "答案："
            )

            quality.append({
                "request_id": f"ceval-{subject}-{row['id']}",
                "prompt": prompt,
                "reference_answer": answer,
                "subject": subject,
                "source_id": row["id"],
                "max_new_tokens": QUALITY_OUTPUT,
            })

    if len(quality) != QUALITY_COUNT:
        raise RuntimeError(
            f"C-Eval 数量错误：{len(quality)}"
        )

    # --------------------------------------------------
    # C. 唯一性与输入长度检查
    # --------------------------------------------------
    for name, rows in (
        ("performance", performance),
        ("quality", quality),
    ):
        ids = [r["request_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name} 存在重复 ID")

    lengths = []

    for name, rows, output_limit in (
        ("performance", performance, PERF_OUTPUT),
        ("quality", quality, QUALITY_OUTPUT),
    ):
        for row in rows:
            input_tokens = encode_chat(
                tokenizer, row["prompt"]
            )
            total = input_tokens + output_limit

            if total > context_limit:
                raise ValueError(
                    f"{row['request_id']} 超出上下文容量: "
                    f"{total}>{context_limit}"
                )

            lengths.append({
                "dataset": name,
                "request_id": row["request_id"],
                "input_tokens": input_tokens,
                "max_new_tokens": output_limit,
                "reserved_total_tokens": total,
                "context_limit": context_limit,
            })

    # 移除逐条记录中的 max_new_tokens。
    # 输出上限统一由实验配置控制。
    for row in performance + quality:
        row.pop("max_new_tokens", None)

    # --------------------------------------------------
    # D. 写入固定文件
    # --------------------------------------------------
    print("\n5. 写入数据文件...")

    perf_path = OUT / "wikitext2_performance.jsonl"
    quality_path = OUT / "ceval_quality.jsonl"
    length_path = OUT / "token_lengths.csv"

    write_jsonl(perf_path, performance)
    write_jsonl(quality_path, quality)

    with length_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(lengths[0].keys())
        )
        writer.writeheader()
        writer.writerows(lengths)

    # --------------------------------------------------
    # E. 生成数据清单及 SHA256
    # --------------------------------------------------
    manifest = {
        "phase": "M1",
        "status": "constructed_pending_A_freeze",
        "tokenizer": {
            "model_id": MODEL,
            "revision": TOKENIZER_REV,
            "chat_template": True,
        },
        "context_limit": context_limit,
        "performance": {
            "source": WIKI_ID,
            "revision": wiki_sha,
            "config": WIKI_CONFIG,
            "split": "train",
            "license": "CC-BY-SA-3.0 / GFDL",
            "samples": PERF_COUNT,
            "selection": (
                "Filter non-empty natural text with length >=200 "
                "characters and exclude heading lines; "
                "select floor((i+0.5)*N/96) from ordered candidates."
            ),
            "max_new_tokens": PERF_OUTPUT,
        },
        "quality": {
            "source": CEVAL_ID,
            "revision": ceval_sha,
            "split": "test",
            "license": "CC-BY-NC-SA-4.0",
            "subjects": subjects,
            "samples": QUALITY_COUNT,
            "per_subject": QUALITY_PER_SUBJECT,
            "selection": (
                "For each alphabetically sorted subject, select "
                "floor((i+0.5)*N/10), i=0..9."
            ),
            "scoring": "ceval_option_accuracy",
            "max_new_tokens": QUALITY_OUTPUT,
        },
        "preprocessing": (
            "UTF-8 JSONL; MiniCPM chat template; "
            "add_generation_prompt=True; no truncation."
        ),
        "files": {},
    }

    for path in (perf_path, quality_path, length_path):
        manifest["files"][path.name] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }

    manifest_path = OUT / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== 构建成功 ==========")
    print("WikiText:", len(performance))
    print("C-Eval:", len(quality))
    print("Token length records:", len(lengths))
    print("上下文容量:", context_limit)
    print("输出目录:", OUT)
    print("Manifest SHA256:", sha256(manifest_path))


if __name__ == "__main__":
    main()
