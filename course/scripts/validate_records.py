
"""
M0 实验记录校验程序

功能：
1. 检查 JSONL 格式。
2. 检查实验必要字段。
3. 检查 FP16、INT8、NF4 精度。
4. 检查 M0 允许的 cache 和 batch 组合。
5. 检查真实实验的 Git commit 和 machine_id。
6. 检查真实实验的命令、工作目录和日志。
7. 检查失败记录是否保留错误信息。
8. 失败记录允许尚未获得的 token 数为 null。
9. 区分 synthetic 模拟数据和真实运行记录。
10. 支持检查真实日志文件是否存在。

仅使用 Python 标准库。
"""

import json
import re
import sys
from pathlib import Path


# ==================================================
# 一、基本配置
# ==================================================

ALLOWED_PRECISIONS = {"fp16", "int8", "nf4"}

# M0 只允许三种组合
ALLOWED_CONFIGS = {
    (True, 1),     # cache 开，batch=1
    (False, 1),    # cache 关，batch=1
    (True, 2),     # cache 开，batch=2
}

ALLOWED_STATUSES = {"success", "failed", "synthetic"}

REQUIRED_FIELDS = [
    "run_id",
    "data_kind",
    "phase",
    "machine_id",
    "core_commit",
    "model",
    "backend",
    "config",
    "workload",
    "result",
]

PLACEHOLDERS = {
    "",
    "待填",
    "待核验",
    "待验证",
    "unknown",
    "none",
    "null",
    "undefined",
}


# ==================================================
# 二、基础检查函数
# ==================================================

def is_nonempty_string(value):
    """检查是否为非空字符串。"""
    return isinstance(value, str) and bool(value.strip())


def is_real_machine_id(value):
    """真实机器编号不能是空值或明显的模拟编号。"""

    if not is_nonempty_string(value):
        return False

    normalized = value.strip().lower()

    if normalized in PLACEHOLDERS:
        return False

    if normalized.startswith("synthetic"):
        return False

    if normalized.startswith("test-machine"):
        return False

    return True


def is_full_commit(value):
    """检查是否为完整的 40 位 Git SHA-1。"""

    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-fA-F]{40}", value) is not None
    )


def contains_synthetic_marker(record):
    """检查记录中是否存在明显的 synthetic 模拟标记。"""

    values = [
        record.get("run_id"),
        record.get("machine_id"),
        record.get("core_commit"),
    ]

    model = record.get("model")
    backend = record.get("backend")

    if isinstance(model, dict):
        values.extend([
            model.get("revision"),
            model.get("tokenizer_revision"),
        ])

    if isinstance(backend, dict):
        values.append(backend.get("version"))

    for value in values:
        if isinstance(value, str):
            if "synthetic" in value.lower():
                return True

    return False


# ==================================================
# 三、单条记录检查
# ==================================================

def check_record(record, line_number):
    """检查一条实验记录，返回错误列表。"""

    errors = []
    prefix = f"第 {line_number} 行"

    if not isinstance(record, dict):
        return [f"{prefix}：记录必须是 JSON 对象"]

    # 1. 检查必要字段
    for field in REQUIRED_FIELDS:
        if field not in record or record[field] in (None, ""):
            errors.append(
                f"{prefix}：缺少必要字段 {field}"
            )

    if errors:
        return errors

    data_kind = record["data_kind"]

    if data_kind not in {"synthetic", "real"}:
        errors.append(
            f"{prefix}：data_kind 必须为 synthetic 或 real"
        )
        return errors

    if record["phase"] != "M0":
        errors.append(
            f"{prefix}：phase 必须为 M0"
        )

    # 2. 检查真实数据来源
    if data_kind == "real":

        if not is_real_machine_id(record["machine_id"]):
            errors.append(
                f"{prefix}：真实记录必须填写有效 machine_id"
            )

        if not is_full_commit(record["core_commit"]):
            errors.append(
                f"{prefix}：真实记录 core_commit 必须是完整的 40 位 Git SHA"
            )

        # 检查真实运行命令
        if not is_nonempty_string(record.get("command")):
            errors.append(
                f"{prefix}：真实记录缺少有效 command"
            )

        # 检查真实工作目录
        if not is_nonempty_string(record.get("working_directory")):
            errors.append(
                f"{prefix}：真实记录缺少有效 working_directory"
            )

        # 检查明显的 synthetic 标记
        if contains_synthetic_marker(record):
            errors.append(
                f"{prefix}：真实记录包含 synthetic 模拟标记"
            )

    # 3. 检查模型信息
    model = record["model"]

    if not isinstance(model, dict):
        errors.append(
            f"{prefix}：model 必须是对象"
        )
    else:
        for field in (
            "id",
            "revision",
            "tokenizer_revision",
        ):
            if not is_nonempty_string(model.get(field)):
                errors.append(
                    f"{prefix}：model 缺少有效字段 {field}"
                )

    # 4. 检查后端信息
    backend = record["backend"]

    if not isinstance(backend, dict):
        errors.append(
            f"{prefix}：backend 必须是对象"
        )
    else:
        for field in ("name", "version"):
            if not is_nonempty_string(backend.get(field)):
                errors.append(
                    f"{prefix}：backend 缺少有效字段 {field}"
                )

    # 5. 检查实验配置
    config = record["config"]
    valid_batch_size = False

    if not isinstance(config, dict):
        errors.append(
            f"{prefix}：config 必须是对象"
        )
    else:
        precision = config.get("precision")

        if precision not in ALLOWED_PRECISIONS:
            errors.append(
                f"{prefix}：不支持的 precision：{precision}"
            )

        cache = config.get("cache_enabled")

        if not isinstance(cache, bool):
            errors.append(
                f"{prefix}：cache_enabled 必须是布尔值"
            )

        batch_size = config.get("batch_size")

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size not in {1, 2}
        ):
            errors.append(
                f"{prefix}：batch_size 只能为整数 1 或 2"
            )
        else:
            valid_batch_size = True

        # 检查 M0 允许的 cache / batch 组合
        if isinstance(cache, bool) and valid_batch_size:
            if (cache, batch_size) not in ALLOWED_CONFIGS:
                errors.append(
                    f"{prefix}：不允许的 M0 cache/batch 组合"
                )

        if config.get("max_new_tokens") != 32:
            errors.append(
                f"{prefix}：M0 max_new_tokens 必须为 32"
            )

        if config.get("do_sample") is not False:
            errors.append(
                f"{prefix}：M0 do_sample 必须为 false"
            )

    # 6. 检查输入来源
    workload = record["workload"]

    if not isinstance(workload, dict):
        errors.append(
            f"{prefix}：workload 必须是对象"
        )
    else:
        if not is_nonempty_string(workload.get("source_id")):
            errors.append(
                f"{prefix}：缺少有效 source_id"
            )

        request_ids = workload.get("request_ids")

        if not isinstance(request_ids, list) or not request_ids:
            errors.append(
                f"{prefix}：request_ids 必须是非空列表"
            )
        else:
            if not all(
                is_nonempty_string(item)
                for item in request_ids
            ):
                errors.append(
                    f"{prefix}：request_ids 不能包含空值"
                )

            if len(set(request_ids)) != len(request_ids):
                errors.append(
                    f"{prefix}：request_ids 不能重复"
                )

            if (
                isinstance(config, dict)
                and valid_batch_size
                and len(request_ids) != config["batch_size"]
            ):
                errors.append(
                    f"{prefix}：request_ids 数量必须与 batch_size 一致"
                )

    # 7. 检查结果
    result = record["result"]

    if not isinstance(result, dict):
        errors.append(
            f"{prefix}：result 必须是对象"
        )
        return errors

    status = result.get("status")

    if status not in ALLOWED_STATUSES:
        errors.append(
            f"{prefix}：无效的运行状态：{status}"
        )

    # synthetic 数据检查
    if data_kind == "synthetic":

        if status != "synthetic":
            errors.append(
                f"{prefix}：模拟数据必须标记为 synthetic"
            )

    # real 数据检查
    elif data_kind == "real":

        if status not in {"success", "failed"}:
            errors.append(
                f"{prefix}：真实数据状态必须为 success 或 failed"
            )

        # 必须保留日志路径
        if not is_nonempty_string(result.get("log_path")):
            errors.append(
                f"{prefix}：真实记录必须保留 log_path"
            )

        # 失败记录必须保留错误信息
        if status == "failed":
            if not is_nonempty_string(result.get("error")):
                errors.append(
                    f"{prefix}：失败记录必须保留 error"
                )

        # 检查 token 数量
        for field in ("input_tokens", "output_tokens"):

            value = result.get(field)

            # 失败时允许尚未获取的 token 数为 null
            if value is None and status == "failed":
                continue

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                errors.append(
                    f"{prefix}：{field} 必须是非负整数"
                    + (
                        "，或失败时填写 null"
                        if status == "failed"
                        else ""
                    )
                )

    return errors


# ==================================================
# 四、文件校验
# ==================================================

def validate_file(file_path, verify_logs=False):
    """
    读取 JSONL 文件并逐行检查。

    verify_logs=False:
        检查日志路径字段是否填写。

    verify_logs=True:
        进一步检查日志文件是否真实存在。
    """

    path = Path(file_path)

    if not path.exists():
        print(f"错误：文件不存在：{path}")
        return False

    total = 0
    failed = 0

    # 以 JSONL 所在目录作为相对日志路径的基准目录
    base_dir = path.parent.resolve()

    try:
        with path.open("r", encoding="utf-8-sig") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                total += 1

                try:
                    record = json.loads(line)

                except json.JSONDecodeError as exc:
                    failed += 1
                    print(
                        f"❌ 第 {line_number} 行：JSON 格式错误：{exc}"
                    )
                    continue

                try:
                    errors = check_record(record, line_number)

                    # 可选：检查日志文件实际存在
                    if (
                        verify_logs
                        and isinstance(record, dict)
                        and record.get("data_kind") == "real"
                        and isinstance(record.get("result"), dict)
                    ):
                        log_path = record["result"].get("log_path")

                        if is_nonempty_string(log_path):

                            log_file = Path(log_path)

                            if not log_file.is_absolute():
                                log_file = base_dir / log_file

                            if not log_file.is_file():
                                errors.append(
                                    f"第 {line_number} 行："
                                    f"日志文件不存在：{log_path}"
                                )

                except (TypeError, ValueError, KeyError) as exc:
                    failed += 1
                    print(
                        f"❌ 第 {line_number} 行：数据结构异常：{exc}"
                    )
                    continue

                if errors:
                    failed += 1

                    for error in errors:
                        print("❌ " + error)

                else:
                    print(
                        f"✅ 第 {line_number} 行检查通过"
                    )

    except OSError as exc:
        print(f"文件读取失败：{exc}")
        return False

    print("\n========== 校验汇总 ==========")
    print(f"记录总数：{total}")
    print(f"检查失败：{failed}")
    print(f"检查通过：{total - failed}")

    if total == 0:
        print("错误：文件中没有有效记录")
        return False

    if failed == 0:
        print("结果：全部记录通过字段校验")
        return True

    print("结果：存在不符合要求的记录")
    return False


# ==================================================
# 五、程序入口
# ==================================================

if __name__ == "__main__":

    if len(sys.argv) not in {2, 3}:
        print(
            "用法：\n"
            "python validate_records.py 实验记录文件.jsonl\n"
            "python validate_records.py 实验记录文件.jsonl --verify-logs"
        )
        sys.exit(2)

    verify_logs = (
        len(sys.argv) == 3
        and sys.argv[2] == "--verify-logs"
    )

    if len(sys.argv) == 3 and not verify_logs:
        print("错误：不支持的参数")
        sys.exit(2)

    success = validate_file(
        sys.argv[1],
        verify_logs=verify_logs
    )

    sys.exit(0 if success else 1)
