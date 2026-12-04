
import copy
from validate_records import check_record


# 构造独立的真实失败记录测试数据
# 注意：以下均为虚构的单元测试数据，不是真实实验记录。

base_record = {
    "run_id": "UNIT-FAILED-001",
    "data_kind": "real",
    "phase": "M0",
    "machine_id": "local-laptop-unit-test",
    "core_commit": "a" * 40,

    "model": {
        "id": "openbmb/MiniCPM5-1B",
        "revision": "revision-for-unit-test",
        "tokenizer_revision": "tokenizer-unit-test"
    },

    "backend": {
        "name": "Transformers+PyTorch",
        "version": "1.0-test"
    },

    "config": {
        "precision": "fp16",
        "cache_enabled": True,
        "batch_size": 1,
        "max_new_tokens": 32,
        "do_sample": False
    },

    "workload": {
        "source_id": "prompts.smoke.jsonl",
        "request_ids": ["smoke-001"]
    },

    "command": "python run_smoke.py --precision fp16",
    "working_directory": "MiniCPM/course",

    "result": {
        "status": "failed",
        "error": "模拟模型加载失败，仅用于单元测试",
        "input_tokens": None,
        "output_tokens": None,
        "log_path": "test/failed.log"
    }
}


print("========== 真实失败记录校验测试 ==========")


# 测试一：失败记录允许 token 数为 null
errors = check_record(copy.deepcopy(base_record), 1)

if not errors:
    print("✅ 失败记录允许 token 数为 null")
else:
    print("❌ 测试失败：", errors)


# 测试二：检查是否能够识别缺少 error
record2 = copy.deepcopy(base_record)
del record2["result"]["error"]

errors2 = check_record(record2, 2)

if any("error" in e for e in errors2):
    print("✅ 能够识别缺少 error")
else:
    print("❌ 未识别缺少 error")


# 测试三：检查是否能够识别缺少 log_path
record3 = copy.deepcopy(base_record)
del record3["result"]["log_path"]

errors3 = check_record(record3, 3)

if any("log_path" in e for e in errors3):
    print("✅ 能够识别缺少 log_path")
else:
    print("❌ 未识别缺少 log_path")


# 测试四：检查是否能够识别不完整的 Git commit
record4 = copy.deepcopy(base_record)
record4["core_commit"] = "abc123"

errors4 = check_record(record4, 4)

if any("core_commit" in e for e in errors4):
    print("✅ 能够识别不完整的 Git commit")
else:
    print("❌ 未识别不完整的 Git commit")


print("========== 测试结束 ==========")
