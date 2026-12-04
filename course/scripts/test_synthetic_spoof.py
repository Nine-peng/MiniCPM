import json
import copy
from pathlib import Path
from validate_records import check_record

path = Path("course/results/m0-records.synthetic.jsonl")

with path.open("r", encoding="utf-8-sig") as f:
    lines = [x.strip() for x in f if x.strip()]

record = copy.deepcopy(json.loads(lines[0]))

# 尝试将模拟记录伪装成真实记录
record["run_id"] = "REAL-FAKE-001"
record["data_kind"] = "real"
record["machine_id"] = "test-machine-01"
record["core_commit"] = "a" * 40

record["model"]["revision"] = "test-revision"
record["model"]["tokenizer_revision"] = "test-tokenizer"
record["backend"]["version"] = "5.0"

record["result"]["status"] = "failed"
record["result"]["error"] = "测试用失败信息"
record["result"]["input_tokens"] = None
record["result"]["output_tokens"] = None

errors = check_record(record, 1)

print("========== Synthetic 伪装测试 ==========")

if errors:
    print("✅ 校验器拒绝了这条伪装记录：")
    for error in errors:
        print(error)
else:
    print("⚠️ 校验器接受了这条伪装记录")
    print("发现问题：仅修改数据标签和字段，就可能让模拟数据通过真实记录检查。")

print("========== 测试结束 ==========")
