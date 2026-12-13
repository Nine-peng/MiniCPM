"""M3-B 组合路径的定向自测（NF4 + cache on + batch=2 + 原顺序 + v3 选项约束）。

只覆盖 M2 未覆盖的新连接点：
  - 质量模式下 batch=2、每题只生成 1 个选项 token；
  - 选项约束 prefix_allowed_tokens_fn 对批内每一行都生效；
  - 两条请求的输出按输入顺序映射，padding 与批合计正确；
  - 组合批次失败时成员与错误仍映射回每条请求（质量分母不丢）。

已有提前 EOS、尾批、cache 拒绝等用例见 test_inference_events.py / test_batching_plan.py，不重复。

运行：python -m unittest course.tests.test_m3_combination
"""

import unittest

import torch

from course.src.inference import Request, run_inference


class _Batch(dict):
    def to(self, device):
        return self


class OptionTokenizer:
    """v3：prompt 后只剩一个选项 token；这里只模拟长度与解码。"""

    def __init__(self, lengths, eos_id=2):
        self.pad_token = "<pad>"
        self.eos_token_id = eos_id
        self.chat_template = "{{ messages }}"
        self.padding_side = "right"
        self.lengths = lengths

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        return messages[0]["content"]

    def __call__(self, texts, return_tensors=None, padding=None, truncation=None,
                 add_special_tokens=None):
        rows = [[1] * n for n in self.lengths[: len(texts)]]
        width = max(len(row) for row in rows)
        ids = [[0] * (width - len(row)) + row for row in rows]
        mask = [[0] * (width - len(row)) + [1] * len(row) for row in rows]
        return _Batch(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(55 + int(token)) for token in ids)  # 10->A, 11->B...


class OptionModel:
    """按行给出选项 token，并记录 prefix_allowed_tokens_fn 的调用。"""

    def __init__(self, plans, eos_id=2, fail=False):
        self.device = torch.device("cpu")
        self.plans = plans
        self.eos_id = eos_id
        self.fail = fail
        self.generation_config = type("G", (), {"eos_token_id": eos_id})()
        self.prefix_calls = []
        self.last_use_cache = None

    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=1, use_cache=True,
                 stopping_criteria=None, prefix_allowed_tokens_fn=None, **kwargs):
        if self.fail:
            raise RuntimeError("synthetic combination failure")
        self.last_use_cache = use_cache
        criteria = stopping_criteria[0] if stopping_criteria else None
        rows = input_ids.shape[0]
        output = input_ids
        for step in range(max_new_tokens):
            if prefix_allowed_tokens_fn is not None:
                for row in range(rows):
                    self.prefix_calls.append((row, prefix_allowed_tokens_fn(row, output)))
            column = torch.tensor([[self.plans[row][step]] for row in range(rows)])
            output = torch.cat([output, column], dim=1)
            if criteria is not None:
                criteria(output, None)
        return output


class CombinationJunctionTests(unittest.TestCase):
    def test_batch2_quality_rows_emit_one_option_token_each(self):
        model = OptionModel([[10], [11]])
        payload = run_inference(
            model, OptionTokenizer([4, 5]),
            [Request("q1", "问题一"), Request("q2", "问题二")],
            config={"max_new_tokens": 1, "allowed_option_token_ids": [10, 11, 12, 13]},
            cache_enabled=True, batch_size=2,
            batch_plan=[["q1", "q2"]],
        )
        first, second = payload["results"]
        self.assertEqual([r.request_id for r in payload["results"]], ["q1", "q2"])
        self.assertEqual((first.text, second.text), ("A", "B"))
        self.assertEqual(first.generated_tokens, 1)
        self.assertEqual(second.generated_tokens, 1)
        self.assertEqual(first.stop_reason, "max_new_tokens")
        self.assertEqual(first.batch_id, 0)
        self.assertEqual(second.batch_id, 0)
        batch = payload["batches"][0]
        self.assertEqual(batch["request_ids"], ["q1", "q2"])
        self.assertEqual(batch["generated_tokens"], 2)
        self.assertEqual(batch["padding_tokens"], 1)  # 4/5 左 padding 1 个
        self.assertTrue(model.last_use_cache)

    def test_option_constraint_applies_to_every_row(self):
        model = OptionModel([[10], [11]])
        run_inference(
            model, OptionTokenizer([4, 4]),
            [Request("q1", "问题一"), Request("q2", "问题二")],
            config={"max_new_tokens": 1, "allowed_option_token_ids": [10, 11, 12, 13]},
            cache_enabled=True, batch_size=2,
            batch_plan=[["q1", "q2"]],
        )
        rows = {row for row, _ in model.prefix_calls}
        self.assertEqual(rows, {0, 1})  # 批内两行都被约束
        self.assertTrue(all(allowed == [10, 11, 12, 13] for _, allowed in model.prefix_calls))

    def test_failed_combination_batch_keeps_members_for_denominator(self):
        model = OptionModel([[10], [11]], fail=True)
        payload = run_inference(
            model, OptionTokenizer([4, 5]),
            [Request("q1", "问题一"), Request("q2", "问题二")],
            config={"max_new_tokens": 1, "allowed_option_token_ids": [10, 11, 12, 13]},
            cache_enabled=True, batch_size=2,
            batch_plan=[["q1", "q2"]],
        )
        batch = payload["batches"][0]
        self.assertEqual(batch["request_ids"], ["q1", "q2"])
        self.assertEqual(batch["status"], "error")
        self.assertIsNone(batch["tokens_per_s"])  # 失败批不计算吞吐
        self.assertEqual([r.batch_id for r in payload["results"]], [0, 0])
        self.assertEqual([r.status for r in payload["results"]], ["error", "missing"])
        self.assertTrue(all(r.error for r in payload["results"]))


if __name__ == "__main__":
    unittest.main()
