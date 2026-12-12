"""M2-B 组批与长度分桶的离线自测（E04/E05，不需要 GPU）。

覆盖：
  - 原顺序组批与按长度分桶的批次划分、padding 统计、准备成本字段；
  - 显式 batch_plan 下 run_inference 的结果顺序、batch_id 与批次记录；
  - 非法 batch_plan（缺请求、重复、未知 id、空批次、超 batch_size）明确报错。
"""

import unittest

from course.src.batching import (
    measure_prompt_lengths,
    plan_batches,
    prepare_plan,
    summarize_plan,
)
from course.src.inference import Request, run_inference
from course.tests.test_inference_events import FakeModel, FakeTokenizer


class PlanTests(unittest.TestCase):
    def test_original_order_keeps_input_order(self):
        plan = plan_batches([10, 2, 8, 6, 4], batch_size=2, order="original")
        self.assertEqual(plan.batches, [[0, 1], [2, 3], [4]])
        self.assertEqual(plan.batch_size, 2)

    def test_length_order_groups_similar_lengths(self):
        plan = plan_batches([10, 2, 8, 6, 4], batch_size=2, order="length")
        self.assertEqual(plan.batches, [[0, 2], [3, 4], [1]])
        # 批内 padding 明显少于原顺序
        self.assertLess(plan.padding_tokens,
                        plan_batches([10, 2, 8, 6, 4], batch_size=2, order="original").padding_tokens)

    def test_padding_statistics(self):
        plan = plan_batches([10, 2, 8, 6, 4], batch_size=2, order="length")
        # 批次 [10,8] 多 2；[6,4] 多 2；[2] 不补
        self.assertEqual(plan.padding_tokens, 4)
        summary = summarize_plan(plan)
        self.assertEqual(summary["batch_count"], 3)
        self.assertEqual(summary["batches"][0]["padding_tokens"], 2)
        self.assertEqual(summary["batches"][2]["padding_tokens"], 0)

    def test_plan_is_a_partition(self):
        plan = plan_batches([5, 5, 5, 5, 5, 5, 5], batch_size=3, order="length")
        flat = [index for batch in plan.batches for index in batch]
        self.assertEqual(sorted(flat), list(range(7)))
        self.assertEqual(max(len(batch) for batch in plan.batches), 3)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            plan_batches([1, 2], batch_size=0)
        with self.assertRaises(ValueError):
            plan_batches([1, 2], batch_size=2, order="random")
        with self.assertRaises(ValueError):
            plan_batches([1, 0], batch_size=2)

    def test_measure_prompt_lengths_uses_template(self):
        tokenizer = _LengthTokenizer()
        lengths = measure_prompt_lengths(tokenizer, ["a", "bb"], use_chat_template=True)
        self.assertEqual(lengths, [2, 3])  # 模板给每个 prompt 加 1 个 token

    def test_prepare_plan_counts_measurement_cost(self):
        plan = prepare_plan(_LengthTokenizer(), ["a", "bb"], batch_size=2, order="length")
        self.assertGreaterEqual(plan.measure_ms, 0)
        self.assertGreaterEqual(plan.plan_ms, 0)
        self.assertAlmostEqual(plan.prepare_ms, plan.measure_ms + plan.plan_ms)
        summary = summarize_plan(plan)
        self.assertIn("measure_ms", summary)
        self.assertIn("plan_ms", summary)
        self.assertAlmostEqual(summary["prepare_ms"],
                               round(plan.measure_ms + plan.plan_ms, 3), places=3)


class _LengthTokenizer:
    chat_template = "{{ messages }}"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        return messages[0]["content"] + "!"

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}


class BatchPlanExecutionTests(unittest.TestCase):
    def test_batch_plan_controls_grouping_and_keeps_result_order(self):
        model = FakeModel([[5, 2], [7, 8, 2]])
        payload = run_inference(
            model, FakeTokenizer([3, 3]),
            [Request("a", "hi"), Request("b", "hello")],
            config={"max_new_tokens": 8},
            batch_size=2,
            batch_plan=[["b"], ["a"]],
        )
        self.assertEqual([r.request_id for r in payload["results"]], ["a", "b"])
        by_id = {r.request_id: r for r in payload["results"]}
        self.assertEqual(by_id["b"].batch_id, 0)
        self.assertEqual(by_id["a"].batch_id, 1)
        self.assertEqual([batch["request_ids"] for batch in payload["batches"]], [["b"], ["a"]])
        for record in payload["batches"]:
            self.assertGreaterEqual(record["batch_elapsed_ms"], 0)
            self.assertIsNotNone(record["tokens_per_s"])

    def test_batch_plan_rejects_missing_request(self):
        with self.assertRaisesRegex(ValueError, "缺少请求"):
            run_inference(FakeModel([[2]]), FakeTokenizer([3]),
                          [Request("a", "hi"), Request("b", "x")],
                          config={"max_new_tokens": 4}, batch_size=2,
                          batch_plan=[["a"]])

    def test_batch_plan_rejects_duplicate_and_unknown(self):
        with self.assertRaisesRegex(ValueError, "重复"):
            run_inference(FakeModel([[2]]), FakeTokenizer([3]),
                          [Request("a", "hi")], config={"max_new_tokens": 4},
                          batch_size=2, batch_plan=[["a"], ["a"]])
        with self.assertRaisesRegex(ValueError, "未知"):
            run_inference(FakeModel([[2]]), FakeTokenizer([3]),
                          [Request("a", "hi")], config={"max_new_tokens": 4},
                          batch_size=2, batch_plan=[["zzz"]])

    def test_batch_plan_rejects_too_large_batch(self):
        with self.assertRaisesRegex(ValueError, "超过 batch_size"):
            run_inference(FakeModel([[2], [2]]), FakeTokenizer([3, 3]),
                          [Request("a", "hi"), Request("b", "x")],
                          config={"max_new_tokens": 4}, batch_size=1,
                          batch_plan=[["a", "b"]])

    def test_failed_batch_keeps_members_id_and_error(self):
        model = FakeModel([[2]], fail_on_call=1)
        payload = run_inference(model, FakeTokenizer([3]), [Request("a", "hi")],
                                config={"max_new_tokens": 4}, batch_size=2)
        self.assertEqual(len(payload["batches"]), 1)
        record = payload["batches"][0]
        self.assertEqual(record["batch_id"], 0)
        self.assertEqual(record["request_ids"], ["a"])
        self.assertEqual(record["status"], "error")
        self.assertIsNone(record["tokens_per_s"])  # 失败批次不计算吞吐
        self.assertTrue(record["error"])
        result = payload["results"][0]
        self.assertEqual(result.batch_id, 0)
        self.assertEqual(result.status, "error")

    def test_partial_failure_keeps_both_batch_ids(self):
        model = FakeModel([[5, 2], [7, 2]], fail_on_call=2)
        payload = run_inference(
            model, FakeTokenizer([3, 3]),
            [Request("a", "hi"), Request("b", "x")],
            config={"max_new_tokens": 4}, batch_size=1,
        )
        self.assertEqual([b["status"] for b in payload["batches"]], ["ok", "error"])
        self.assertEqual([b["batch_id"] for b in payload["batches"]], [0, 1])
        self.assertIsNotNone(payload["batches"][0]["tokens_per_s"])
        self.assertIsNone(payload["batches"][1]["tokens_per_s"])
        self.assertEqual([r.batch_id for r in payload["results"]], [0, 1])
        self.assertEqual(payload["results"][0].status, "ok")
        self.assertEqual(payload["results"][1].status, "error")


if __name__ == "__main__":
    unittest.main()
