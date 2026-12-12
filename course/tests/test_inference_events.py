"""M1-B 事件与停止行为的针对性检查（不需要 GPU/真实模型）。

用假模型模拟 generate 的逐步解码，验证：
  - EOS 提前结束、达到上限、空输出三种停止行为；
  - 生成 token 数包含终止 token、不含 padding；
  - batch=2 的 request_id 映射与左 padding；
  - 事件回调不改变生成结果，事件步数与生成步数一致；
  - 后端不接受 stopping_criteria 时退回 logits_processor 并被标记。

运行：python -m unittest course.tests.test_inference_events
"""

import unittest
from types import SimpleNamespace

import torch

from course.src.inference import Request, run_inference


class _Batch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __init__(self, lengths, eos_id=2, empty=False):
        self.pad_token = "<pad>"
        self.eos_token_id = eos_id
        self.chat_template = "{{ messages }}"
        self.padding_side = "right"
        self.lengths = lengths
        self.empty = empty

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
        if self.empty:
            return ""
        return "x" * len(ids)


class FakeModel:
    """按计划逐 token 输出；plan 用完后补 EOS，模拟每条请求独立结束。"""

    def __init__(self, plans, eos_id=2, reject_stopping=False, reject_use_cache=False,
                 fail_on_call=None):
        self.device = torch.device("cpu")
        self.plans = plans
        self.eos_id = eos_id
        self.reject_stopping = reject_stopping
        self.reject_use_cache = reject_use_cache
        self.fail_on_call = fail_on_call
        self.generation_config = SimpleNamespace(eos_token_id=eos_id)
        self.last_use_cache = None
        self.criteria_calls = 0
        self.logits_calls = 0
        self.generate_calls = 0

    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=8, use_cache=True,
                 stopping_criteria=None, logits_processor=None, **kwargs):
        if self.reject_use_cache:
            raise TypeError("generate() got an unexpected keyword argument 'use_cache'")
        if self.reject_stopping and stopping_criteria:
            raise TypeError("generate() got an unexpected keyword argument 'stopping_criteria'")
        self.generate_calls += 1
        if self.fail_on_call and self.generate_calls == self.fail_on_call:
            raise RuntimeError("synthetic generate failure")
        self.last_use_cache = use_cache
        criteria = stopping_criteria[0] if stopping_criteria else None
        processor = logits_processor[0] if logits_processor else None
        rows = input_ids.shape[0]
        emitted = [[] for _ in range(rows)]
        output = input_ids
        for step in range(max_new_tokens):
            if processor is not None:
                processor(output, None)
                self.logits_calls += 1
            for row in range(rows):
                plan = self.plans[row]
                emitted[row].append(plan[step] if step < len(plan) else self.eos_id)
            column = torch.tensor([[emitted[row][step]] for row in range(rows)])
            output = torch.cat([output, column], dim=1)
            if criteria is not None:
                criteria(output, None)
                self.criteria_calls += 1
        return output


class EventAndStopTests(unittest.TestCase):
    def test_eos_stops_and_counts_terminal_token(self):
        model = FakeModel([[5, 6, 2, 7]])
        payload = run_inference(model, FakeTokenizer([3]), [Request("a", "hi")],
                                config={"max_new_tokens": 8}, batch_size=1)
        result = payload["results"][0]
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.stop_reason, "eos")
        self.assertEqual(result.generated_tokens, 3)  # 5,6,2：含终止 token
        self.assertEqual(result.prompt_tokens, 3)     # 不含 padding
        self.assertEqual(result.event_source, "cpu_clock_unsynchronized")
        self.assertIsNotNone(result.ttft_ms)
        self.assertIsNotNone(result.request_latency_ms)
        self.assertGreater(result.decode_tokens_per_s, 0)
        self.assertEqual(len(result.token_events), 3)

    def test_event_steps_match_generated_steps(self):
        model = FakeModel([[5, 6, 2, 7]])
        payload = run_inference(model, FakeTokenizer([3]), [Request("a", "hi")],
                                config={"max_new_tokens": 8}, batch_size=1)
        check = payload["batch_checks"][0]
        self.assertEqual(check["event_steps"], check["generated_steps"])
        self.assertEqual(check["event_source"], "cpu_clock_unsynchronized")

    def test_max_new_tokens_stop(self):
        model = FakeModel([[5] * 8])
        result = run_inference(model, FakeTokenizer([3]), [Request("a", "hi")],
                               config={"max_new_tokens": 8}, batch_size=1)["results"][0]
        self.assertEqual(result.stop_reason, "max_new_tokens")
        self.assertEqual(result.generated_tokens, 8)

    def test_single_token_has_no_decode_throughput(self):
        model = FakeModel([[2]])
        result = run_inference(model, FakeTokenizer([3]), [Request("a", "hi")],
                               config={"max_new_tokens": 8}, batch_size=1)["results"][0]
        self.assertEqual(result.stop_reason, "eos")
        self.assertEqual(result.generated_tokens, 1)
        self.assertIsNone(result.decode_tokens_per_s)

    def test_batch_mapping_and_left_padding(self):
        model = FakeModel([[5, 2], [7, 8, 9, 2]])
        tokenizer = FakeTokenizer([4, 5])
        payload = run_inference(
            model, tokenizer,
            [Request("a", "hi"), Request("b", "hello")],
            config={"max_new_tokens": 8}, cache_enabled=True, batch_size=2,
        )
        first, second = payload["results"]
        self.assertEqual([r.request_id for r in payload["results"]], ["a", "b"])
        self.assertEqual(first.generated_tokens, 2)
        self.assertEqual(second.generated_tokens, 4)
        self.assertEqual(first.prompt_tokens, 4)
        self.assertEqual(second.prompt_tokens, 5)
        check = payload["batch_checks"][0]
        self.assertEqual(check["padding_tokens"], 1)
        self.assertEqual(check["padding_side"], "left")
        self.assertTrue(check["use_cache_passed"])
        self.assertTrue(model.last_use_cache)

    def test_empty_output_is_error(self):
        model = FakeModel([[2]])
        result = run_inference(model, FakeTokenizer([3], empty=True), [Request("a", "hi")],
                               config={"max_new_tokens": 8}, batch_size=1)["results"][0]
        self.assertEqual(result.status, "error")
        self.assertTrue(result.error)

    def test_events_do_not_change_tokens(self):
        with_events = FakeModel([[5, 6, 2]])
        without = FakeModel([[5, 6, 2]])
        tokenizer = FakeTokenizer([3])
        first = run_inference(with_events, tokenizer, [Request("a", "hi")],
                              config={"max_new_tokens": 8}, capture_events=True)["results"][0]
        second = run_inference(without, tokenizer, [Request("a", "hi")],
                               config={"max_new_tokens": 8}, capture_events=False)["results"][0]
        self.assertEqual(first.text, second.text)
        self.assertEqual(first.generated_tokens, second.generated_tokens)
        self.assertEqual(first.stop_reason, second.stop_reason)
        self.assertIsNone(second.ttft_ms)
        self.assertEqual(second.event_source, "none")
        self.assertEqual(without.logits_calls, 0)
        self.assertEqual(without.criteria_calls, 0)

    def test_falls_back_when_stopping_criteria_rejected(self):
        model = FakeModel([[5, 2]], reject_stopping=True)
        payload = run_inference(model, FakeTokenizer([3]), [Request("a", "hi")],
                                config={"max_new_tokens": 8}, batch_size=1)
        result = payload["results"][0]
        self.assertEqual(result.generated_tokens, 2)
        self.assertEqual(result.stop_reason, "eos")
        self.assertTrue(any("stopping_criteria" in w for w in payload["warnings"]))
        self.assertGreater(model.logits_calls, 0)

    def test_batch_early_eos_maps_events_per_request(self):
        # 第一条第 2 步遇到 EOS，第二条第 4 步才结束；事件必须按各自长度截取
        model = FakeModel([[5, 2], [7, 8, 9, 2]])
        payload = run_inference(
            model, FakeTokenizer([4, 5]),
            [Request("a", "hi"), Request("b", "hello")],
            config={"max_new_tokens": 8}, batch_size=2,
        )
        first, second = payload["results"]
        self.assertEqual(first.stop_reason, "eos")
        self.assertEqual(second.stop_reason, "eos")
        self.assertEqual(first.generated_tokens, 2)
        self.assertEqual(second.generated_tokens, 4)
        self.assertEqual(len(first.token_events), 2)
        self.assertEqual(len(second.token_events), 4)
        self.assertEqual([event.index for event in first.token_events], [0, 1])
        # 同一步的首 token 时点应一致，末 token 时点不同
        self.assertAlmostEqual(first.ttft_ms, second.ttft_ms, places=6)
        self.assertLess(first.request_latency_ms, second.request_latency_ms)

    def test_use_cache_rejected_fails_explicitly(self):
        model = FakeModel([[5, 2]], reject_use_cache=True)
        payload = run_inference(model, FakeTokenizer([3]), [Request("a", "hi")],
                                config={"max_new_tokens": 8}, batch_size=1)
        result = payload["results"][0]
        self.assertEqual(result.status, "error")
        self.assertIn("use_cache", result.error)
        self.assertEqual(result.generated_tokens, 0)
        self.assertTrue(any("use_cache" in w for w in payload["warnings"]))

    def test_elapsed_ms_is_cumulative_across_batches(self):
        model = FakeModel([[5, 2], [7, 2]])
        payload = run_inference(
            model, FakeTokenizer([3, 3]),
            [Request("a", "hi"), Request("b", "hello")],
            config={"max_new_tokens": 8}, batch_size=1,
        )
        first, second = payload["results"]
        self.assertGreater(first.batch_elapsed_ms, 0)
        self.assertGreaterEqual(first.elapsed_ms, first.batch_elapsed_ms)
        # 第二批的 elapsed_ms 从进入 run_inference 起算，包含第一批
        self.assertGreater(second.elapsed_ms, first.elapsed_ms)


if __name__ == "__main__":
    unittest.main()
