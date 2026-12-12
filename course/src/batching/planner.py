"""M2-B 组批与长度分桶（E04 / E05）。

只做“请求怎么分组、padding 多少、成本多少”，不负责生成；生成仍走
`course.src.inference.run_inference`，两边共用同一个批次划分，
避免 B 与 C 各维护一套组批规则。

约定：
  - `plan_batches(lengths, batch_size, order)` 只依赖每条请求的实际输入 token 数，
    返回原始下标分组；`run_inference` 按分组执行，结果仍按输入顺序返回。
  - `order="original"` 为 E04 的对照（保持输入顺序切批）。
  - `order="length"` 为 E05：按长度降序稳定排序后切批，批内长度接近，padding 更少。
  - `prepare_ms` 记录测长与排序的耗时，E05 必须把它计入端到端成本。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class BatchPlan:
    order: str
    batch_size: int
    batches: list[list[int]] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    measure_ms: float = 0.0  # 测长（tokenizer + 模板）耗时
    plan_ms: float = 0.0  # 排序与切批耗时

    @property
    def prepare_ms(self) -> float:
        """完整准备成本 = 测长 + 排序组批，E05 必须整段计入端到端。"""
        return self.measure_ms + self.plan_ms

    @property
    def padding_tokens(self) -> int:
        return sum(len(batch) * max(self.lengths[i] for i in batch) - sum(self.lengths[i] for i in batch)
                   for batch in self.batches)

    @property
    def padded_positions(self) -> int:
        return sum(len(batch) * max(self.lengths[i] for i in batch) for batch in self.batches)

    @property
    def padding_ratio(self) -> float:
        total = self.padded_positions
        return self.padding_tokens / total if total else 0.0

    def request_ids(self) -> list[list[int]]:
        return [list(batch) for batch in self.batches]


def plan_batches(lengths: Sequence[int], batch_size: int, order: str = "original") -> BatchPlan:
    """按长度与顺序生成批次划分（下标指向输入列表）。"""
    if batch_size < 1:
        raise ValueError("batch_size 必须 >= 1")
    if order not in ("original", "length"):
        raise ValueError(f"未知组批顺序: {order}")
    values = [int(n) for n in lengths]
    if any(n <= 0 for n in values):
        raise ValueError("输入长度必须为正整数")

    started = time.perf_counter()
    indices = list(range(len(values)))
    if order == "length":
        # 稳定排序：长度相同保持原顺序，便于复核
        indices.sort(key=lambda i: -values[i])
    batches = [indices[start : start + batch_size] for start in range(0, len(indices), batch_size)]
    return BatchPlan(
        order=order,
        batch_size=batch_size,
        batches=batches,
        lengths=values,
        plan_ms=(time.perf_counter() - started) * 1000,
    )

def measure_prompt_lengths(tokenizer: Any, prompts: Sequence[str],
                           use_chat_template: bool = True) -> list[int]:
    """用与推理相同的 tokenizer / 模板计算实际输入 token 数（不加 padding）。"""
    texts = list(prompts)
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for text in texts
        ]
    lengths: list[int] = []
    for text in texts:
        encoded = tokenizer(text, return_tensors=None,
                            add_special_tokens=not use_chat_template)
        ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
        lengths.append(len(ids))
    return lengths


def prepare_plan(tokenizer: Any, prompts: Sequence[str], batch_size: int,
                 order: str = "original", use_chat_template: bool = True) -> BatchPlan:
    """完整准备阶段：测长 + 排序组批，并把两段耗时分别记录。

    `plan.prepare_ms` = `measure_ms` + `plan_ms`，C 可以直接用它做 E05 的端到端成本，
    也可以按字段分开核对，避免只算排序而漏掉测长。
    """
    started = time.perf_counter()
    lengths = measure_prompt_lengths(tokenizer, prompts, use_chat_template=use_chat_template)
    measure_ms = (time.perf_counter() - started) * 1000
    plan = plan_batches(lengths, batch_size, order)
    plan.measure_ms = measure_ms
    return plan


def summarize_plan(plan: BatchPlan) -> dict[str, Any]:
    """给 C 的记录字段：批次成员、padding 与准备成本。"""
    return {
        "order": plan.order,
        "batch_size": plan.batch_size,
        "batch_count": len(plan.batches),
        "padding_tokens": plan.padding_tokens,
        "padding_ratio": round(plan.padding_ratio, 6),
        "measure_ms": round(plan.measure_ms, 3),
        "plan_ms": round(plan.plan_ms, 3),
        "prepare_ms": round(plan.prepare_ms, 3),
        "batches": [
            {
                "batch_id": index,
                "lengths": [plan.lengths[i] for i in batch],
                "padded_length": max(plan.lengths[i] for i in batch),
                "padding_tokens": max(plan.lengths[i] for i in batch) * len(batch)
                                  - sum(plan.lengths[i] for i in batch),
            }
            for index, batch in enumerate(plan.batches)
        ],
    }
