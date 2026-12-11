"""M2-B 组批与长度分桶（E04 / E05）。

只做“请求怎么分组、padding 多少、成本多少”，不负责生成；生成仍走
`course.src.inference.run_inference`，两边共用同一个批次划分，
避免 B 与 C 各维护一套组批规则。

约定：
  - `plan_batches(lengths, batch_size, order)` 只依赖每条请求的实际输入 token 数，
    返回原始下标分组；`run_inference` 按分组执行，结果仍按输入顺序返回。
  - `order="original"` 为 E04 的对照（保持输入顺序切批）。
  - `order="length"` 为 E05：按长度降序稳定排序后切批，批内长度接近，padding 更少。
  - `plan_batches.prepare_ms` 只记录排序/组批；`prepare_batches` 返回的
    `prepare_ms` 包含测长与排序/组批。C runner另有覆盖完整准备阶段的外层计时。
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
    prepare_ms: float = 0.0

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
        prepare_ms=(time.perf_counter() - started) * 1000,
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


def prepare_batches(tokenizer: Any, prompts: Sequence[str], batch_size: int,
                    order: str = "original", use_chat_template: bool = True) -> BatchPlan:
    """统一准备入口：prepare_ms覆盖模板、测长、排序和组批，不只覆盖排序。"""
    started = time.perf_counter()
    lengths = measure_prompt_lengths(tokenizer, prompts, use_chat_template)
    plan = plan_batches(lengths, batch_size, order)
    plan.prepare_ms = (time.perf_counter() - started) * 1000
    return plan


def summarize_plan(plan: BatchPlan) -> dict[str, Any]:
    """给 C 的记录字段：批次成员、padding 与准备成本。"""
    return {
        "order": plan.order,
        "batch_size": plan.batch_size,
        "batch_count": len(plan.batches),
        "padding_tokens": plan.padding_tokens,
        "padding_ratio": round(plan.padding_ratio, 6),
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
