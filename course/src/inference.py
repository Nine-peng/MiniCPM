"""M1 统一推理入口（B 模块：默认缓存、单请求基线、生成事件与停止行为）。

接口约定见资料仓库 docs/selection-and-assignments.md 与 docs/m1-tasks.md 第 3 节：

    load_model(config) -> model, tokenizer, meta          # A 负责
    run_inference(model, tokenizer, requests, config,
                  cache_enabled=..., batch_size=...)       # B 负责

M1 默认路径：use_cache=True、batch_size=1、确定性生成（do_sample=False、非思考模板）。
事件接口：为每个生成的 token 记录时间戳（logits_processor 回调），供 C 计算 TTFT 与
解码吞吐；事件回调只读、不改 scores，因此不改变生成结果。

计时口径（与 C 约定）：
  - call_started    进入 run_inference 的时刻（含分词，不含模型加载）
  - tokenize_ms     编码耗时
  - ttft_ms         首个生成 token 被选定的时刻 - call_started
  - request_latency 最后一个生成 token 被选定的时刻 - call_started
  - decode_tokens_per_s = (生成 token 数 - 1) * 1000 / (末 token - 首 token)
  - 生成 token 数包含终止 token（EOS），不包含输入和 EOS 之后的批量补齐
  - 无可靠事件时 ttft/latency/decode 为 None，event_source="none"，不伪造数值
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

# 不在模块顶部 import torch/transformers：加载器与推理对象由 A 提供，
# 事件回调使用鸭子类型，便于在没有 GPU 依赖的机器上做静态检查与单元测试。


@dataclass
class Request:
    request_id: str
    prompt: str
    max_new_tokens: int | None = None


@dataclass
class TokenEvent:
    """一个生成 token 的选定时刻，index 从 0 开始。"""

    index: int
    time_ms: float


@dataclass
class Result:
    request_id: str
    status: str  # "ok" | "error" | "missing"
    text: str = ""
    prompt_tokens: int = 0
    generated_tokens: int = 0
    finish_reason: str = ""  # 兼容字段，等同 stop_reason
    stop_reason: str = ""  # "eos" | "max_new_tokens" | "empty" | "error" | "unknown"
    error: str = ""
    elapsed_ms: float = 0.0  # 诊断用，不是正式计时来源
    ttft_ms: float | None = None
    request_latency_ms: float | None = None
    decode_tokens_per_s: float | None = None
    event_source: str = "none"  # "logits_processor" | "none"
    token_events: list[TokenEvent] = field(default_factory=list)
    tokenize_ms: float = 0.0


class TokenEventRecorder:
    """按解码步记录时间戳。只读 scores，不改变采样结果。"""

    source = "logits_processor"

    def __init__(self, started: float):
        self._started = started
        self.events: list[TokenEvent] = []

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        self.events.append(
            TokenEvent(index=len(self.events), time_ms=(time.perf_counter() - self._started) * 1000)
        )
        return scores


def _normalize_requests(requests: Iterable[Any]) -> list[Request]:
    out: list[Request] = []
    seen: set[str] = set()
    for item in requests:
        if isinstance(item, Request):
            req = item
        elif isinstance(item, dict):
            req = Request(
                request_id=str(item.get("request_id") or item.get("id") or ""),
                prompt=str(item["prompt"]),
                max_new_tokens=item.get("max_new_tokens"),
            )
        else:
            request_id, prompt = item
            req = Request(str(request_id), str(prompt))
        if not req.request_id:
            raise ValueError("请求缺少 request_id")
        if req.request_id in seen:
            raise ValueError(f"request_id 重复：{req.request_id}")
        seen.add(req.request_id)
        out.append(req)
    if not out:
        raise ValueError("请求列表为空")
    return out


def _prepare_tokenizer(tokenizer: Any) -> None:
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"


def _encode(tokenizer: Any, texts: Sequence[str], use_chat_template: bool) -> dict[str, Any]:
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": t}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for t in texts
        ]
    return tokenizer(
        list(texts),
        return_tensors="pt",
        padding=True,
        truncation=False,
        add_special_tokens=not use_chat_template,
    )


def _eos_ids(model: Any, tokenizer: Any) -> list[int]:
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    if not eos and getattr(tokenizer, "eos_token_id", None) is not None:
        eos = [tokenizer.eos_token_id]
    return eos


def _generate(model: Any, inputs: dict[str, Any], max_new_tokens: int, cache_enabled: bool,
              recorder: TokenEventRecorder | None):
    """调用 generate，并把 cache 开关与事件回调真的传进去。

    后端不接受某个参数时逐项退回，并把退回情况写进 warnings；
    绝不静默声称执行了目标配置。
    """
    warnings: list[str] = []
    kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": False, "num_beams": 1}
    if recorder is not None:
        kwargs["logits_processor"] = [recorder]
    while True:
        try:
            return model.generate(**inputs, use_cache=cache_enabled, **kwargs), warnings
        except TypeError as exc:
            message = str(exc)
            if "logits_processor" in kwargs and "logits_processor" in message:
                kwargs.pop("logits_processor")
                warnings.append(
                    f"后端不接受 logits_processor，token 事件不可用：{message}"
                )
                continue
            if "use_cache" in message:
                kwargs.pop("use_cache", None)
                warnings.append(f"后端不接受 use_cache 参数，cache={cache_enabled} 未生效：{message}")
                # 不再带 use_cache 重试一次；若仍失败则抛出
                return model.generate(**inputs, **kwargs), warnings
            raise


def run_inference(
    model: Any,
    tokenizer: Any,
    requests: Iterable[Any],
    config: dict[str, Any] | None = None,
    *,
    cache_enabled: bool = True,
    batch_size: int = 1,
    capture_events: bool = True,
) -> dict[str, Any]:
    """执行生成并返回配置快照 + 每请求结果（含事件与停止原因）。

    M1 默认路径：cache_enabled=True、batch_size=1、确定性生成。
    capture_events=False 时 ttft/decode/latency 全部为 None，event_source="none"。
    """
    call_started = time.perf_counter()
    config = dict(config or {})
    max_new_tokens = int(config.get("max_new_tokens", 32))
    use_chat_template = bool(config.get("use_chat_template", True))
    capture = bool(config.get("capture_events", capture_events))
    if use_chat_template and not getattr(tokenizer, "chat_template", None):
        raise ValueError("chat template required for M1 non-thinking generation")
    if batch_size < 1:
        raise ValueError("batch_size 必须 >= 1")

    reqs = _normalize_requests(requests)
    _prepare_tokenizer(tokenizer)
    warnings: list[str] = []
    results: dict[str, Result] = {}
    batch_checks: list[dict[str, Any]] = []

    for start in range(0, len(reqs), batch_size):
        chunk = reqs[start : start + batch_size]
        texts = [r.prompt for r in chunk]
        limits = {r.max_new_tokens or max_new_tokens for r in chunk}
        if len(limits) != 1:
            raise ValueError("同一批次的 max_new_tokens 必须一致")
        limit = limits.pop()
        recorder = TokenEventRecorder(call_started) if capture else None
        try:
            encode_started = time.perf_counter()
            inputs = _encode(tokenizer, texts, use_chat_template)
            inputs = inputs.to(model.device)
            tokenize_ms = (time.perf_counter() - encode_started) * 1000
            input_len = int(inputs["input_ids"].shape[1])
            batch_checks.append({
                "request_ids": [r.request_id for r in chunk],
                "padding_side": tokenizer.padding_side,
                "input_device": str(inputs["input_ids"].device),
                "input_shape": list(inputs["input_ids"].shape),
                "attention_mask": inputs["attention_mask"].tolist(),
                "padding_tokens": int((inputs["attention_mask"] == 0).sum().item()),
                "use_cache_passed": cache_enabled,
                "capture_events": capture,
            })
            import torch

            with torch.inference_mode():
                output, gen_warnings = _generate(model, inputs, limit, cache_enabled, recorder)
            warnings.extend(gen_warnings)
            if output.shape[0] != len(chunk):
                raise RuntimeError("输出行数与请求数不一致")
            events = recorder.events if recorder is not None else []
            event_source = recorder.source if events else "none"
            if recorder is not None and not events:
                warnings.append("事件回调被后端跳过，无法给出 TTFT/解码吞吐")

            new_ids = output[:, input_len:]
            eos = _eos_ids(model, tokenizer)
            prompt_tokens = inputs["attention_mask"].sum(dim=1).tolist()
            for idx, req in enumerate(chunk):
                row_ids = new_ids[idx].tolist()
                eos_index = next((i for i, token in enumerate(row_ids) if token in eos), None)
                if eos_index is not None:
                    row_ids = row_ids[: eos_index + 1]
                    stop_reason = "eos"
                elif len(row_ids) >= limit:
                    stop_reason = "max_new_tokens"
                else:
                    stop_reason = "unknown"
                text = tokenizer.decode(torch.tensor(row_ids) if row_ids else [], skip_special_tokens=True) if row_ids else ""
                if not row_ids:
                    stop_reason = "empty"
                row_events = events[: len(row_ids)] if events and row_ids else []
                ttft = row_events[0].time_ms if row_events else None
                latency = row_events[-1].time_ms if row_events else None
                decode_tps = (
                    (len(row_events) - 1) * 1000 / (latency - ttft)
                    if len(row_events) > 1 and latency > ttft else None
                )
                results[req.request_id] = Result(
                    request_id=req.request_id,
                    status="ok" if text.strip() else "error",
                    text=text,
                    prompt_tokens=int(prompt_tokens[idx]),
                    generated_tokens=len(row_ids),
                    finish_reason=stop_reason,
                    stop_reason=stop_reason,
                    error="" if text.strip() else "空输出",
                    elapsed_ms=(time.perf_counter() - call_started) * 1000,
                    ttft_ms=ttft,
                    request_latency_ms=latency,
                    decode_tokens_per_s=decode_tps,
                    event_source=event_source if row_events else "none",
                    token_events=row_events,
                    tokenize_ms=tokenize_ms,
                )
        except Exception as exc:  # 单批失败不影响其他批
            message = f"{type(exc).__name__}: {exc}"
            warnings.append(f"batch {chunk[0].request_id} 失败：{message}")
            results[chunk[0].request_id] = Result(
                request_id=chunk[0].request_id, status="error", error=message + "\n" + traceback.format_exc(limit=3),
                stop_reason="error", finish_reason="error",
            )
            for req in chunk[1:]:
                results[req.request_id] = Result(
                    request_id=req.request_id, status="missing", error="同批失败，未取得输出",
                    stop_reason="error", finish_reason="error",
                )

    ordered = [results.get(r.request_id) or Result(r.request_id, "missing", error="无结果") for r in reqs]
    return {
        "config": {
            "max_new_tokens": max_new_tokens,
            "use_chat_template": use_chat_template,
            "precision": config.get("precision"),
            "capture_events": capture,
        },
        "cache_enabled": cache_enabled,
        "batch_size": batch_size,
        "warnings": warnings,
        "batch_checks": batch_checks,
        "results": ordered,
    }
