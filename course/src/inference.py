"""M1 统一推理入口（B 模块：默认缓存、单请求基线、生成事件与停止行为）。

接口约定见 docs/selection-and-assignments.md 与 docs/m1-tasks.md 第 3 节：

    load_model(config) -> model, tokenizer, meta          # A 负责
    run_inference(model, tokenizer, requests, config,
                  cache_enabled=..., batch_size=...)       # B 负责

M1 默认路径：use_cache=True、batch_size=1、确定性生成（do_sample=False、非思考模板）。

事件实现（2026-12-08 修订，回应 A 的审阅）：
  - 用 StoppingCriteria 记录事件：它在 token 已写入 input_ids 之后被调用，
    即“该 token 已选定”，而不是 logits_processor 的“选 token 之前”。
  - GPU 上用 CUDA Event 计时：每步只 record 一个 event（微秒级、不阻塞），
    生成结束后同步一次，再用 elapsed_time 反算，避免逐步 synchronize 的停顿。
  - 无法用 CUDA Event 时退回 CPU 时钟，event_source 明确标为
    cpu_clock_unsynchronized，且不把它当正式 TTFT/解码吞吐。
  - 关闭事件时不装回调，三项指标为 None，event_source="none"。

计时口径（需 C 确认）：
  - ttft_ms：首个生成 token 选定完成（GPU 侧）− 输入已就绪（含 prefill，不含分词）
  - request_latency_ms：末个生成 token 选定完成 − 输入已就绪
  - decode_tokens_per_s = (生成数 - 1) * 1000 / (末 - 首)，单 token 为 None
  - 生成数包含终止 EOS，不含输入与 EOS 之后的批量补齐
  - 模型加载、分词、C 的调用前开销都不计入；tokenize_ms 单独给出
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

# 不在模块顶部 import torch/transformers：由 A 提供对象，测试用假模型。


@dataclass
class Request:
    request_id: str
    prompt: str
    max_new_tokens: int | None = None


@dataclass
class TokenEvent:
    index: int
    time_ms: float
    token_id: int | None = None


@dataclass
class Result:
    request_id: str
    status: str  # "ok" | "error" | "missing"
    text: str = ""
    prompt_tokens: int = 0
    generated_tokens: int = 0
    finish_reason: str = ""
    stop_reason: str = ""  # eos | max_new_tokens | empty | error | unknown
    error: str = ""
    elapsed_ms: float = 0.0  # 从进入 run_inference 起的累计值（含之前批次），仅诊断
    batch_elapsed_ms: float = 0.0  # 本批从编码开始到生成结束，仅诊断
    batch_id: int | None = None  # 所属批次，E04/E05 用于核对分组
    ttft_ms: float | None = None
    request_latency_ms: float | None = None
    decode_tokens_per_s: float | None = None
    event_source: str = "none"  # cuda_event | cpu_clock_unsynchronized | none
    token_events: list[TokenEvent] = field(default_factory=list)
    tokenize_ms: float = 0.0


class _StopRecorder:
    """StoppingCriteria：每步在 token 写入后记录时点，返回 False 不提前停止。

    cuda 模式记录 CUDA Event；cpu 模式记录 perf_counter。两者都不改 scores。
    """

    def __init__(self, torch_module: Any, device: Any, started: float, use_cuda: bool):
        self._torch = torch_module
        self._device = device
        self._started = started
        self.use_cuda = use_cuda
        self.events: list[Any] = []
        self.times_ms: list[float] = []
        self.source = "cuda_event" if use_cuda else "cpu_clock_unsynchronized"

    def start(self) -> None:
        if self.use_cuda:
            self._start_event = self._torch.cuda.Event(enable_timing=True)
            self._start_event.record()

    def __call__(self, input_ids, scores=None, **kwargs):
        if self.use_cuda:
            event = self._torch.cuda.Event(enable_timing=True)
            event.record()
            self.events.append(event)
        else:
            self.times_ms.append((time.perf_counter() - self._started) * 1000)
        return False

    def finish(self) -> tuple[list[float], float]:
        """返回各步 GPU 侧毫秒与最终同步耗时；不在每步同步。"""
        if not self.use_cuda:
            return list(self.times_ms), 0.0
        sync_started = time.perf_counter()
        self._torch.cuda.synchronize(self._device)
        sync_ms = (time.perf_counter() - sync_started) * 1000
        return [self._start_event.elapsed_time(event) for event in self.events], sync_ms


class _LogitsFallbackRecorder:
    """最后手段：logits_processor 记录 CPU 时钟。标记为不可同步的观测。"""

    source = "cpu_clock_unsynchronized"
    use_cuda = False

    def __init__(self, started: float):
        self._started = started
        self.times_ms: list[float] = []

    def start(self) -> None:
        pass

    def __call__(self, input_ids, scores=None, **kwargs):
        self.times_ms.append((time.perf_counter() - self._started) * 1000)
        return scores

    def finish(self) -> tuple[list[float], float]:
        return list(self.times_ms), 0.0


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
              recorder: Any, torch_module: Any):
    """调用 generate；事件优先用 stopping_criteria，失败则退回 logits_processor。

    use_cache 被后端拒绝时**不静默回退**：直接抛 RuntimeError，由上层记为该批失败，
    避免“实际没用缓存却声称执行了 cache=on”的结果进入证据。
    """
    warnings: list[str] = []
    base: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": False, "num_beams": 1}

    def call(extra: dict[str, Any]):
        try:
            return model.generate(**inputs, use_cache=cache_enabled, **base, **extra)
        except TypeError as exc:
            if "use_cache" in str(exc):
                raise RuntimeError(
                    f"后端不接受 use_cache，无法确认缓存开关生效（要求 cache={cache_enabled}）：{exc}"
                ) from exc
            raise

    if recorder is None:
        return call({}), warnings, None, False
    recorder.start()
    try:
        return call({"stopping_criteria": [recorder]}), warnings, recorder, True
    except TypeError as exc:
        message = str(exc)
        if "stopping_criteria" not in message:
            raise
        warnings.append(
            "后端不接受 stopping_criteria，事件退回 logits_processor CPU 时钟，"
            f"不能当作正式 TTFT：{message}"
        )
        fallback = _LogitsFallbackRecorder(recorder._started)
        return call({"logits_processor": [fallback]}), warnings, fallback, False


def _resolve_batches(reqs: list[Request], batch_size: int,
                     batch_plan: Sequence[Sequence[str]] | None) -> list[list[Request]]:
    """把显式 batch_plan 解析成 Request 分组；None 时按 batch_size 顺序切分。"""
    if batch_plan is None:
        return [reqs[start : start + batch_size] for start in range(0, len(reqs), batch_size)]
    by_id = {req.request_id: req for req in reqs}
    groups: list[list[Request]] = []
    seen: set[str] = set()
    for ids in batch_plan:
        chunk: list[Request] = []
        for request_id in ids:
            if request_id not in by_id:
                raise ValueError(f"batch_plan 含未知 request_id：{request_id}")
            if request_id in seen:
                raise ValueError(f"batch_plan 重复 request_id：{request_id}")
            seen.add(request_id)
            chunk.append(by_id[request_id])
        if not chunk:
            raise ValueError("batch_plan 含空批次")
        if len(chunk) > batch_size:
            raise ValueError(f"批次 {chunk[0].request_id} 超过 batch_size={batch_size}")
        groups.append(chunk)
    missing = [req.request_id for req in reqs if req.request_id not in seen]
    if missing:
        raise ValueError(f"batch_plan 缺少请求：{missing}")
    return groups


def run_inference(
    model: Any,
    tokenizer: Any,
    requests: Iterable[Any],
    config: dict[str, Any] | None = None,
    *,
    cache_enabled: bool = True,
    batch_size: int = 1,
    capture_events: bool = True,
    event_mode: str = "auto",
    batch_plan: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    """执行生成并返回配置快照 + 每请求结果（含事件与停止原因）。

    event_mode: auto（有 CUDA 用 CUDA Event，否则 CPU 时钟）/ cuda / cpu / off。
    batch_plan: 显式批次划分（每批是 request_id 列表），用于 E04/E05 的真实组批；
               为 None 时按 batch_size 顺序切分。结果始终按输入顺序返回。
    """
    call_started = time.perf_counter()
    config = dict(config or {})
    max_new_tokens = int(config.get("max_new_tokens", 32))
    use_chat_template = bool(config.get("use_chat_template", True))
    capture = bool(config.get("capture_events", capture_events))
    mode = str(config.get("event_mode", event_mode))
    if mode not in ("auto", "cuda", "cpu", "off"):
        raise ValueError(f"未知 event_mode: {mode}")
    if mode == "off":
        capture = False
    if use_chat_template and not getattr(tokenizer, "chat_template", None):
        raise ValueError("chat template required for M1 non-thinking generation")
    if batch_size < 1:
        raise ValueError("batch_size 必须 >= 1")

    import torch

    reqs = _normalize_requests(requests)
    _prepare_tokenizer(tokenizer)
    groups = _resolve_batches(reqs, batch_size, batch_plan)
    warnings: list[str] = []
    results: dict[str, Result] = {}
    batch_checks: list[dict[str, Any]] = []
    batch_records: list[dict[str, Any]] = []
    sync_total_ms = 0.0
    actual_source = "none"

    for batch_index, chunk in enumerate(groups):
        limits = {r.max_new_tokens or max_new_tokens for r in chunk}
        if len(limits) != 1:
            raise ValueError("同一批次的 max_new_tokens 必须一致")
        limit = limits.pop()
        batch_started = time.perf_counter()
        try:
            encode_started = time.perf_counter()
            inputs = _encode(tokenizer, texts := [r.prompt for r in chunk], use_chat_template)
            inputs = inputs.to(model.device)
            tokenize_ms = (time.perf_counter() - encode_started) * 1000
            input_len = int(inputs["input_ids"].shape[1])

            use_cuda_events = False
            if capture:
                requested = mode
                if requested == "auto":
                    requested = "cuda" if getattr(model.device, "type", "cpu") == "cuda" else "cpu"
                use_cuda_events = requested == "cuda" and torch.cuda.is_available()
                if requested == "cuda" and not use_cuda_events:
                    warnings.append("请求 CUDA 事件但 CUDA 不可用，退回 CPU 时钟")
                if requested == "cpu":
                    use_cuda_events = False

            recorder = (
                _StopRecorder(torch, getattr(model.device, "type", "cpu"),
                              call_started, use_cuda_events)
                if capture else None
            )

            with torch.inference_mode():
                output, gen_warnings, used_recorder, accepted = _generate(
                    model, inputs, limit, cache_enabled, recorder, torch
                )
            warnings.extend(gen_warnings)
            if output.shape[0] != len(chunk):
                raise RuntimeError("输出行数与请求数不一致")

            times: list[float] = []
            if used_recorder is not None:
                times, sync_ms = used_recorder.finish()
                sync_total_ms += sync_ms
                actual_source = used_recorder.source
            else:
                actual_source = "none"

            new_ids = output[:, input_len:]
            batch_elapsed_ms = (time.perf_counter() - batch_started) * 1000
            eos = _eos_ids(model, tokenizer)
            prompt_tokens = inputs["attention_mask"].sum(dim=1).tolist()
            batch_checks.append({
                "request_ids": [r.request_id for r in chunk],
                "padding_side": tokenizer.padding_side,
                "input_device": str(inputs["input_ids"].device),
                "input_shape": list(inputs["input_ids"].shape),
                "attention_mask": inputs["attention_mask"].tolist(),
                "padding_tokens": int((inputs["attention_mask"] == 0).sum().item()),
                "use_cache_passed": cache_enabled,
                "event_source": actual_source,
                "event_steps": len(times),
                "generated_steps": int(new_ids.shape[1]),
                "sync_ms": round(sync_ms if used_recorder is not None else 0.0, 3),
            })
            if times and len(times) != new_ids.shape[1]:
                warnings.append(
                    f"事件步数 {len(times)} 与生成步数 {new_ids.shape[1]} 不一致"
                )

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
                if not row_ids:
                    stop_reason = "empty"
                text = (
                    tokenizer.decode(torch.tensor(row_ids), skip_special_tokens=True)
                    if row_ids else ""
                )
                row_times = times[: len(row_ids)] if times and row_ids else []
                ttft = row_times[0] if row_times else None
                latency = row_times[-1] if row_times else None
                decode_tps = (
                    (len(row_times) - 1) * 1000 / (latency - ttft)
                    if len(row_times) > 1 and latency > ttft else None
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
                    batch_elapsed_ms=batch_elapsed_ms,
                    batch_id=batch_index,
                    ttft_ms=ttft,
                    request_latency_ms=latency,
                    decode_tokens_per_s=decode_tps,
                    event_source=actual_source if row_times else "none",
                    token_events=[
                        TokenEvent(index=i, time_ms=t) for i, t in enumerate(row_times)
                    ],
                    tokenize_ms=tokenize_ms,
                )
            batch_generated = sum(results[r.request_id].generated_tokens for r in chunk)
            batch_records.append({
                "batch_id": batch_index,
                "request_ids": [r.request_id for r in chunk],
                "size": len(chunk),
                "padded_length": int(inputs["input_ids"].shape[1]),
                "padding_tokens": int((inputs["attention_mask"] == 0).sum().item()),
                "generated_tokens": batch_generated,
                "batch_elapsed_ms": round(batch_elapsed_ms, 3),
                "tokens_per_s": round(batch_generated * 1000 / batch_elapsed_ms, 3)
                                if batch_elapsed_ms > 0 else None,
                "status": "ok",
                "error": None,
            })
        except Exception as exc:  # 单批失败不影响其他批
            message = f"{type(exc).__name__}: {exc}"
            warnings.append(f"batch {chunk[0].request_id} 失败：{message}")
            failed_elapsed_ms = (time.perf_counter() - batch_started) * 1000
            batch_records.append({
                "batch_id": batch_index,
                "request_ids": [r.request_id for r in chunk],
                "size": len(chunk),
                "padded_length": None,
                "padding_tokens": None,
                "generated_tokens": 0,
                "batch_elapsed_ms": round(failed_elapsed_ms, 3),
                "tokens_per_s": None,  # 失败批次不计算吞吐
                "status": "error",
                "error": message,
            })
            results[chunk[0].request_id] = Result(
                request_id=chunk[0].request_id, status="error",
                error=message + "\n" + traceback.format_exc(limit=3),
                stop_reason="error", finish_reason="error",
                batch_id=batch_index, batch_elapsed_ms=failed_elapsed_ms,
            )
            for req in chunk[1:]:
                results[req.request_id] = Result(
                    request_id=req.request_id, status="missing", error="同批失败，未取得输出",
                    stop_reason="error", finish_reason="error",
                    batch_id=batch_index, batch_elapsed_ms=failed_elapsed_ms,
                )

    ordered = [results.get(r.request_id) or Result(r.request_id, "missing", error="无结果") for r in reqs]
    return {
        "config": {
            "max_new_tokens": max_new_tokens,
            "use_chat_template": use_chat_template,
            "precision": config.get("precision"),
            "capture_events": capture,
            "event_mode": mode,
        },
        "cache_enabled": cache_enabled,
        "batch_size": batch_size,
        "event_source": actual_source,
        "sync_total_ms": round(sync_total_ms, 3),
        "warnings": warnings,
        "batch_checks": batch_checks,
        "batches": batch_records,
        "results": ordered,
    }
