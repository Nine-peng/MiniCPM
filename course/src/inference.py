"""M0 最小推理入口（B 模块：缓存、批处理、长度分桶及联合推理）。

接口约定见资料仓库 docs/selection-and-assignments.md：

    load_model(config) -> model, tokenizer, meta          # A 负责
    run_inference(model, tokenizer, requests, config)     # B 负责

本模块只做 B 的部分：接收 A 返回的 model/tokenizer，完成单请求与批量生成，
把 cache 开关、batch、request_id 映射和停止原因如实记录下来。
M0 不要求吞吐对比、batch=4、长度分桶或静态缓存。

用法（由 A 在 local-laptop-01 上执行，实现人 = 童晓涵，执行人 = 彭丽诚）：

    from course.src.model_loader import load_model
    from course.src.inference import Request, run_inference

    model, tokenizer, meta = load_model({"precision": "fp16"})
    result = run_inference(
        model, tokenizer,
        [Request("smoke-001", "请用一句话解释计算机中的缓存有什么作用。"),
         Request("smoke-002", "计算 17 加 25，并只输出结果。")],
        config={"max_new_tokens": 32, "use_chat_template": False},
        cache_enabled=True, batch_size=2,
    )
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

# 说明：不在模块顶部 import torch，方便在没有 GPU 依赖的机器上做静态检查。
# 实际推理要求 model/tokenizer 已由 A 的加载入口准备好。


@dataclass
class Request:
    """一个最小推理请求。request_id 用于把输出映射回输入，不能缺失或重复。"""

    request_id: str
    prompt: str
    max_new_tokens: int | None = None


@dataclass
class Result:
    """单个请求的结果。字段名与 C 的记录契约保持一致。"""

    request_id: str
    status: str  # "ok" | "error" | "missing"
    text: str = ""
    prompt_tokens: int = 0
    generated_tokens: int = 0
    finish_reason: str = ""  # "eos" | "max_new_tokens" | ""
    error: str = ""
    elapsed_ms: float = 0.0


def _normalize_requests(requests: Iterable[Any]) -> list[Request]:
    """接受 Request、dict 或 (request_id, prompt) 二元组，统一成 Request。"""
    out: list[Request] = []
    seen: set[str] = set()
    for item in requests:
        if isinstance(item, Request):
            req = item
        elif isinstance(item, dict):
            req = Request(
                request_id=str(item.get("request_id") or item.get("id")),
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
    """decoder-only 批量生成必须左 padding，否则新 token 位置对不齐。"""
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
            )
            for t in texts
        ]
    return tokenizer(list(texts), return_tensors="pt", padding=True, truncation=False)


def _generate(model: Any, inputs: dict[str, Any], max_new_tokens: int, cache_enabled: bool):
    """调用 generate，并把 cache 开关真的传进去。

    不同 transformers 版本对关闭 cache 的参数名不一致：优先 use_cache，
    后端不接受时退回不传该参数，并把情况记录为 warning，而不是静默当作已关闭。
    """
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
    }
    try:
        return model.generate(**inputs, use_cache=cache_enabled, **kwargs), ""
    except TypeError as exc:
        if "use_cache" not in str(exc):
            raise
        return model.generate(**inputs, **kwargs), f"后端不接受 use_cache 参数，cache={cache_enabled} 未生效：{exc}"


def run_inference(
    model: Any,
    tokenizer: Any,
    requests: Iterable[Any],
    config: dict[str, Any] | None = None,
    *,
    cache_enabled: bool = True,
    batch_size: int = 1,
) -> dict[str, Any]:
    """按 batch_size 切分请求执行生成，返回配置快照 + 每请求结果。

    返回结构：
        {
          "config": {...}, "cache_enabled": bool, "batch_size": int,
          "warnings": [...], "results": [Result, ...]
        }
    任何异常都落在对应请求的 Result.error 上，不吞掉整批结果。
    """
    config = dict(config or {})
    max_new_tokens = int(config.get("max_new_tokens", 32))
    use_chat_template = bool(config.get("use_chat_template", False))
    if batch_size < 1:
        raise ValueError("batch_size 必须 >= 1")

    reqs = _normalize_requests(requests)
    _prepare_tokenizer(tokenizer)
    warnings: list[str] = []
    results: dict[str, Result] = {}

    for start in range(0, len(reqs), batch_size):
        chunk = reqs[start : start + batch_size]
        texts = [r.prompt for r in chunk]
        started = time.perf_counter()
        try:
            inputs = _encode(tokenizer, texts, use_chat_template)
            input_len = int(inputs["input_ids"].shape[1])
            output, warn = _generate(
                model,
                inputs,
                max_new_tokens=max(r.max_new_tokens or max_new_tokens for r in chunk),
                cache_enabled=cache_enabled,
            )
            if warn:
                warnings.append(warn)
            elapsed_ms = (time.perf_counter() - started) * 1000

            new_ids = output[:, input_len:]
            prompts_tokens = inputs["attention_mask"].sum(dim=1).tolist()
            for idx, req in enumerate(chunk):
                generated = new_ids[idx]
                results[req.request_id] = Result(
                    request_id=req.request_id,
                    status="ok",
                    text=tokenizer.decode(generated, skip_special_tokens=True),
                    prompt_tokens=int(prompts_tokens[idx]),
                    generated_tokens=int(generated.shape[0]),
                    finish_reason="max_new_tokens"
                    if generated.shape[0] >= (req.max_new_tokens or max_new_tokens)
                    else "eos",
                    elapsed_ms=elapsed_ms,
                )
        except Exception as exc:  # 单批失败不影响其他批
            msg = f"{type(exc).__name__}: {exc}"
            warnings.append(f"batch {chunk[0].request_id} 失败：{msg}")
            results[chunk[0].request_id] = Result(
                request_id=chunk[0].request_id,
                status="error",
                error=msg + "\n" + traceback.format_exc(limit=3),
            )
            for req in chunk[1:]:
                results[req.request_id] = Result(
                    request_id=req.request_id,
                    status="missing",
                    error="同批失败，未取得输出",
                )

    # 按输入顺序输出，便于人工核对 request_id 是否错配
    ordered = [results.get(r.request_id) or Result(r.request_id, "missing", error="无结果") for r in reqs]
    return {
        "config": {
            "max_new_tokens": max_new_tokens,
            "use_chat_template": use_chat_template,
            "precision": config.get("precision"),
        },
        "cache_enabled": cache_enabled,
        "batch_size": batch_size,
        "warnings": warnings,
        "results": ordered,
    }
