# 实现目录

待选型后按需建立 `baseline/`、`quantization/`、`kv_cache/`、`batching/` 和公共测量模块。优先复用上游接口，避免复制整套推理实现。

每项实现需注明参考基线、可控制变量、输出字段和限制。模型加载/生成与测量逻辑分开，以便同口径比较。

## 推理入口 `inference.py`（M1 默认路径）

`run_inference(model, tokenizer, requests, config, cache_enabled=True, batch_size=1)`：

- 直接接收 `load_model()` 返回的 model/tokenizer，不复制加载或量化代码。
- M1 默认：`cache_enabled=True`、`batch_size=1`、`do_sample=False`、非思考 chat template。
- 每请求返回 `request_id / status / text / prompt_tokens / generated_tokens / stop_reason`；
  量化等后续配置复用同一入口，不另写分支。
- 事件：`ttft_ms / request_latency_ms / decode_tokens_per_s / event_source / token_events`。
  无可靠事件时为 `None`，`event_source="none"`，不伪造指标。
- 诊断计时：`elapsed_ms` 从进入 `run_inference` 起**累计**，一次调用含多个批次时包含之前批次；
  `batch_elapsed_ms` 只含本批（编码+生成）。两者都只用于排查，不是正式计时来源。
  不得拿 `elapsed_ms` 当基线数据。B 的 `request_latency_ms` 是从输入就绪到末 token 的事件口径；
  当前 C 仍把 B 的 token 指标保存为诊断值，顶层正式指标为空，须完成契约后才能纳入正式统计。
- `stop_reason` 取值 `eos / max_new_tokens / empty / error / unknown`；生成 token 数包含终止
  token，不含输入与 EOS 之后的批量补齐。

```python
from course.src.model_loader import load_model
from course.src.inference import Request, run_inference

model, tokenizer, meta = load_model(cfg)          # cfg 为完整配置（含 device/model_id/revision）
payload = run_inference(
    model, tokenizer,
    [Request("smoke-001", "请用一句话解释计算机中的缓存有什么作用。")],
    {"max_new_tokens": 128, "use_chat_template": True},
    cache_enabled=True, batch_size=1,
)
result = payload["results"][0]
print(result.stop_reason, result.generated_tokens, result.ttft_ms, result.decode_tokens_per_s)
```

事件由一个 `logits_processor` 回调记录，只读 scores、不改变采样；使用
`capture_events=False` 可关闭。针对性检查见 `course/tests/test_inference_events.py`。

2026-12-08 借机验证补充：B 3ed7508 的回调位于 token 选择之前，使用未经逐事件
CUDA 同步的主机时间戳。回调兼容性和事件计数已实测通过，但上述原始 ttft/latency/decode
数值尚不能作为正式指标。统一 runner 将其保存在 `b_token_diagnostics`，标记
`diagnostic_only`；正式指标继续为空。B/C 确认事件时点与同步口径后再启用正式统计。
