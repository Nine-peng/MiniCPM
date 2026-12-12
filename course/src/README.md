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
- 诊断计时：`elapsed_ms` 从进入 `run_inference` 起**累计**，batch>1 时包含之前批次；
  `batch_elapsed_ms` 只含本批（编码+生成）。两者都只用于排查，不是正式计时来源。
  正式请求延迟用 `request_latency_ms`，不得拿 `elapsed_ms` 当基线数据。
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

## 组批与长度分桶 `batching/planner.py`（M2 E04/E05）

```python
from course.src.batching import measure_prompt_lengths, plan_batches, prepare_plan

plan = prepare_plan(tokenizer, prompts, batch_size=2, order="length")  # 测长 + 组批，成本分两段记录
payload = run_inference(model, tokenizer, requests, cfg,
                        batch_size=2, batch_plan=[[reqs[i].request_id for i in batch] for batch in plan.batches])
```

- `plan.measure_ms` / `plan.plan_ms` / `plan.prepare_ms`（= 两者之和）：E05 必须把完整准备成本计入端到端。
- `payload["batches"]` 每批一条记录：成员、`padded_length`、`padding_tokens`、批生成 token 数、`batch_elapsed_ms`、`tokens_per_s`、`status`/`error`。
- 失败批次也保留记录：`batch_id`、成员、错误，`tokens_per_s=None`；同批请求的 `batch_id` 仍标记归属，不丢样本。
- `Result.batch_id` 标记请求所属批次；结果始终按输入顺序返回，分桶只改变执行分组。
