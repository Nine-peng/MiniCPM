# M3 A 准备交接

2026-12-12；基于已合并 M2 的 `dd75d6b4d8153a79ecd44e93fd0bc6e8631efe4c`。

本次只有配置草案、参考绑定和量化证据校验，未改变加载/推理/计时路径，未执行模型。C 继续负责 M3/E06 契约、runner、记录和比较入口，B 负责组合路径说明及必要修复。

## 给 C 的接口与文件

- `configs/m3-e06-nf4-batch2.performance.json`、`.quality.json` 为 A 提供的参数草案。请在此基础上完善契约，不另起不同参数版本；仍保持 `draft_not_runnable`、`code_commit=null`，由 A 集成后冻结。
- `configs/m3-e06.references.json` 保存五条已验收参考的路径、run_id、执行 SHA、原始哈希及配置/版本快照；路径相对资料仓库根目录，不是当前机器绝对路径。
- 性能主参考为 E04 FP16/batch=2；质量主参考为 E01 NF4/batch=1。其余参考通过索引关联，不覆盖主 `baseline_*`。
- **性能 `capture_events=true,event_mode=auto` 与三个历史性能参考一致；质量 `capture_events=false`。** 事件仅作诊断，正式 token 指标继续为空；不能为默认关闭而另跑参考。
- 运行时加载后、计时前调用 `course.src.quantization.e06.validate_e06_loading(config, metadata)`。它严格限定 M3/E06/NF4/cache on/batch=2/original，然后复用已有模块、dtype、设备和 cache probe 校验；不修改原配置。不替代 C 的完整配置契约、现场检查或实际 batch 验证。
- `experiment_variable="quantization_and_batching"` 为本次组合建议值，由 C 在 E06 契约中明确接受。质量候选门槛至少123/520且无效/失败为0，写进 A 冻结记录，不改评分协议。
- 现有 `measurement/m2.py` 尚不支持 E06；新适配须保留旧记录/路径，并在实际加载分支调用上述门禁。不要仅把 E06 重标为 E01 运行。

## 给 B 的范围

从当前 main 或包含该 main 的任务分支开发；沿用 `prepare_batches` 与现有失败批次记录，不直接覆盖成旧分支的 `prepare_plan`。提供 NF4/batch=2 与 v3 每行受限选项的组合说明；已通过且无改动的 EOS/请求映射等用例不重跑。新增联通由 A 接齐 C 后统一执行。

## 已完成的离线核对

```powershell
python -B -m unittest course.tests.test_e06_loading -v
python -B -m course.scripts.check_e06_references --docs-root ../minicpm-course-docs
```

新增4个CPU测试通过。五条原始参考哈希与已归档值一致，输入字节与同口径配置匹配；已有 NF4 元信息可通过新门禁（168 个量化模块），这是历史证据检查，不是新 E06 模型验证。没有重跑旧全套测试或 GPU。

A 仍待接收 B/C 交付，统一审阅差异、绑定执行 SHA 和实际现场条件，然后一次组合联通及两项正式运行。性能96条×7轮、质量520题×1轮，历史参考均复用。
