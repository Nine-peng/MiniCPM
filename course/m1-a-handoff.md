# M1 A 加载与环境交接（准备稿）

2026-12-04；当前是准备阶段，M0 评审、集成版本、C 的运行入口及正式输入尚待确认。

## 可复用内容

- `course/src/model_loader.py`：复用已验证的 FP16/INT8/NF4 加载实现，本次未修改加载或推理代码。
- `course/requirements-m0-lock.txt` 与 `course/environment-setup.md`：继续引用同一份精确版本清单和 Windows 安装说明，避免维护重复锁文件。2026-12-04 仅比对安装元数据，全部锁定版本一致；这不等于重新安装验证。
- 加载接口为 `load_model(config) -> model, tokenizer, metadata`；必须提供 precision、device、model_id、model_revision、tokenizer_revision。不能仅传 precision。
- 当前准备分支源自 A 的 M0 提交 bcf9eb103bd99f0dc30aa70d56d3bfe097a92881，不是已集成 B/C 的正式运行版本。M0 实际九组运行版本仍为 429527cd6a19521336b51d4bece847f307e4cd9b。

## E00 配置草案

`course/configs/m1-e00.draft.json` 固定已知的 FP16/cuda:0/cache on/batch=1、模型版本、非思考与确定性生成；128-token 上限及 2/5 轮是待确认候选。

该文件是接口讨论材料，不是可运行配置。`status=draft_not_runnable`，正式输入为空；不要传给 M0 smoke_loader 或作为正式 E00 执行。加载器不会检查 status，C 的驱动应拒绝草案、缺失输入或未冻结的正式运行配置。

C 确认接口后再转换为正式配置，不要求 C 为该草案新增一套解析器。正式配置必须绑定实际输入版本/哈希、截断规则、重复单位、评分与计时口径。

## 加载与测量边界

正常请求路径：模型/tokenizer 加载 → 单 token Cache dtype 探测 → 显式预热 → 测量。

- loader 内的探测已存在，属于功能校验；不能算作正式样本，也不能代替 C 的预热。
- 整个 load_model 调用排除在请求延迟之外。如测冷启动，应另行区分下载、加载和探测。
- B 提供真实 token 事件及计数，C 实现计时、同步、内存采样和保存。缺少事件时 TTFT/解码吞吐为空并解释。
- C 明确 RSS 间隔、显存峰值口径（包括驻留权重与否）、线程设置和重复单位；A 不另写计时脚本。

## 本机执行前设置

以下只设置解释器和缓存，不启动模型或性能实验：

```powershell
Set-Location "D:\Homework\COA project\MiniCPM"
$python = "D:\Homework\COA project\.venv-m0\Scripts\python.exe"
$env:HF_HOME = "D:\Homework\COA project\.hf-cache"
$env:HF_HUB_OFFLINE = "1"
$env:TEMP = "D:\Homework\COA project\.m0-setup\tmp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
```

离线模式用于已有缓存的固定版本；新机器首次下载前需移除 HF_HUB_OFFLINE，并按安装/来源说明准备缓存。正式执行命令等待 C 提供，不把规划中的脚本当作现成入口。

## 下一次需要实际执行的检查

1. M0 评审后集成 B/C 的代码；仅对冲突处理或行为修改做必要回归。
2. 在最终依赖冻结后做一次独立环境安装复现，保留现有环境；不因进入 M1 就升级依赖。
3. 使用统一驱动做一次 validation，核验输入、生成、事件和保存；修复后才开始正式 E00。
4. 正式运行前记录当次电源/负载/线程和完整 commit；准备阶段快照不能替代实验环境记录。
