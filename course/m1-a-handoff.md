# M1 A 加载与环境交接

当前状态（2026-12-10）：M0已通过；本机E00性能完成（192预热+480正式），质量520题回答格式全部无效、待修协议。B的1a9fd3e已接入并核验；无需重跑CUDA/M0/旧validation/性能。C先交3–5题修订配置给A，确认后只补质量全量；指标优先离线整理，未测限制由A确认。独立安装/另一成员独立复现暂缓、未执行，不作为M1阻塞项。当前任务以资料仓库 `docs/m1-tasks.md` 为准，质量问题见 [说明](m1-quality-format-issue.md)。以下旧日期段落作为历史保留，其中旧复现待办不再生效。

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

## 2026-12-04 集成补充

准备分支现已接入 B 的已测适配版 inference.py/smoke_inference.py（来源 429527c）及 C 的 validate_records.py/test_validate_records.py（来源 c7abb956）。B 的远端 de13e12 仍是较早代码，不能覆盖已测适配。A 新增 normalize_m0_evidence.py 完成归档格式转换，不执行模型。

九组真实证据按实际批次转换后 21/21 通过 C 的字段及日志路径校验，24 条请求完整保留。C 的程序仅接受 M0、32-token 冒烟配置；M1 正式测量入口与 token 事件仍待 B/C 提供。本次只做字段接口衔接，不宣称完成 M1 运行联调。

后续全组共用一次 M1 validation。新环境安装验证与另一成员独立复现合并安排；只有接口/行为变化、异常或缺少证据时才增加针对性检查。

## 2026-12-08：统一入口已完成一次真实联调

- 运行代码为 C 分支提交 `9b71a91a90a07ed023e1dc4a2240deb2aae99e9d`，已包含主线 A/B 加载推理；未修改运行代码。
- 新增可运行的 `course/configs/m1-e00.validation.json`：三条既有输入、1轮预热+1轮验证、FP16/cache on/batch=1、上限128、线程1、RSS间隔10 ms。正式草案保持不可运行。
- 实测 run_id 为 `d63570a9063e4e89a11dcb91974f593c`；6/6请求成功，C 校验和汇总通过，汇总只含3条 validation。C 的5项契约测试通过。
- 完整证据见资料仓库 `logs/m1-validation/20261208/README.md`；操作命令见 `docs/reproduction.md`。code_commit 固定实际执行9b71a91；本配置随后才入库，不把后续提交追记成运行版本。
- 同步计时覆盖完整 B 调用；加载/probe在调用前、warmup另标。RSS是进程采样峰；GPU allocated/reserved包含驻留权重。TTFT、解码吞吐、单独请求延迟为空，不将 call_wall_ms 改名冒充。
- 下一步：C 提供正式性能/质量输入与评分；B/C 确认事件和指标口径；冻结配置后 A 跑正式 E00，再安排另一成员一次独立安装与复现。不重新做 M0 九组或本轮同样联调。

## 2026-12-08：B token事件借机验证补充

已接入B提交3ed7508，实际执行代码d2d9abca9656aa4c3cf15ed39dd67eb186988900。m1-e00.validation.json现在显式capture_events=true并绑定该SHA；旧配置原样保留在资料logs/m1-validation/20261208/config.executed.json。新的6条请求全部成功，294个事件与生成数匹配，输出及停止与先前记录一致。证据在资料logs/m1-b-events-validation/20261208/README.md。

B回调位于token选择前且无逐事件GPU同步；runner新增b_token_diagnostics完整保存原始值，正式TTFT/解码吞吐/请求延迟仍为空。下一步由B/C确认和实现可靠口径；本轮兼容性通过不意味着正式事件计时已验收。
