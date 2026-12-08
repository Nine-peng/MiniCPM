# M1 运行准备与正式配置交接

2026-12-08。A 的准备工具复用 C 的配置契约，只做代码版本绑定与输入/配置归档，不加载模型，不另写测量循环。真正运行仍调用 `course.scripts.run_experiment`。

## 配置的状态

| 文件 | 用途 | 当前是否允许运行 |
| --- | --- | --- |
| configs/m1-e00.validation.json | 已实测的三条输入与 B 事件配置 | 可准备新的 validation；已有证据无变化不重跑 |
| configs/m1-e00.performance.draft.json | 性能候选，2轮预热/5轮重复、目标输入128/512/1024 | 不允许，输入和测法未冻结 |
| configs/m1-e00.quality.draft.json | 独立质量候选，0轮预热/1轮完整遍历 | 不允许，数据与评分未冻结 |
| configs/m1-e00.draft.json | 早期综合讨论稿 | 保留历史，不用于执行 |

正式草案中的capture_events=null表示尚未决定，不能当成已选择关闭事件。现有B回调为未逐步GPU同步的token选择前时间戳，只能作为诊断；本工具不修正该实现，也不将它变成已验收指标。

## B/C交接后，A如何生成正式配置

1. C提供固定输入文件、source_id、source_version、license、preprocessing、输入SHA256。性能输入需保存固定模板后的实际token长度；质量输入每条需含id/request_id、prompt、answer。
2. B/C明确事件和指标口径；共同确定轮次、线程/RSS设置、停止规则及观测开销。质量草案暂用当前C唯一支持的strip_exact_match（仅strip后完全相等）；若任务需要答案抽取、别名或其他评分，先由C扩展实现，不能直接给开放问答套完全匹配。
3. 以草案另存正式文件，补齐全部必填项，真实确认后改status=frozen、pending_agreement=[]。保留原草案，不能只是清空待办就声称已经冻结。模板中的code_commit只是其来源版本，准备工具会绑定执行代码实际HEAD。
4. 使用下方工具生成独立运行目录；模型、生成参数、输入哈希和来源保持原值。运行条件由执行人提供，工具不声称已核实接电或后台负载。

## 不运行模型的准备命令

以下示例使用已可运行的validation模板，**只生成快照**。在核心仓库根目录执行，复用现有环境。另一成员替换解释器路径和machine_id即可，不需要为整理配置重装环境。

```powershell
$python = "D:\Homework\COA project\.venv-m0\Scripts\python.exe"
$bundle = "course/results/m1-validation-" + (Get-Date -Format "yyyyMMdd-HHmmss")
& $python -X utf8 -m course.scripts.prepare_m1_run course/configs/m1-e00.validation.json `
  --output-dir $bundle --machine-id local-laptop-01 `
  --environment-notes "Preparation only; no model run; power and background load not controlled."
if ($LASTEXITCODE -ne 0) { throw "准备失败；保留现场，不覆盖旧目录" }
```

产物：config.json（实际HEAD和机器条件）、inputs.jsonl（原始字节）、template.source.json（模板原始字节）、preparation.json（哈希、解释器/库版本和准备记录）。复制整个目录后，配置中的输入相对路径仍然有效。

只检查course/src、course/scripts和当前依赖清单是否有未提交改动；不因旧logs或资料文档阻断。环境清单来自安装元数据，**不等于干净环境安装验证**。输出目录存在即拒绝，包括上次中断留下的目录。

## 真正需要运行时

正式输入与方法未冻结前，不执行正式性能/质量任务。冻结后将准备命令的模板改为对应正式配置，environment-notes填写当次接电、电源模式、后台负载及其他实际条件，不沿用上面的准备示例。

准备后不要切换提交、修改代码/快照或更换环境；发生变化就生成新目录。工具绑定的是准备时HEAD，不是运行时的持续监控。测量前按既有说明设置HF_HOME、离线缓存、TEMP/TMP。

```powershell
& $python -X utf8 -m course.scripts.run_experiment "$bundle/config.json" --output "$bundle/records.jsonl" *> "$bundle/console.log"
$runExit = $LASTEXITCODE
$runExit | Set-Content -Encoding UTF8 "$bundle/exit-code.txt"
if ($runExit -ne 0) { throw "运行失败：$runExit；保留失败记录" }
& $python -X utf8 -m course.scripts.validate_m1_records "$bundle/records.jsonl"
if ($LASTEXITCODE -ne 0) { throw "校验失败" }
& $python -X utf8 -m course.scripts.summarize_m1_records "$bundle/records.jsonl" > "$bundle/summary.json"
if ($LASTEXITCODE -ne 0) { throw "汇总失败" }
```

性能和质量分别准备目录、分别运行，原始失败保留；后续归档进资料仓库时保留原始字节与SHA256。安装验证与另一成员独立运行复现合并安排。当前本机已有两轮针对不同实现的validation证据，不为演示命令再跑一次。
