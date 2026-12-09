# M1 运行准备与正式配置交接

更新：2026-12-10。A的准备工具复用C的配置契约，只绑定代码版本与输入/配置，不加载模型。真正运行调用 `course.scripts.run_experiment`。**性能E00已完成，旧validation不重复；下一次仅处理质量协议修复。独立环境复跑暂缓，不作为M1阻塞项。**

## 配置的状态

| 文件 | 用途 | 当前是否允许运行 |
| --- | --- | --- |
| configs/m1-e00.validation.json | 已实测的三条输入与 B 事件配置 | 可准备新的 validation；已有证据无变化不重跑 |
| configs/m1-e00.performance.json | 已完成的96条输入、2预热+5正式轮性能配置 | 已有结果，当前不重复运行 |
| configs/m1-e00.quality.json | 已执行但520个回答全部格式无效的质量配置 | 已退回draft_not_runnable，先修协议 |
| configs/m1-e00.performance.draft.json | 性能候选，2轮预热/5轮重复、目标输入128/512/1024 | 不允许，输入和测法未冻结 |
| configs/m1-e00.quality.draft.json | 独立质量候选，0轮预热/1轮完整遍历 | 不允许，数据与评分未冻结 |
| configs/m1-e00.draft.json | 早期综合讨论稿 | 保留历史，不用于执行 |

历史草案不等于当前正式配置。现有B采用token写入后的StoppingCriteria与CUDA Event，结束统一同步；已有实测证据，C暂把token指标保留为诊断。准备工具不替代指标口径确认。当前可报告同步调用耗时/吞吐与内存，未测指标由C说明限制、A确认。

## B/C交接后，A如何生成正式配置

1. C现已交付固定输入和来源/哈希，性能部分不重新准备。质量修订继续保留request_id、prompt、reference_answer、subject与来源许可；参考答案不进入prompt。
2. C先交固定3–5题配置及回答/评分协议，A确认后再冻结520题质量全量。现有ceval_option_accuracy是NFKC后的严格选项匹配，不能事后在解释中随意搜字母；新增协议见[m1-quality-format-issue.md](m1-quality-format-issue.md)。token指标优先离线处理既有JSONL，不为补字段自动增加GPU实验。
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

当前先等C提交质量小样本修订，不执行旧质量模板或重跑已完成性能。小样本通过、质量规则重新冻结后，再将准备命令模板改为新质量配置；environment-notes填写当次接电、电源模式、后台负载等实际条件，不沿用上面的准备示例。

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

新增质量运行单独准备目录，保留旧失败记录及原始字节/SHA256，不覆盖历史版本。独立安装/另一成员独立复现暂缓、未执行；不为演示命令重跑任何模型。只有新机器、影响运行行为的环境/代码变化或证据异常时补受影响部分，实际优化仍需同机基线。
