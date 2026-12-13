# MiniCPM端侧推理优化 · 课程实验

2026-12-13：M0–M3已完成，当前进行[M4最终材料交付](https://github.com/Nine-peng/minicpm-course-docs/blob/docs/m4-tasks/docs/m4-tasks.md)。默认使用已有记录和图表，不重新跑模型或旧测试。旧M1文档中的质量修复待办是历史任务，v3协议及M2/M3评估已经完成。

## 代码与结果入口

| 路径 | 作用 |
| --- | --- |
| `src/model_loader.py`、`src/quantization/` | FP16/INT8/NF4共享加载与实际量化证据校验 |
| `src/inference.py`及批次计划模块 | B推理、缓存开关、请求/批次映射与长度分桶 |
| `scripts/run_experiment.py` | C配置校验、运行、同步计时、记录与评分 |
| `scripts/compare_e06.py` | 从既有JSONL离线比较E06与索引参考 |
| `configs/` | 配置模板及参考索引；模板不等于实际运行快照 |
| `benchmarks/` | 输入及数据说明；smoke不代替正式96条/520题 |
| `tests/` | 实现及契约用例；整理报告无需重跑全套 |
| `results/` | 本地输出，默认忽略；精选证据归档资料仓库 |

已确认结果见[M2报告](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/m2-results-and-metrics.md)、[M3报告](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/m3-results-and-metrics.md)及[M3运行归档](https://github.com/Nine-peng/minicpm-course-docs/tree/main/logs/m3-e06/20261213)。正式吞吐按C每个物理批次一次的同步调用耗时计算；B批耗时及token事件是诊断数据。正式TTFT、纯解码吞吐及独立请求延迟未测。

## 读取现有结果与离线比较

M3性能/质量目录均已保存配置、records.jsonl、compare_e06.json、环境、退出码及SHA256清单。阅读这些文件无需GPU或下载模型。

只有需要重新生成比较输出时，才在核心仓库根目录、原Python环境执行以下命令。脚本读取现有JSONL，不启动模型；默认参考索引为course/configs/m3-e06.references.json，资料仓库位于相邻目录。

```powershell
$python = '..\.venv-m0\Scripts\python.exe'
$docs = '..\minicpm-course-docs'
& $python -B -m course.scripts.compare_e06 "$docs/logs/m3-e06/20261213/performance/records.jsonl" --docs-root $docs
& $python -B -m course.scripts.compare_e06 "$docs/logs/m3-e06/20261213/quality/records.jsonl" --docs-root $docs
```

输出至终端，不覆盖历史统计。按实际位置调整路径；仅阅读报告无需执行。归档操作队列脚本仅作为来源证据，不应直接重跑。

## 环境、版本与新运行边界

- 安装见[environment-setup.md](environment-setup.md)，硬件及依赖见[环境记录](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/environment-A.md)。模型/tokenizer固定openbmb/MiniCPM5-1B revision `ac83f813ba7da263c51a9f3ec37c2072597e54af`。NF4为权重量化，计算dtype是FP16。
- M3实际执行SHA为`f5fa6eaf2ee9d145c706b4a795582ace7067e5f9`，合并到main的SHA为`d4bd4ade5e90e181946f18fa31cede8e7390aba4`。后续文档提交不改变原始运行SHA，不将合并SHA写回历史JSONL。
- 性能96条、64新token上限、2预热+5正式轮；质量固定520题v3受限单选、每题1个选项token。E06为NF4/cache on/batch=2/original；质量严重偏向A，不泛化为通用质量保持。
- M4默认不新增实验。确有新需求时，按实际代码/机器另存冻结配置和新输出目录，保留旧记录；不能直接用含旧SHA或旧路径的快照启动新运行，不能仅改标签绕过门禁。
- 独立机器复现未执行，读取现成记录不代表独立复现；不为报告额外重装环境。同机相同协议才可比较，不跨机器混算收益。

## 本地检出与协作

部分本地检出曾使用浅克隆及稀疏检出，未展开的上游目录不表示被删除。工作确实需要时再扩展检出和历史，阅读资料及离线比较无需下载全部上游文件。

分工见[team-plan](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/team-plan.md)。A统一最终审阅，B/C交各自材料，不重复互审。上游贡献仅提炼独立可复用改动，组内PR不等于已向OpenBMB提交。代码、模型及数据分别遵守原许可。
