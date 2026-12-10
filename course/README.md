# MiniCPM 端侧推理优化 · 课程实验

M1配置交接和版本快照工具见[运行准备指南](m1-run-guide.md)。本机性能E00已完成，不重复执行；质量模板因520个回答全部格式无效退回草案，先修[回答协议](m1-quality-format-issue.md)。2026-12-10起独立环境复跑暂缓，不作为M1阻塞项。

本目录用于计算机组成原理课程项目，保留仓库上游实现和说明。M0三种精度九组与评审已完成，M1统一入口、性能实测与B自测交付已接入。M1尚需质量协议修复、指标处理结论和Git/验收收尾；资料仓库 `docs/m1-tasks.md` 为当前清单。安装说明见[environment-setup.md](environment-setup.md)，集成来源及边界见[m1-a-handoff.md](m1-a-handoff.md)。

## 目录

```text
course/
  configs/       模型、后端、测量参数模板及冻结实验配置
  src/           本组适配、量化、缓存和批处理实现
  scripts/       环境、运行、校验和统计入口
  benchmarks/    冒烟输入与性能工作负载说明
  tests/         正确性及测量口径检查
  results/       本地输出（默认忽略，精选数据归档至资料仓库）
```

## 开始工作

1. 先阅读[统一实验方案](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/experiment-plan.md)。本组各自在自己的机器完成实验，每组优化前后必须在同机、相同控制条件下测量，报告按机器分组。`local-laptop-01` 是[已登记机器](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/environment-A.md)之一；其他机器使用[环境模板](https://github.com/Nine-peng/minicpm-course-docs/blob/main/templates/environment.md)登记，不跨机器混算收益。组合优化需在一台机器上另测基线与组合结果。
2. 按实际硬件选定模型完整 ID/revision，核验许可及后端兼容性。初步提出的 0.5B/1B、4-bit/8-bit 均为待验证选项。
3. 复制 [配置模板](configs/experiment.example.json)，填写空值并记录依赖版本。模板不是现成运行配置。
4. 先实现单请求基线及正确性检查，再分别推进量化、缓存和批处理。
5. 每次实验记录核心 commit、配置校验值、完整命令、环境及原始重复样本，归档至[资料仓库](https://github.com/Nine-peng/minicpm-course-docs)。

M0 已通过，当前执行 [M1 任务清单](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/m1-tasks.md)。全项目职责与阶段见 [team-plan](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/team-plan.md)，技术候选与接口见 [技术选型](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/selection-and-assignments.md)，提交与合并操作见 [协作指南](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/member-guide.md)。正式基线和优化测量在后续 M1–M3 完成，不要求 M0 一次交付全部实现。

## 边界与复现

- 已验证的环境安装命令及精确依赖见 [environment-setup.md](environment-setup.md)；FP16 运行与 B 接入见 [fp16-handoff.md](fp16-handoff.md)，M0 选型已冻结；M1 正式输入/质量集另行冻结。
- INT4/INT8 需落实到具体量化算法、格式、权重来源和校准方法；跨后端结果单独分组。
- 开关现有 KV Cache 用于机制对照；自研优化需相对默认开启缓存的基线证明效果。
- `benchmarks/prompts.smoke.jsonl` 是自编冒烟输入，只用于加载/输出检查，不用于宣称质量得分。
- 对上游提交 PR 时只提炼适合上游的改动与测试，避免将全部课程资料一并提交。

## 本地检出说明

本次网络传输不稳定，初始化使用浅克隆及稀疏检出：根目录、`docs/` 下 Markdown、部署说明与 `course/` 可用，其他上游文件仍在 Git 版本树中，未在本地展开。这不是文件删除。

网络稳定后，在本仓库执行 `git -c http.version=HTTP/1.1 sparse-checkout disable` 获取完整工作树；需要完整历史时再执行 `git fetch --unshallow origin`。这些命令会下载额外资源。当前基于 `f4293a1a7bde05d1acce99488235792615fc241b` 初始化。

上游代码、模型、数据各自遵守原许可；课程模板不改变上游授权。
