# MiniCPM 端侧推理优化 · 课程实验

本目录用于计算机组成原理课程项目，保留仓库上游实现和说明。当前只提供目录与配置模板，尚未安装实验依赖、选择模型或实现推理基准。

## 目录

```text
course/
  configs/       模型、后端、测量参数模板及冻结实验配置
  src/           本组适配、量化、缓存和批处理实现
  scripts/       环境、运行、统计等复现入口（待实现）
  benchmarks/    冒烟输入与性能工作负载说明
  tests/         正确性及测量口径检查（待实现）
  results/       本地输出（默认忽略，精选数据归档至资料仓库）
```

## 开始工作

1. 先阅读[统一实验方案](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/experiment-plan.md)。本组各自在自己的机器完成实验，每组优化前后必须在同机、相同控制条件下测量，报告按机器分组。`local-laptop-01` 是[已登记机器](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/environment.md)之一；其他机器使用[环境模板](https://github.com/Nine-peng/minicpm-course-docs/blob/main/templates/environment.md)登记，不跨机器混算收益。组合优化需在一台机器上另测基线与组合结果。
2. 按实际硬件选定模型完整 ID/revision，核验许可及后端兼容性。初步提出的 0.5B/1B、4-bit/8-bit 均为待验证选项。
3. 复制 [配置模板](configs/experiment.example.json)，填写空值并记录依赖版本。模板不是现成运行配置。
4. 先实现单请求基线及正确性检查，再分别推进量化、缓存和批处理。
5. 每次实验记录核心 commit、配置校验值、完整命令、环境及原始重复样本，归档至[资料仓库](https://github.com/Nine-peng/minicpm-course-docs)。

本组 A 彭丽诚（组长）负责共享加载、量化与集成协调，B 童晓涵负责缓存、批处理与联合推理，C 张抒唱负责统一评测、统计和报告。推荐主线为 MiniCPM5-1B + Transformers/PyTorch + bitsandbytes，待 M0 验证；B 直接复用 A 的加载对象，C 用公共驱动测量单项与 E06 联合配置。所有人各自提交代码、日志和章节，实际贡献以证据为准。详见[修订选型与分工](https://github.com/Nine-peng/minicpm-course-docs/blob/main/docs/selection-and-assignments.md)。

## 边界与复现

- 当前不提供猜测性的安装版本或运行命令；模型和后端冻结后补齐脚本及依赖锁定。
- INT4/INT8 需落实到具体量化算法、格式、权重来源和校准方法；跨后端结果单独分组。
- 开关现有 KV Cache 用于机制对照；自研优化需相对默认开启缓存的基线证明效果。
- `benchmarks/prompts.smoke.jsonl` 是自编冒烟输入，只用于加载/输出检查，不用于宣称质量得分。
- 对上游提交 PR 时只提炼适合上游的改动与测试，避免将全部课程资料一并提交。

## 本地检出说明

本次网络传输不稳定，初始化使用浅克隆及稀疏检出：根目录、`docs/` 下 Markdown、部署说明与 `course/` 可用，其他上游文件仍在 Git 版本树中，未在本地展开。这不是文件删除。

网络稳定后，在本仓库执行 `git -c http.version=HTTP/1.1 sparse-checkout disable` 获取完整工作树；需要完整历史时再执行 `git fetch --unshallow origin`。这些命令会下载额外资源。当前基于 `f4293a1a7bde05d1acce99488235792615fc241b` 初始化。

上游代码、模型、数据各自遵守原许可；课程模板不改变上游授权。
