# M2 A：E01 初始交付

M1核心合并基点：`407c9c039201d2e7e5bc07d444133d96fbeba365`（PR #7）。M1已完成，不重跑；原性能与质量执行SHA仍按各自记录保留。

## 本次交付

- 四份`configs/m2-e01-{int8,nf4}.{performance,quality}.json`均为不可运行草案。保留96条性能输入/64tokens/2预热+5正式、520题v3质量/1token/1轮。量化为唯一实验变量，绑定各自FP16参考run_id、执行SHA和JSONL哈希。
- 现有`model_loader.py`不改动，复用INT8阈值6.0、不offload；NF4计算FP16、无双量化、uint8存储。它已返回实际模块与设备、浮点dtype、缓存探针和版本信息。
- `src/quantization/e01.py`提供`validate_e01_loading(config, metadata)`，仅核对加载证据，不导入torch或执行模型。设置相符但实际模块/设备不符也拒绝。已用历史INT8/NF4加载元信息各168个量化模块离线核对，无新GPU验证。

## C接入位置

在M2 runner的`load_model(cfg)`之后、正式请求计时之前调用：

```python
from course.src.quantization.e01 import validate_e01_loading

model, tokenizer, metadata = load_model(cfg)
if cfg['phase'] == 'M2' and cfg['experiment_id'] == 'E01':
    loading_check = validate_e01_loading(cfg, metadata)
```

将原始`metadata`与`loading_check`保存在load记录。核对失败写load错误并结束该配置，不能开始正式测量。该函数不取代C的配置/记录校验器，不应绕过M1仍限定E00的入口；M2扩展应保留旧记录兼容。

新增草案字段`expected_quantization`用于核对，不会覆盖loader参数；`experiment_variable`、`baseline_run_id`、`baseline_code_commit`和`baseline_records_sha256`用于可追溯比较。当前字段方案交C接入，集成前由A确认。

运行准备必须在新快照中绑定实际执行commit与现场环境，不能把本次开发基点填成未来执行版本。当前code_commit为null、status为draft_not_runnable，须待C入口及A配置冻结后才能解锁。性能保持capture_events=true以便与旧E00观测路径比较；质量保持false，不用单token质量运行计算性能收益。

## 已做和待做

只运行新增CPU校验测试与历史加载证据核对，没有新增GPU实验。下一步是C完成M2契约/runner接入，A检查新差异和可比条件，做一次必要的小样本联通，再执行INT8/NF4正式性能及质量。旧FP16参考条件满足时复用；否则只补受影响参考。

质量结果必须保留A/B/C/D分布和固定分母；当前v3基线偏向A，不能将格式有效等同于量化质量可接受。质量解释/可接受范围在正式量化测量前登记，不按结果事后挑阈值。

## 2026-12-11：正式运行前的基线匹配检查

新增`course.scripts.check_e01_reference`：只读取E01草案、实际输入字节和已归档M1记录，调用C既有离线校验器检查参考记录，并核对run_id、执行SHA、JSONL哈希及可比配置字段。它不解锁草案、不加载模型、不替代C的M2运行契约，也不证明现场温度/供电/环境或新代码测量路径一致。

在核心仓库根目录使用现有环境，例如：

```powershell
..\.venv-m0\Scripts\python.exe -B -m course.scripts.check_e01_reference `
  course/configs/m2-e01-int8.performance.json `
  ../minicpm-course-docs/data/raw/m1-e00/20261209/performance/records.jsonl

..\.venv-m0\Scripts\python.exe -B -m course.scripts.check_e01_reference `
  course/configs/m2-e01-int8.quality.json `
  ../minicpm-course-docs/logs/m1-quality-v3-full/20261210/full520.jsonl
```

NF4使用相应配置路径。`--output 新文件.json`可保存结果，拒绝覆盖。退出0只表示文件与配置匹配，报告中的execution_authorized_by_this_check始终false。四份当前草案已经检查通过，报告保存在资料logs/m2-e01-reference-check/20261211；无需每次打开项目重复执行，配置或参考有变化时再检查。

新增4项CPU测试通过，覆盖机器/负载/观测差异、错误来源哈希/运行ID、旧质量协议拒绝及不修改草案。没有新增GPU运行；正式E01仍等待C接入和执行前冻结。
