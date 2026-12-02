# M0 FP16 入口与 B 接入

2026-12-01，A 在 local-laptop-01 完成固定 MiniCPM5-1B revision 的 FP16 加载及三条生成。只验证功能；INT8/NF4、B 接入、缓存关闭和 batch=2 尚未验收。

## 安装与运行

先按 [环境说明](environment-setup.md) 安装依赖。以下从核心仓库根目录运行，虚拟环境位于父目录 `.venv-m0`；可按自己的机器调整路径。

```powershell
$env:HF_HOME = Join-Path (Split-Path $PWD -Parent) '.hf-cache'
$env:TEMP = Join-Path (Split-Path $PWD -Parent) '.m0-setup/tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:HF_HOME, $env:TEMP, course/results | Out-Null
# 防止 Windows PowerShell 把 Python UTF-8 标准输出按其他编码解码。
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$runId = 'm0-fp16-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
..\.venv-m0\Scripts\python.exe -X utf8 -m course.scripts.smoke_loader `
  --config course/configs/m0-fp16.json `
  --output "course/results/$runId.jsonl" `
  2>&1 | Tee-Object -FilePath "course/results/$runId.console.log"
$runExit = $LASTEXITCODE
Write-Host "Exit code: $runExit"
```

每次使用新 run_id；脚本拒绝覆盖已有 JSONL。以 UTF-8 读取 JSONL，终端 warning 和进度条不代表运行失败。退出码 0、加载记录通过及三个正确 request_id 的生成记录是功能检查条件。人工检查回答质量并保留异常。

## B 使用共享对象

在核心仓库根目录启动 Python 或使用模块入口：

```python
import json
from pathlib import Path
from course.src.model_loader import load_model

config = json.loads(
    Path('course/configs/m0-fp16.json').read_text(encoding='utf-8')
)
model, tokenizer, metadata = load_model(config)
# B 实现自己的 run_inference(model, tokenizer, requests, config)。
# 不再次复制 from_pretrained 或量化加载代码。
```

配置字段见 [m0-fp16.json](configs/m0-fp16.json)。当前仅支持 precision=fp16；全部模型参数必须位于指定 CUDA 设备，浮点参数必须为 torch.float16，否则明确失败。B 的推理函数仍待实现，此处不声称已有可调用 API。

`smoke_loader.py` 只是 A 的最小调用示例。它将输入 `id` 映射到 `request_id`，逐条应用非思考 chat template，缓存开启，确定性生成，最多 32 个新 token；生成 token 数包括终止 token。B 后续负责 padding、缓存关闭和 batch=2 等检查。

## 已知输出与验收边界

- smoke-001：输入 23、生成 28 token；解释基本相关，但有“较 soon 访问”的中英混杂，保留原输出。
- smoke-002：输入 24、生成 2 token；回答 42，提前终止正常。
- smoke-003：输入 21、生成 32 token；达到上限，回答未完整列出三个组件。
- passed 表示执行成功且答案非空，不等于质量正确或性能达标。
- 原始记录在资料仓库 `logs/m0-a-evidence/m0-fp16-20261201-204723/`，汇总见 `logs/M0-A-loader.md`。运行时是起点 HEAD 加未提交文件，归档源文件及 SHA256 可核验对应实现。
- 本次不要求重跑性能实验；B 接入后需独立验证自己的推理入口。C 按组内分工审阅 A，整体 M0 仍待三种精度及组合验证。

## 2026-12-02 更新：三种精度入口

load_model(config) 现已支持 fp16/int8/nf4，返回接口不变。新增 m0-int8.json、m0-nf4.json；INT8 固定 threshold=6、无 CPU offload，NF4 固定 FP16 计算、无双重量化。实际量化模块、非量化模块与单 token Cache dtype 探测写入 metadata，不靠配置名推断成功。

九组实测与 B 脚本在 test/m0-b-local-validation 分支，执行 commit 429527cd6a19521336b51d4bece847f307e4cd9b，包含此前 3360671。B 可把本分支的 loader/configs 合入自己的分支，然后执行：

```powershell
..\.venv-m0\Scripts\python.exe -X utf8 -u -m course.scripts.smoke_inference --precisions fp16,int8,nf4 --out logs/m0-b-smoke-2.jsonl
```

该命令依赖 B 的 smoke_inference.py；A 的本分支不包含 B 的文件。也可在验证分支复现。输出文件必须不存在。三种精度各三组通过；同精度缓存开关、单条/批量共同请求输出一致。九组原始证据见资料仓库 logs/m0-ab-nine-configs/20261202/；本页早前“仅 FP16”描述为历史交接状态，整体 M0 仍需评审。
