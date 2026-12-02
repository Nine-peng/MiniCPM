# M0 Windows 环境准备

适用机器：local-laptop-01，Windows x86-64 / Python 3.12 / NVIDIA GPU。此文只覆盖环境，模型生成验收另行完成。

在两个仓库的共同父目录（本机为 `D:\Homework\COA project`）运行，虚拟环境不进入任何 Git 仓库：

```powershell
python -m venv .venv-m0
```

如果 ensurepip 因临时目录权限失败，保留已创建的环境，使用工作区临时目录重试：

```powershell
New-Item -ItemType Directory -Force .m0-setup/tmp | Out-Null
$env:TEMP = Join-Path $PWD '.m0-setup/tmp'
$env:TMP = $env:TEMP
.\.venv-m0\Scripts\python.exe -m ensurepip --upgrade --default-pip
```

使用官方 CUDA wheel；不需要激活脚本、不改 PowerShell 执行策略，也不依赖全局 pip：

```powershell
.\.venv-m0\Scripts\python.exe -m pip install 'https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl#sha256=fbde8f6a9ec8c76979a0d14df21c10b9e5cab6f0d106a73ca73e2179bc597cae' --index-url https://pypi.org/simple
.\.venv-m0\Scripts\python.exe -m pip install -r MiniCPM/course/requirements-m0-lock.txt --index-url https://pypi.org/simple
.\.venv-m0\Scripts\python.exe -m pip check
.\.venv-m0\Scripts\python.exe MiniCPM/course/scripts/check_environment.py
```

检查脚本会输出 JSON 并以非零退出码报告失败；FP32/FP16 GPU 运算与 CPU 精确参考值比较，INT8/NF4 小层检查设备、有限值、形状及相对误差。这些量化层使用 synthetic 输入，不是 MiniCPM 模型生成或质量评测。

`requirements-m0.txt` 列出四个直接依赖；`requirements-m0-lock.txt` 记录全部实际安装版本，并用带 SHA256 的官方 URL 替换本机 torch wheel 路径（仅 Windows x86-64 / CPython 3.12）。

2026-12-01 本机上述 GPU 检查和 pip check 均已通过。实际版本、环境结果及故障记录见资料仓库 `docs/environment-A.md` 和 `logs/M0-A-loader.md`。通过此检查仍须继续完成真实模型的 FP16/INT8/NF4 加载与生成，不能提前将 M0 标为通过。
