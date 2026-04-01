# FSO O-ISAC Simulation

本仓库提供两类入口脚本：

- `scripts/simulate.py`：全链路仿真（按 Phase 执行，可指定输出目录、是否生成图表等）
- `scripts/automation_scans.py`：自动化扫描实验（距离 / `Cn2` / SNR / 多维网格扫描等）

更完整的用法说明见：`simulation_guide.md`。

---

## 运行环境

- Python 3.10+（推荐）
- 依赖：见 `requirements.txt`

---

## 安装与运行（Windows / PowerShell）

在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

全链路仿真（使用根目录 `simulate_config.json` 的默认设置）：

```powershell
python scripts/simulate.py
```

指定输出目录：

```powershell
python scripts/simulate.py --outdir outputs\runA
```

不生成图表（更快，只看数值/CSV）：

```powershell
python scripts/simulate.py --outdir outputs\runB --no-plots
```

运行多维扫描示例：

```powershell
python scripts/automation_scans.py --scan-config scan_config_3d_example.json --no-show
```

---

## 产物说明

脚本生成的图表/CSV/报告建议统一放在 `outputs/`（仓库默认已忽略该目录以及常见 `phase*.png/csv`、`final_report.md` 等产物）。

