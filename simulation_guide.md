# FSO O-ISAC 仿真用法指南

本项目提供两个主要入口脚本：

- `scripts/simulate.py`：用于全链路仿真流程控制（按 Phase 分步执行，可配置输入参数、控制是否生成图表、统一输出目录）。
- `scripts/automation_scans.py`：用于自动化扫描实验（距离、`Cn2`、`SF`-SNR 扫描等），并输出图表与 CSV/误差指标。

---

## 1. 全链路仿真入口：`scripts/simulate.py`

### 1.1 参数优先级（重要）

当你希望通过命令行或配置文件控制仿真参数时，最终生效的优先级为：

1. 命令行参数（CLI）
2. 根目录 `simulate_config.json` 中的配置
3. 代码默认值（`configs/settings.py` 中的默认 SystemConfig）

其中 `simulate_config.json` 是可选文件：如果不存在，则只使用 CLI（若未提供则使用默认值）。

### 1.2 默认配置文件：`simulate_config.json`

项目根目录已有 `simulate_config.json`，用于定义默认的：

- `steps`：默认执行哪些 Phase 步骤
- `outdir`：默认输出目录
- `no_plots` / `fail_fast`：控制是否生成图与失败策略
- `system` / `constants`：关键链路参数（距离、湍流强度、能见度等）

你可以直接编辑它来改“默认场景”；之后命令行只需传 `--steps`、`--outdir` 或少量覆盖参数即可。

### 1.3 可执行步骤（`--steps`）

`--steps` 支持以下选项（逗号分隔执行顺序）：

- `phase1`
- `phase2`
- `phase3`
- `phase4_demo`
- `phase4_cn2`
- `phase4_heatmap`
- `phase5`
- `phase5_mc`
- `phase5_table`
- `report`

> 说明：例如 `report` 会读取前面生成的指标/数据并汇总生成 `final_report.md`。

### 1.4 基本命令（全链路）

使用根目录默认 `simulate_config.json` 的设置，直接跑默认步骤：

```bash
python scripts/simulate.py
```

也可以显式指定输出目录：

```bash
python scripts/simulate.py --outdir outputs/runA
```

### 1.5 控制是否生成图表（加速/只看数值）

使用 `--no-plots` 禁用保存图片（仍会打印数值输出）：

```bash
python scripts/simulate.py --outdir outputs/runB --no-plots
```

> 入口内部会通过环境变量控制各阶段脚本的保存行为（例如：`FSO_SAVE_PLOTS=0`）。

### 1.6 覆盖关键系统参数（距离、湍流强度等）

以下 CLI 参数会覆盖 `simulate_config.json` / 默认值，并通过环境变量注入到仿真配置层（全链路生效）。

- 链路距离与湍流强度：
  - `--distance-m <m>`
  - `--cn2 <值>`
- 能见度（路径损耗）：
  - `--visibility-km <km>`
- 波长（物理常数）：
  - `--wavelength-m <m>`
- 扩频因子（SF）：
  - `--sf <int>`
- 接收端均衡模式：
  - `--equalizer-mode <clip|mmse>`
- 每帧比特数：
  - `--bits-per-frame <int>`
- 随机种子：
  - `--rng-seed <int>`

此外还有扩展系统参数可覆盖：

- `--rb-bps <bps>`（比特率）
- `--oversampling <int>`（过采样）
- `--num-subbands <int>`（m-CAP 子带数）
- `--tx-power-w <W>`（发射功率）
- `--rx-aperture-gain <gain>`（接收口增益）
- `--srrc-rolloff <alpha>`
- `--srrc-span-symbols <span_symbols>`

示例：只跑感知 demo + 湍流统计，并指定链路参数：

```bash
python scripts/simulate.py \
  --steps phase3,phase4_demo \
  --outdir outputs/param1 \
  --distance-m 1500 \
  --cn2 5e-14 \
  --visibility-km 2.5 \
  --no-plots
```

### 1.7 失败策略（`--fail-fast`）

如果你希望任意一步失败就立即停止整个流程：

```bash
python scripts/simulate.py --fail-fast --steps phase1,phase2,phase3,phase4_cn2
```

---

## 2. 单独仿真某一环节

你可以只执行某几个 Phase 步骤，例如：

### 2.1 只做 Phase 1（AWGN 下 QPSK-DSSS，BER vs SNR）

```bash
python scripts/simulate.py --steps phase1 --outdir outputs/p1
```

### 2.2 只做 Phase 2（m-CAP 频谱验证）

```bash
python scripts/simulate.py --steps phase2 --outdir outputs/p2
```

### 2.3 只做 Phase 4（`Cn2` 标定 + 生成感知热力图）

```bash
python scripts/simulate.py --steps phase4_cn2,phase4_heatmap --outdir outputs/p4
```

### 2.4 只做 Phase 5 端到端集成 + Monte-Carlo

```bash
python scripts/simulate.py --steps phase5_mc,phase5_table,report --outdir outputs/p5
```

---

## 3. 自动化扫描入口：`scripts/automation_scans.py`

该脚本现支持两种模式：

1. 兼容旧版任务扫描（`--task`）  
2. 新增配置驱动的多维扫描（`--scan-config`）

### 3.1 兼容模式（旧任务）

- `--task`
  - `1`：距离扫描（500m 到 1500m，步长 1m），输出测距曲线与 MSE/最大误差
  - `2`：`Cn2` 扫描（`1e-15` 到 `1e-13`，对数网格 25 点），输出 BER vs `Cn2`
  - `3`：三个 SF 下 SNR 扫描（-20 到 20，步长 1），输出 BER-SNR-SF 曲线并估计扩频增益
  - `all`：一次跑完 1/2/3
- `--outdir`：输出目录
- `--no-show`：不切换到交互绘图后端（适合后台/批量跑）

示例：

```bash
python scripts/automation_scans.py --task all --outdir outputs/automation_all --no-show
```

### 3.2 多维扫描模式（新）

- `--scan-config <json_path>`：读取扫描配置文件并执行多维网格扫描
- `--resume`：断点续跑（以 `<scan_name>_state.jsonl` 为准跳过已完成网格点；CSV 仅为导出物）
- `--max-workers <int>`：并行 worker 数（覆盖配置文件）

支持 1D/2D/3D（及更高维）扫描，结果输出：

- `<scan_name>_results.csv`（每个网格点的 BER 指标）
- 1D 曲线图 / 2D 热力图 / 3D 切片热力图（按维度自动生成）

示例（3D：距离 × `Cn2` × SNR）：

```bash
python scripts/automation_scans.py --scan-config scan_config_3d_example.json --no-show
```

`scan_config_3d_example.json` 字段说明：

- `scan_name` (`str`)：扫描名（输出文件前缀）
- `outdir` (`str`)：输出目录
- `seed` (`int`)：随机种子
- `trials_per_point` (`int`)：每网格点试验次数
- `max_workers` (`int`)：并行 worker 数（1 表示串行）
- `resume` (`bool`)：是否自动断点续跑（以 `<scan_name>_state.jsonl` 为准跳过已完成点）
- `checkpoint_every` (`int`)：每完成多少个网格点就导出一次 CSV（CSV 为导出物；断点以状态日志为准）
- `retry_failed` (`int`)：失败点最大重试次数（0 表示不限制；N 表示失败达到 N 次后跳过）
- `allow_resume_mismatch` (`bool`)：是否允许“配置指纹不一致”仍继续 resume（默认 `false`；不建议开启）
- `ber_threshold` (`float`)：图中 BER 参考阈值
- `metrics` (`list[str]`)：保留字段，默认 BER 统计指标
- `axes` (`list[dict]`)：扫描轴列表
  - `name`: 轴名（如 `distance_m` / `cn2` / `snr_db`）
  - 三种取值方式：
    - 显式列表：`"values": [4, 6, 8]`
    - 线性网格：`"mode": "linspace", "start": 500, "stop": 1500, "num": 5`
    - 对数网格：`"mode": "logspace", "start_exp": -15, "stop_exp": -13, "num": 5`

---

## 4. 产物与输出位置

1. `scripts/simulate.py` 的所有图/CSV/最终报告默认都写入你指定的 `--outdir`。
2. `scripts/automation_scans.py` 会把各任务产物写入它的 `--outdir`。

当你运行 `report` 步骤时，会在输出目录生成：

- `final_report.md`

以及其依赖的图表/指标（例如 Phase 4/5 的 CSV 和 PNG）。

---

## 5. 建议的工作流

1. 先编辑/确认 `simulate_config.json` 中的系统参数（距离、`Cn2`、能见度、SF 等）。
2. 用 `scripts/simulate.py` 只跑对应 Phase 验证链路可用性（可用 `--no-plots` 加速）。
3. 确认无误后再跑 `automation_scans.py` 做成体系的扫描图与误差指标。
4. 最后运行 `scripts/simulate.py --steps report` 或直接在步骤列表里包含 `report` 生成答辩用 `final_report.md`。

