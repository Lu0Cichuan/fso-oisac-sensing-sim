# FSO O-ISAC 调用指南（两步完整仿真）

本指南目标是把项目调用流程固定成两步：

1. 修改 `simulate_config.json` 调参  
2. 运行 `python scripts/simulate.py`

只要配置文件完整，后续不需要再改脚本代码。

---

## 1. 两步调用（推荐默认流程）

### 第一步：修改配置

编辑 `simulate_config.json`：

- `steps`: 控制要执行的阶段
- `outdir`: 输出目录
- `no_plots` / `fail_fast`: 运行策略
- `system`: 通信与接收核心参数
- `constants`: 物理常量

### 第二步：执行仿真

```bash
python scripts/simulate.py
```

脚本会自动读取 `simulate_config.json`，并把参数传递给各 Phase 脚本。

---

## 2. 配置优先级（避免混淆）

`scripts/simulate.py` 的最终生效优先级：

1. CLI 参数（例如 `--distance-m 1200`）
2. `simulate_config.json`
3. `configs/settings.py` 默认值

如果你遵循“两步流程”，建议只改 `simulate_config.json`，CLI 保持空。

---

## 3. 分层模块说明（做什么、看哪里）

### L0：流程编排层

- `scripts/simulate.py`
  - 负责解析 config、注入环境变量、按顺序运行 Phase。
  - 不做物理算法，仅做调度与流程控制。

### L1：阶段脚本层（可直接运行）

- `scripts/phase1_awgn_dsss.py`: AWGN 下 DSSS 基线 BER
- `scripts/phase2_mcap_spectrum.py`: m-CAP 子带频谱验证
- `scripts/phase3_turbulence_stats.py`: Gamma-Gamma 湍流统计
- `scripts/phase4_sensing_demo.py`: 感知演示（闪烁指数、ToF、衰减）
- `scripts/phase4_cn2_calibration.py`: `Cn2` 反演标定
- `scripts/phase4_sensing_heatmap.py`: 感知误差热力图
- `scripts/phase5_integration.py`: 端到端链路（通信+感知）
- `scripts/phase5_monte_carlo_ber.py`: Monte-Carlo BER
- `scripts/phase5_core_data_table.py`: 核心数据汇总表
- `scripts/export_final_report.py`: 生成最终报告

### L2：算法模块层（核心功能）

- `src/transmitter/dsss.py`: 比特映射、PN 生成、扩频
- `src/transmitter/mcap.py`: m-CAP 子带调制
- `src/channel/fso_channel.py`: 衰减 + 湍流 + 噪声信道
- `src/receiver/mcap.py`: m-CAP 解调回芯片流
- `src/receiver/sync_equalize.py`: 同步 + 块均衡（`clip`/`mmse`）
- `src/receiver/demod.py`: 解扩与硬判决
- `src/sensing/estimators.py`: 感知指标估计

### L3：配置层

- `configs/settings.py`
  - `SystemConfig` / `PhysicalConstants`
  - 支持从环境变量覆盖参数（由 `simulate.py` 统一注入）

---

## 4. `simulate_config.json` 参数对照表（变量名、类型、作用）

### 4.1 顶层字段

- `steps` (`list[str]`)
  - 可选值：`phase1, phase2, phase3, phase4_demo, phase4_cn2, phase4_heatmap, phase5, phase5_mc, phase5_table, report`
- `outdir` (`str`)
  - 输出目录
- `no_plots` (`bool`)
  - `true` 时不保存图（加速）
- `fail_fast` (`bool`)
  - `true` 时任一步失败即停止

### 4.2 `system` 字段（映射 `SystemConfig`）

- `rb_bps` (`float`): 通信速率（bps）
- `oversampling` (`int`): 过采样倍数
- `distance_m` (`float`): 链路距离（m）
- `num_subbands` (`int`): m-CAP 子带数
- `sf` (`int`): DSSS 扩频因子
- `bits_per_frame` (`int`): 每帧比特数
- `tx_power_w` (`float`): 发射功率（W）
- `rx_aperture_gain` (`float`): 接收口径增益
- `visibility_km` (`float`): 能见度（km）
- `cn2` (`float`): 湍流强度 `Cn2`
- `srrc_rolloff` (`float`): SRRC 滚降系数
- `srrc_span_symbols` (`int`): SRRC 脉冲跨度（符号数）
- `equalizer_mode` (`str`): 接收均衡模式，`"clip"` 或 `"mmse"`
- `rng_seed` (`int`): 随机种子

### 4.3 `constants` 字段（映射 `PhysicalConstants`）

- `c` (`float`): 光速
- `wavelength_m` (`float`): 工作波长（m）
- `refractive_index_structure_default` (`float`): 默认折射率结构常数
- `q_e` (`float`): 元电荷
- `k_b` (`float`): 玻尔兹曼常数
- `temperature_k` (`float`): 温度（K）

---

## 5. 关键输入/输出类型（便于二次调用）

### 发射侧

- `bits_to_qpsk(bits: np.ndarray[int8]) -> np.ndarray[complex]`
- `dsss_spread(qpsk_symbols: np.ndarray[complex], pn_chips: np.ndarray[int8], sf: int) -> np.ndarray[complex]`
- `mcap_modulate_subbands(...) -> tuple[np.ndarray[float], np.ndarray[float]]`

### 信道侧

- `apply_fso_channel(tx_waveform: np.ndarray, ..., snr_db: float) -> tuple[np.ndarray, np.ndarray]`
  - 返回 `(rx_waveform, turbulence_gain)`

### 接收侧

- `mcap_demodulate_to_chips(...) -> np.ndarray[complex]`
- `sync_and_equalize_mcap_dsss(...) -> (timing_phase, chip_offset, g_hat, pre_syms_rx, pre_syms_rx_eq, chips_rx)`
- `extract_and_equalize_data_chips(...) -> np.ndarray[complex]`
- `dsss_despread(...) -> np.ndarray[complex]`
- `qpsk_hard_demod(...) -> np.ndarray[int8]`

---

## 6. 与当前配置文件的一一对照（现状）

当前 `simulate_config.json` 已包含完整常用字段，且与代码一致，特别是：

- 已包含 `system.equalizer_mode = "mmse"`
- 默认 `steps` 为全流程（含报告）
- 默认输出目录为 `outputs/default_run`

因此你现在已经满足“两步调用”目标：  
改配置 -> 运行 `python scripts/simulate.py`。

---

## 7. 常见调用模板

### 全流程（推荐）

```bash
python scripts/simulate.py
```

### 只看通信 BER（端到端）

把 `steps` 改为：

```json
["phase5", "phase5_mc", "phase5_table"]
```

然后运行：

```bash
python scripts/simulate.py
```

### 仅生成报告（已完成仿真后）

把 `steps` 改为：

```json
["report"]
```

然后运行：

```bash
python scripts/simulate.py
```

---

## 8. 建议的稳定使用规范

- 日常批量仿真：固定通过 `simulate_config.json` 控制，不混用 CLI。
- 做 AB 对比：复制一份配置文件，改 `outdir` 与关键参数（如 `cn2/sf/equalizer_mode`）。
- 结果复现：固定 `rng_seed`，并保留配置快照。

---

## 9. 多维扫描（可选）

如需进行二维/三维参数联合扫描（例如 `distance_m × cn2 × snr_db`），使用：

```bash
python scripts/automation_scans.py --scan-config scan_config_3d_example.json --no-show
```

其中 `scan_config_3d_example.json` 可直接复制修改，作为扫描配置模板。

断点续跑与并行：

```bash
python scripts/automation_scans.py --scan-config scan_config_3d_example.json --resume --max-workers 4 --no-show
```

断点机制说明（重要）：

- 自定义多维扫描的断点以 `<scan_name>_state.jsonl` 为准，CSV 仅为导出物。
- 如遇意外中断，重新运行同一 `--scan-config` 并加 `--resume` 即可自动跳过已完成网格点。
- 若你修改了 `axes` 或 `trials_per_point/seed`，脚本会检测到“配置指纹不一致”并拒绝 resume，避免误跳过导致数据混入。

