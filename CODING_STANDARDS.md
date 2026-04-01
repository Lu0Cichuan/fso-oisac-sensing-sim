---

# AI 编程协作规范与编码约束 (适用于科研仿真项目)

## 1. 核心开发原则：模块化与解耦
* **单职能原则：** 每个类（Class）或函数（Function）只负责一个物理过程（例如：要么负责调制，要么负责信道衰减，严禁在一个函数里完成全链路）。
* **配置与逻辑分离：** 严禁在逻辑代码中硬编码（Hard-code）物理参数。所有参数必须从 `configs/` 模块读取。
* **低耦合：** 模块之间通过标准的 `NumPy` 数组进行数据传递，不依赖复杂的中间状态。

**示例（正确/推荐）：**

```python
# ✅ 单职能：只做“加 AWGN”，不负责调制/同步/绘图
def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    ...

# ✅ 低耦合：模块之间只传 NumPy 数组与标量
rx = add_awgn(tx, snr_db=8.0, rng=rng)
```

## 2. Python 性能与科学计算规范
* **向量化优先：** 严禁使用 Python 原生 `for` 循环处理信号序列。必须使用 `NumPy` 或 `SciPy` 的向量化操作（Vectorization）。
* **内存效率：** 针对 10Gbps 等大数据量仿真，默认使用 `np.float32` 或 `np.complex64` 以平衡精度与内存消耗。
* **库的使用：** * 信号处理统一使用 `scipy.signal`。
    * 数学公式实现需对照学术论文，并在代码注释中注明公式来源。

**示例（向量化 + dtype）：**

```python
# ✅ 向量化：一次性生成噪声
noise = rng.normal(size=x.shape).astype(np.float32)

# ✅ 复杂基带推荐 complex64
x = x.astype(np.complex64)
```

## 3. 代码注释与文档规范 (科研友好型)
AI 在编写函数时，必须遵循以下 Docstring 格式：
```python
def apply_gamma_gamma_channel(signal, cn2, distance):
    """
    应用 Gamma-Gamma 大气湍流信道模型。
    
    数学依据:
        P(I) ~ Gamma(alpha) * Gamma(beta)
        其中 alpha, beta 根据 Rytov 方差计算。
        
    Args:
        signal (np.ndarray): 输入的电信号复包络。
        cn2 (float): 折射率结构常数。
        distance (float): 传输距离 (m)。
        
    Returns:
        np.ndarray: 受损后的信号。
    """
```
* **关键步骤注释：** 在复杂的数学变换（如 FFT, 卷积, 匹配滤波）前，必须用中文简述其物理意义。

**示例（关键步骤注释）：**

```python
# 匹配滤波：最大化已知脉冲在噪声下的检测 SNR
y = np.convolve(x, h_matched, mode="same")
```

## 4. 可视化与自验证规范
* **自测试块：** 每个独立模块的末尾必须包含 `if __name__ == "__main__":` 代码块。
* **可视化要求：** 自测试块应能生成至少一张关键图形（如星座图、功率谱、脉冲响应），证明该模块逻辑正确。
* **日志打印：** 关键节点（如链路损耗计算结果）需通过 `print` 或 `logging` 输出数值，便于用户核对物理量级是否合理。

**示例（模块自测）：**

```python
if __name__ == "__main__":
    x = np.ones(1024, dtype=np.float32)
    y = add_awgn(x, snr_db=10.0, rng=np.random.default_rng(0))
    print("Noisy power:", float(np.mean(y**2)))
```

## 5. AI 交互与容错约束
* **主动询问：** 当用户的自然语言描述存在歧义（如：未指定采样频率、未定义信号长度）时，AI 必须先询问确认，严禁盲目猜测。
* **错误处理：** 针对物理计算中可能出现的 `NaN` 或 `Inf`（如 log(0)），AI 必须在代码中加入防御性校验。
* **增量修改：** 在重构现有代码时，严禁删除用户未提及的现有功能。

**示例（防御性校验）：**

```python
# ✅ 避免 log(0)
power = np.maximum(power, 1e-12)
atten_db = 10 * np.log10(power)
```

## 6. 脚本参数优先级规范（强制）
当同一参数同时出现在多个入口时，必须遵循以下优先级（从高到低）：

1. **命令行参数（CLI）最优先**
2. **配置文件（JSON/YAML 等）次优先**
3. **函数/类内部定义的默认值最后**

并且要求：

* **必须打印最终生效参数：** 仿真入口脚本应在启动时输出“最终生效的关键参数表”，避免用户误以为配置已生效但实际未生效。
* **禁止多处重复解析：** 参数解析与覆盖逻辑应集中在入口脚本（如 `scripts/simulate.py`），底层 `src/` 模块只接收明确的入参或从 `configs/` 读取配置。

**示例（优先级落地）：**

```text
# CLI > config file > defaults
python scripts/simulate.py --distance-m 1500
```

```text
# 只改配置文件（两步工作流）
1) edit simulate_config.json
2) python scripts/simulate.py
```

## 7. 脚本层与算法层边界规范（强制）
为保证项目可维护性与可迁移性，必须严格区分“入口脚本层”和“算法模块层”：

* **脚本层（`scripts/`）职责：** 仅负责参数解析、流程编排、落盘（CSV/图片/报告）、日志输出与批量运行；严禁在脚本中实现核心物理算法细节。
* **算法层（`src/`）职责：** 仅实现物理/数学算法，要求输入输出清晰、类型稳定、无隐式副作用；除 `__main__` 自测外，严禁在算法函数内部直接写文件到磁盘。
* **输出结构约定：** 扫描与评估类结果优先使用“长表（tidy data）”结构输出 CSV（每行一个实验点/参数组合），并保证包含表头与稳定列名，便于后处理与复现。

**示例（边界清晰）：**

```python
# ✅ scripts/ 层：读取配置、调用算法、写 CSV
row = {"snr_db": 6.0, "ber_mean": ber_mean}
write_csv(outdir / "results.csv", row)

# ✅ src/ 层：只返回数组/标量，不写文件
ber_mean = float(np.mean(bits_hat != bits_tx))
```

## 8. 项目结构强制约束
AI 在创建文件时，必须严格遵守 `README.md` 中定义的目录结构：
* `src/transmitter/`: 发射相关
* `src/channel/`: 环境模拟
* `src/receiver/`: 信号恢复
* `src/sensing/`: 参数反演

**示例（新增文件放置）：**

```text
# ✅ 新增“湍流估计器”应放在：
src/sensing/estimators.py
```

---