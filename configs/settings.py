from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import os
from pathlib import Path
from typing import Any, Dict, Type, TypeVar

import numpy as np

try:
    import yaml
except Exception:  # pragma: no cover - optional dependency at runtime
    yaml = None


T = TypeVar("T", bound="SystemConfig")


@dataclass
class PhysicalConstants:
    c: float = 299_792_458.0
    wavelength_m: float = 1550e-9
    refractive_index_structure_default: float = 1e-14
    q_e: float = 1.602176634e-19
    k_b: float = 1.380649e-23
    temperature_k: float = 300.0


@dataclass
class SystemConfig:
    rb_bps: float = 10e9
    oversampling: int = 4
    distance_m: float = 1000.0
    # ── 硬件采样率约束 ──
    # fs_hz = 40 GHz 对应商用 DAC/ADC 物理采样率（30–60 GHz 典型范围）。
    # m-CAP 4 子带并行频分复用后，等效复合采样率为 160 GHz：
    #     fs_equivalent = fs_hz × num_subbands
    # 该等效采样率是全局硬约束 —— 当 SF 增大时采样率不可调，
    # 只能降低 rb_bps 以满足 Nyquist 条件：
    #     rb_bps ≤ 2 × fs_equivalent / (sps × sf)
    fs_hz: float = 40e9
    num_subbands: int = 4
    sf: int = 7
    preamble_sf: int = 31
    adaptive_sf_enabled: bool = True
    sf_selection_table: dict = field(default_factory=lambda: {
        0.05: 1,
        0.1: 3,
        0.3: 7,
        1.0: 15,
        float("inf"): 31,
    })
    bits_per_frame: int = 2**14
    tx_power_w: float = 0.02
    rx_aperture_gain: float = 1.0
    rx_aperture_diameter_m: float = 0.05
    dual_moment_enabled: bool = False
    synthesis_timing_jitter_enabled: bool = False
    synthesis_timing_jitter_samples: float = 3.0
    visibility_km: float = 5.0
    geometric_gain: float = 0.20  # geometric coupling: 0.005(wide) – 0.70(tracked); 0.20 = −7 dB moderate beam
    cn2: float = 1e-14
    srrc_rolloff: float = 0.2
    srrc_span_symbols: int = 8
    equalizer_mode: str = "mmse"
    rng_seed: int = 42
    constants: PhysicalConstants = field(default_factory=PhysicalConstants)

    @property
    def symbol_rate_baud(self) -> float:
        return self.rb_bps / 2.0

    @property
    def samples_per_symbol(self) -> int:
        return self.oversampling

    @property
    def chip_rate_hz(self) -> float:
        return self.symbol_rate_baud * self.sf

    @property
    def frame_symbols(self) -> int:
        return self.bits_per_frame // 2

    @property
    def frame_samples(self) -> int:
        return self.frame_symbols * self.samples_per_symbol * self.sf

    @property
    def fs_equivalent_hz(self) -> float:
        """m-CAP 等效复合采样率 = 物理 fs × 子带数（4 子带并行 FDM）"""
        return self.fs_hz * self.num_subbands

    @property
    def fs_waveform_hz(self) -> float:
        """m-CAP 复合波形实际采样率 = symbol_rate × sps × sf.

        这是 m-CAP 调制器输出的复合信号在时域上的采样率。
        恒等于 frame_samples / frame_duration。
        注意：该值恒 ≤ fs_equivalent_hz（由 _apply_fs_constraint 保证）。
        """
        return self.symbol_rate_baud * self.samples_per_symbol * self.sf

    @property
    def max_achievable_rb_bps(self) -> float:
        """在固定 fs_hz 约束下，当前 SF/spS 能支持的最大比特率 (bps)。

        Nyquist 条件:  fs_equivalent ≥ symbol_rate × sps × sf
                    = (rb_bps/2) × sps × sf
          ⇒  rb_bps ≤ 2 × fs_equivalent / (sps × sf)
        """
        return 2.0 * self.fs_equivalent_hz / (self.samples_per_symbol * self.sf)

    @classmethod
    def from_dict(cls: Type[T], raw: Dict[str, Any]) -> T:
        keys = {f.name for f in fields(cls)}
        payload = {k: v for k, v in raw.items() if k in keys}
        if "constants" in payload and isinstance(payload["constants"], dict):
            payload["constants"] = PhysicalConstants(**payload["constants"])
        cfg = cls(**payload)
        cfg._apply_fs_constraint()
        return cfg

    @classmethod
    def from_file(cls: Type[T], path: str | Path) -> T:
        p = Path(path)
        if p.suffix.lower() == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
        elif p.suffix.lower() in {".yaml", ".yml"}:
            if yaml is None:
                raise ImportError("PyYAML is required to load YAML config files.")
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        else:
            raise ValueError(f"Unsupported config format: {p.suffix}")
        return cls.from_dict(raw)

    def _apply_fs_constraint(self) -> None:
        """从固定采样率硬约束推导并钳位比特率。

        fs_hz 是物理 DAC/ADC 采样率（默认 40 GHz），不可被 rb_bps 或 SF 反向推导。
        当 SF 增大或 sps 增大时，只能降低 rb_bps 以避免欠采样。

        Nyquist 约束:
            fs_equivalent ≥ (rb_bps/2) × sps × sf
          ⇒ rb_bps ≤ 2 × fs_equivalent / (sps × sf)
        """
        max_rb = self.max_achievable_rb_bps
        if self.rb_bps > max_rb:
            old_rb_gbps = self.rb_bps / 1e9
            self.rb_bps = max_rb
            new_rb_gbps = max_rb / 1e9
            import warnings
            warnings.warn(
                f"rb_bps={old_rb_gbps:.2f} Gbps 在 SF={self.sf}, fs={self.fs_hz/1e9:.0f} GHz "
                f"(等效 {self.fs_equivalent_hz/1e9:.0f} GHz) 下违反 Nyquist 约束，"
                f"已自动降至 {new_rb_gbps:.2f} Gbps "
                f"(最大 = 2×{self.fs_equivalent_hz/1e9:.0f} GHz / "
                f"({self.sf}×{self.samples_per_symbol}) = {new_rb_gbps:.2f} Gbps)"
            )


def build_default_config() -> SystemConfig:
    cfg = SystemConfig()
    _apply_env_overrides(cfg)
    cfg._apply_fs_constraint()
    return cfg


def _parse_bool(v: str) -> bool:
    return v.lower() in ("true", "1", "yes")


def _apply_env_overrides(cfg: SystemConfig) -> None:
    env_map: dict[str, tuple[str, type | str]] = {
        "FSO_CFG_FS_HZ": ("fs_hz", float),
        "FSO_CFG_RB_BPS": ("rb_bps", float),
        "FSO_CFG_OVERSAMPLING": ("oversampling", int),
        "FSO_CFG_DISTANCE_M": ("distance_m", float),
        "FSO_CFG_NUM_SUBBANDS": ("num_subbands", int),
        "FSO_CFG_SF": ("sf", int),
        "FSO_CFG_PREAMBLE_SF": ("preamble_sf", int),
        "FSO_CFG_ADAPTIVE_SF_ENABLED": ("adaptive_sf_enabled", _parse_bool),
        "FSO_CFG_BITS_PER_FRAME": ("bits_per_frame", int),
        "FSO_CFG_TX_POWER_W": ("tx_power_w", float),
        "FSO_CFG_RX_APERTURE_GAIN": ("rx_aperture_gain", float),
        "FSO_CFG_RX_APERTURE_DIAMETER_M": ("rx_aperture_diameter_m", float),
        "FSO_CFG_DUAL_MOMENT_ENABLED": ("dual_moment_enabled", _parse_bool),
        "FSO_CFG_SYNTHESIS_TIMING_JITTER_ENABLED": ("synthesis_timing_jitter_enabled", _parse_bool),
        "FSO_CFG_SYNTHESIS_TIMING_JITTER_SAMPLES": ("synthesis_timing_jitter_samples", float),
        "FSO_CFG_VISIBILITY_KM": ("visibility_km", float),
        "FSO_CFG_GEOMETRIC_GAIN": ("geometric_gain", float),
        "FSO_CFG_CN2": ("cn2", float),
        "FSO_CFG_SRRC_ROLLOFF": ("srrc_rolloff", float),
        "FSO_CFG_SRRC_SPAN_SYMBOLS": ("srrc_span_symbols", int),
        "FSO_CFG_EQUALIZER_MODE": ("equalizer_mode", str),
        "FSO_CFG_RNG_SEED": ("rng_seed", int),
    }
    for env_key, (attr, caster) in env_map.items():
        raw = os.environ.get(env_key)
        if raw is None:
            continue
        setattr(cfg, attr, caster(raw))

    const_map: dict[str, tuple[str, type]] = {
        "FSO_CONST_C": ("c", float),
        "FSO_CONST_WAVELENGTH_M": ("wavelength_m", float),
        "FSO_CONST_REFRACTIVE_INDEX_STRUCTURE_DEFAULT": ("refractive_index_structure_default", float),
        "FSO_CONST_Q_E": ("q_e", float),
        "FSO_CONST_K_B": ("k_b", float),
        "FSO_CONST_TEMPERATURE_K": ("temperature_k", float),
    }
    for env_key, (attr, caster) in const_map.items():
        raw = os.environ.get(env_key)
        if raw is None:
            continue
        setattr(cfg.constants, attr, caster(raw))


if __name__ == "__main__":
    cfg = build_default_config()
    print("FSO O-ISAC default configuration")
    print(f"Rb = {cfg.rb_bps / 1e9:.2f} Gbps")
    print(f"Fs (物理 DAC) = {cfg.fs_hz / 1e9:.2f} GHz")
    print(f"Fs (等效复合) = {cfg.fs_equivalent_hz / 1e9:.2f} GHz")
    print(f"Fs (实际波形) = {cfg.fs_waveform_hz / 1e9:.2f} GHz")
    print(f"最大可支持 Rb = {cfg.max_achievable_rb_bps / 1e9:.2f} Gbps")
    print(f"Samples/frame = {cfg.frame_samples}")
    rng = np.random.default_rng(cfg.rng_seed)
    print("RNG sanity sample:", rng.normal(size=3))
