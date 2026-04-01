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
    fs_hz: float = 40e9
    num_subbands: int = 4
    sf: int = 31
    bits_per_frame: int = 2**14
    tx_power_w: float = 0.02
    rx_aperture_gain: float = 1.0
    visibility_km: float = 5.0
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

    @classmethod
    def from_dict(cls: Type[T], raw: Dict[str, Any]) -> T:
        keys = {f.name for f in fields(cls)}
        payload = {k: v for k, v in raw.items() if k in keys}
        if "constants" in payload and isinstance(payload["constants"], dict):
            payload["constants"] = PhysicalConstants(**payload["constants"])
        cfg = cls(**payload)
        cfg._auto_derive_sampling()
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

    def _auto_derive_sampling(self) -> None:
        self.fs_hz = self.symbol_rate_baud * self.samples_per_symbol * self.sf


def build_default_config() -> SystemConfig:
    cfg = SystemConfig()
    _apply_env_overrides(cfg)
    cfg._auto_derive_sampling()
    return cfg


def _apply_env_overrides(cfg: SystemConfig) -> None:
    env_map: dict[str, tuple[str, type]] = {
        "FSO_CFG_RB_BPS": ("rb_bps", float),
        "FSO_CFG_OVERSAMPLING": ("oversampling", int),
        "FSO_CFG_DISTANCE_M": ("distance_m", float),
        "FSO_CFG_NUM_SUBBANDS": ("num_subbands", int),
        "FSO_CFG_SF": ("sf", int),
        "FSO_CFG_BITS_PER_FRAME": ("bits_per_frame", int),
        "FSO_CFG_TX_POWER_W": ("tx_power_w", float),
        "FSO_CFG_RX_APERTURE_GAIN": ("rx_aperture_gain", float),
        "FSO_CFG_VISIBILITY_KM": ("visibility_km", float),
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
    print(f"Fs = {cfg.fs_hz / 1e9:.2f} Gsps")
    print(f"Samples/frame = {cfg.frame_samples}")
    rng = np.random.default_rng(cfg.rng_seed)
    print("RNG sanity sample:", rng.normal(size=3))
