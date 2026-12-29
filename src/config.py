"""YAML configuration loader for LF-DVE."""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import yaml

from .modules.dynamic_det import SGDMOSConfig
from .modules.ground_seg import UGSegConfig
from .modules.velocity_est import VelocityConfig

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _build_dataclass(cls, section: dict | None):
    if not section:
        return cls()
    valid = {f.name for f in fields(cls)}
    kwargs = {}
    for k, v in section.items():
        if k not in valid:
            raise KeyError(f"Unknown {cls.__name__} field: {k}")
        kwargs[k] = tuple(v) if isinstance(v, list) else v
    return cls(**kwargs)


def load_config(path: str | Path | None = None):
    """Load pipeline and module configs from a YAML file."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return {
        "pipeline": dict(raw.get("pipeline") or {}),
        "ug_seg": _build_dataclass(UGSegConfig, raw.get("ug_seg")),
        "sg_dmos": _build_dataclass(SGDMOSConfig, raw.get("sg_dmos")),
        "velocity": _build_dataclass(VelocityConfig, raw.get("velocity")),
    }
