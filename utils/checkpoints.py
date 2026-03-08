"""Lightweight checkpoint helpers for HumanoidMimic scripts."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


def make_run_dir(root: str | Path, algo: str) -> Path:
    """Create a timestamped run directory under the given root."""
    root_path = Path(root).expanduser().resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root_path / f"{algo}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_yaml_snapshot(path: str | Path, payload: dict[str, Any]) -> None:
    out_path = Path(path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)


def serialize_builder_cfg(builder_cfg: Any) -> dict[str, Any]:
    if not is_dataclass(builder_cfg):
        raise TypeError("builder_cfg must be a dataclass instance")

    data = asdict(builder_cfg)
    if "motion_file" in data:
        data["motion_file"] = str(data["motion_file"])
    return data


def checkpoint_path(run_dir: str | Path, iteration: int | str) -> Path:
    out_dir = Path(run_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"checkpoint_{iteration}.pt"
