"""Lightweight run log writers for HumanoidMimic scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def append_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    out_path = Path(path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    out_path = Path(path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
