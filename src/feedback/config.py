"""Load settings from config.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    raw: dict[str, Any] = field(default_factory=dict)
    root: Path = PROJECT_ROOT

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    @property
    def db_path(self) -> Path:
        return self.path(self.raw["database_path"])

    @property
    def aspects(self) -> dict[str, dict[str, list[str]]]:
        return self.raw["aspects"]

    @property
    def aspect_names(self) -> list[str]:
        return list(self.raw["aspects"].keys())

    @property
    def thresholds(self) -> dict[str, float]:
        return self.raw["thresholds"]

    @property
    def models(self) -> dict[str, str]:
        return self.raw["models"]

    def staff_names(self) -> list[str]:
        f = self.path(self.raw.get("staff_names_file", "data/staff_names.txt"))
        if not f.exists():
            return []
        return [line.strip() for line in f.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")]


def load_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(raw=raw, root=cfg_path.resolve().parent)
