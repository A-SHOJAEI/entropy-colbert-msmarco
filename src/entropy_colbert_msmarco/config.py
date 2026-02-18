from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    for k in ["paths", "data", "training", "experiments", "evaluation"]:
        if k not in cfg:
            raise KeyError(f"Missing required config section: {k}")

    paths = cfg["paths"]
    paths["raw_dir"] = str(Path(paths["raw_dir"]).resolve())
    paths["processed_dir"] = str(Path(paths["processed_dir"]).resolve())
    paths["artifacts_dir"] = str(Path(paths["artifacts_dir"]).resolve())

    Path(paths["raw_dir"]).mkdir(parents=True, exist_ok=True)
    Path(paths["processed_dir"]).mkdir(parents=True, exist_ok=True)
    Path(paths["artifacts_dir"]).mkdir(parents=True, exist_ok=True)

    return cfg


def dump_json(data: Dict[str, Any], out_path: str | Path) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
