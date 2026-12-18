from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def load_cfg(ds: str) -> dict:
    with open(ROOT / "configs/data" / f"{ds}.yaml") as f:
        return yaml.safe_load(f)


def interim(ds: str) -> Path:
    p = ROOT / "data/interim" / ds
    p.mkdir(parents=True, exist_ok=True)
    return p


def processed(ds: str) -> Path:
    p = ROOT / "data/processed" / ds
    p.mkdir(parents=True, exist_ok=True)
    return p
