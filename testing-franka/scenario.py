"""
    @Description: Pick-and-place scenarios: fixed start and target positions for the cube,
                  stored as JSON files in scenarios/ and given in the TABLE frame (cm from
                  the case's near-right corner, see scene.py), so the same numbers can be
                  marked on the real case with a tape measure.

                  JSON format:
                  {
                    "name": "s1_demo",
                    "description": "...",
                    "frame": "table", "units": "cm",
                    "start":  {"x": 43.0, "y": 40.0, "yaw_deg": 0.0},
                    "target": {"x": 6.0,  "y": 38.0}
                  }
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import scene

SCENARIO_DIR = Path(__file__).resolve().parent / "scenarios"
EDGE_MARGIN_CM = 4.0  # cube centre must stay this far inside the case edges


@dataclass
class Scenario:
    name: str
    description: str
    start_cm: tuple       # table frame (cm)
    start_yaw_deg: float
    target_cm: tuple      # table frame (cm)
    path: Path

    @property
    def start_xy(self) -> np.ndarray:   # base frame (m)
        return scene.table_to_base(*self.start_cm)

    @property
    def start_yaw(self) -> float:       # rad
        return np.radians(self.start_yaw_deg)

    @property
    def target_xy(self) -> np.ndarray:  # base frame (m)
        return scene.table_to_base(*self.target_cm)


def available() -> list[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.json"))


def _resolve(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.suffix == ".json" and p.exists():
        return p
    names = available()
    if name_or_path in names:
        return SCENARIO_DIR / f"{name_or_path}.json"
    matches = [n for n in names if n.startswith(name_or_path)]  # e.g. "s2" -> "s2_lateral"
    if len(matches) == 1:
        return SCENARIO_DIR / f"{matches[0]}.json"
    raise ValueError(f"Unknown scenario {name_or_path!r}. Available: {', '.join(names)}")


def load(name_or_path: str) -> Scenario:
    path = _resolve(name_or_path)
    cfg = json.loads(path.read_text())
    if cfg.get("frame", "table") != "table" or cfg.get("units", "cm") != "cm":
        raise ValueError(f"{path.name}: only frame 'table' with units 'cm' is supported")
    sc = Scenario(
        name=cfg.get("name", path.stem),
        description=cfg.get("description", ""),
        start_cm=(float(cfg["start"]["x"]), float(cfg["start"]["y"])),
        start_yaw_deg=float(cfg["start"].get("yaw_deg", 0.0)),
        target_cm=(float(cfg["target"]["x"]), float(cfg["target"]["y"])),
        path=path,
    )
    size_cm = (scene.TABLE_SIZE[0] * 200, scene.TABLE_SIZE[1] * 200)
    for label, (x, y) in (("start", sc.start_cm), ("target", sc.target_cm)):
        if not (EDGE_MARGIN_CM <= x <= size_cm[0] - EDGE_MARGIN_CM
                and EDGE_MARGIN_CM <= y <= size_cm[1] - EDGE_MARGIN_CM):
            raise ValueError(f"{path.name}: {label} ({x}, {y}) cm is not at least "
                             f"{EDGE_MARGIN_CM} cm inside the {size_cm[0]:.0f} x {size_cm[1]:.0f} cm case")
    return sc
