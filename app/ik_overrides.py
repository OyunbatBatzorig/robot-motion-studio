"""The few GMR retargeting settings worth letting a person change, and how they edit GMR's IK config.

GMR keeps, per robot, a JSON file saying (1) how much to scale each part of the human body before matching it to the robot's
proportions and (2) how important it is, per robot link, to match the human's position and orientation. These helpers read the
robot's own defaults and apply a handful of group-level overrides on a COPY, so GMR itself is never modified.
Pure Python (no numpy/mujoco) so both the web app and the `gmr` env scripts can import it.
"""
import json
from pathlib import Path

CFG_DIR = Path.home() / "projects/GMR/general_motion_retargeting/ik_configs"
FILES = {"unitree_g1": "smplx_to_g1.json", "unitree_h1": "smplx_to_h1.json"}

LEGS = ("left_hip", "right_hip", "left_knee", "right_knee", "left_foot", "right_foot")
TORSO = ("pelvis", "spine3")
ARMS = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
HANDS = ("left_elbow", "right_elbow", "left_wrist", "right_wrist")

# key: (label, min, max)
LIMITS = {"scale_legs": (0.5, 1.3), "scale_torso": (0.5, 1.3), "scale_arms": (0.4, 1.3),
          "hands_weight": (0.0, 100.0), "chest_weight": (0.0, 60.0)}


def cfg_path(robot: str):
    f = FILES.get(robot)
    return CFG_DIR / f if f else None


def _mean(vals, default):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else default


def defaults(robot: str):
    """The robot's own GMR values for each setting (None if GMR has no config for it)."""
    p = cfg_path(robot)
    if not p or not p.exists():
        return None
    d = json.loads(p.read_text())
    sc = d["human_scale_table"]
    t2 = d["ik_match_table2"]
    by_human = {v[0]: v for v in t2.values()}
    return {
        "scale_legs": _mean([sc.get(k) for k in LEGS], 0.9),
        "scale_torso": _mean([sc.get(k) for k in TORSO], 0.9),
        "scale_arms": _mean([sc.get(k) for k in ARMS], 0.8),
        "hands_weight": _mean([by_human[k][1] for k in HANDS if k in by_human], 10.0),
        "chest_weight": _mean([by_human[k][2] for k in ("spine3",) if k in by_human], 10.0),
    }


def clean(robot: str, raw: dict) -> dict:
    """Keep only valid keys, clamp to range, and drop values equal to the robot's default (so 'unchanged' stays empty)."""
    dflt = defaults(robot) or {}
    out = {}
    for k, (lo, hi) in LIMITS.items():
        if raw.get(k) is None or k not in dflt:
            continue
        try:
            v = min(hi, max(lo, float(raw[k])))
        except (TypeError, ValueError):
            continue
        if abs(v - dflt[k]) > 1e-6:
            out[k] = round(v, 3)
    return out


def apply(cfg: dict, o: dict) -> dict:
    """Edit a loaded GMR config (in place) with the overrides and return it."""
    sc = cfg["human_scale_table"]
    for key, group in (("scale_legs", LEGS), ("scale_torso", TORSO), ("scale_arms", ARMS)):
        if key in o:
            for k in group:
                if k in sc:
                    sc[k] = o[key]
    for tb in ("ik_match_table1", "ik_match_table2"):
        for link, v in cfg[tb].items():
            human = v[0]
            if "hands_weight" in o and tb == "ik_match_table2" and human in HANDS:
                v[1] = o["hands_weight"]
            if "chest_weight" in o and human == "spine3":
                v[2] = o["chest_weight"]
    return cfg
