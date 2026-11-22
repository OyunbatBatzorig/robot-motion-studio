"""Result generation for the Report page: the chosen robot + avatar applied to one rated recording.

Everything here is CPU-only and reuses the GVHMR output the rating run already produced, so a result takes
about 15 seconds. The heavy lifting is in app/scripts/make_result.py (runs in the `gmr` conda env).
"""
import glob
import json
import re
import shlex
import time
from pathlib import Path

from . import catalog, ik_overrides, pipeline, projects, timewarp
from .config import ENV_GMR

SCRIPT = Path(__file__).parent / "scripts" / "make_result.py"
# How strongly each frame of the retarget is held close to the previous one. Off = plain GMR (frames solved separately).
SMOOTHING = {"off": 0, "normal": 6, "extra": 10}


def current_overrides(pid: str, robot: str) -> dict:
    """GMR settings the person changed on the Preview page for this robot (only values that differ from GMR's own)."""
    try:
        pv = projects.get_preview(projects.load(pid))
        return ik_overrides.clean(robot, (pv.get("retarget") or {}).get(robot, {}))
    except Exception:  # noqa: BLE001
        return {}


def current_level(pid: str) -> str:
    try:
        lvl = projects.get_preview(projects.load(pid)).get("smoothing", "normal")
    except Exception:  # noqa: BLE001
        lvl = "normal"
    return lvl if lvl in SMOOTHING else "normal"


def current_ground(pid: str) -> str:
    """'stance' (feet put on the floor, the recommended setting) or 'off'."""
    try:
        return "off" if projects.get_preview(projects.load(pid)).get("ground") == "off" else "stance"
    except Exception:  # noqa: BLE001
        return "stance"


# Foot heights (cm) for the floor fix: a foot below the first is standing and goes on the floor; both feet above the second
# is a hop or jump and keeps its height. 2 / 4 is recommended (it keeps small hops); 4 / 10 is the older, stronger rule.
GROUND_DEFAULT = [2.0, 4.0]
GROUND_PRESETS = {"keep": [2.0, 4.0], "press": [4.0, 10.0]}


def clean_plant(raw) -> list:
    try:
        lo, hi = float(raw[0]), float(raw[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return list(GROUND_DEFAULT)
    lo = round(min(5.0, max(0.5, lo)), 1)
    hi = round(min(15.0, max(lo + 1.0, hi)), 1)
    return [lo, hi]


def current_plant(pid: str) -> list:
    try:
        return clean_plant(projects.get_preview(projects.load(pid)).get("ground_plant_cm"))
    except Exception:  # noqa: BLE001
        return list(GROUND_DEFAULT)


# The thresholds of the problem-moment check. "watch" = starts to count as worth a look, "serious" = counts as serious.
# These are the recommended values; they must match DEFAULT_LIMITS in scripts/moments.py.
DEFAULT_LIMITS = {"jump": {"watch": 11.0, "serious": 12.6}, "fast": {"watch": 9.0, "serious": 20.0},
                  "twist": {"watch": 20.0, "serious": 40.0}, "limit": {"watch": 0.5, "serious": 1.0},
                  "chest": {"watch": 15.0, "serious": 30.0}, "arms": {"watch": 30.0, "serious": 60.0}}
LIMIT_BOUNDS = {"jump": (3.0, 60.0), "fast": (2.0, 40.0), "twist": (5.0, 90.0), "limit": (0.2, 5.0),
                "chest": (5.0, 90.0), "arms": (10.0, 120.0)}


def clean_limits(raw) -> dict:
    """Keep only known keys with numbers inside sane bounds; the rest falls back to the recommended value."""
    out = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        if k not in DEFAULT_LIMITS or not isinstance(v, dict):
            continue
        lo, hi = LIMIT_BOUNDS[k]
        o = {}
        for kk in ("watch", "serious"):
            try:
                x = float(v[kk])
            except (KeyError, TypeError, ValueError):
                continue
            o[kk] = round(min(hi, max(lo, x)), 2)
        if o and any(o[kk] != DEFAULT_LIMITS[k][kk] for kk in o):
            out[k] = o
    return out


def effective_limits(pid: str) -> dict:
    user = clean_limits(projects.get_preview(projects.load(pid)).get("moment_limits"))
    eff = {k: {**v, **user.get(k, {})} for k, v in DEFAULT_LIMITS.items()}
    for v in eff.values():
        v["serious"] = max(v["serious"], v["watch"])
    return eff


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower() or "take"


def robot_support(robot_id: str, pv: dict) -> tuple[bool, str]:
    """(can a result be made, reason if not). Only robots GMR already has a human->robot setup for."""
    for r in catalog.ROBOTS:
        if r["id"] == robot_id:
            if r.get("gmr"):
                return True, ""
            return False, f"{r['name']} still needs body-part matching before a result can be made for it."
    for r in pv.get("custom_robots", []):
        if r["id"] == robot_id:
            return False, f"{r['name']} still needs body-part matching before a result can be made for it."
    return False, "Unknown robot."


def take_inputs(pid: str, name: str):
    """(gvhmr results file, 30 fps video) from the rating run, or (None, None)."""
    work = projects.root(pid) / "rate_out" / "work" / name
    pts = sorted(glob.glob(str(work / "gvhmr" / "*" / "hmr4d_results.pt")))
    vids = [v for v in sorted(glob.glob(str(work / "*_30fps.mp4")))]
    return (pts[0] if pts else None), (vids[0] if vids else None)


def out_dir(pid: str, name: str, robot: str, avatar: str) -> Path:
    return projects.root(pid) / "results" / slug(name) / f"{robot}__{avatar}"


def status(pid: str, name: str, robot: str, avatar: str) -> dict:
    d = out_dir(pid, name, robot, avatar)
    p = d / "status.json"
    if not p.exists():
        return {"state": "none"}
    try:
        s = json.loads(p.read_text())
    except Exception:  # noqa: BLE001 -- half-written file: try again next poll
        return {"state": "running", "step": "Starting", "pct": 1}
    if s.get("state") == "running":
        if not pipeline.pid_alive(s.get("pid", 0)) and time.time() - s.get("t", 0) > 20:
            s = {"state": "failed", "error": "The job stopped unexpectedly. Try again.", "step": "Failed"}
    if s.get("state") == "done":
        res = d / "result.json"
        if res.exists():
            s["summary"] = json.loads(res.read_text())
        s["files"] = {k: (d / f).exists() for k, f in FILES.items()}
        made = ((s.get("summary") or {}).get("smoothing") or {}).get("level")      # results from before smoothing existed: none
        want = current_level(pid)
        if made != want:
            return {"state": "stale", "made_with": made or "off (old)", "wanted": want, "t": s.get("t"), "why": "smoothing"}
        if ((s.get("summary") or {}).get("retarget") or {}) != current_overrides(pid, robot):
            return {"state": "stale", "why": "retarget", "t": s.get("t")}
        if (s.get("summary") or {}).get("ground_rule") != 2:       # made with the older foot rule, which flattened small hops
            return {"state": "stale", "why": "rule", "t": s.get("t")}
        if (s.get("summary") or {}).get("floor_marks") != 1:       # made before the robot video had its floor marks
            return {"state": "stale", "why": "marks", "t": s.get("t")}
        if ((s.get("summary") or {}).get("ground") or "stance") != current_ground(pid) \
                or (current_ground(pid) != "off" and ((s.get("summary") or {}).get("ground_plant_cm") or GROUND_DEFAULT) != current_plant(pid)):
            return {"state": "stale", "why": "ground", "t": s.get("t")}
        if ((s.get("summary") or {}).get("edit") or {}) != get_edit(pid, name, robot):
            return {"state": "stale", "why": "edit", "t": s.get("t")}
    return s


FILES = {"side_by_side": "side_by_side.mp4", "avatar": "avatar.mp4", "robot": "robot.mp4"}


def file_path(pid: str, name: str, robot: str, avatar: str, kind: str):
    d = out_dir(pid, name, robot, avatar)
    if kind in FILES:
        return d / FILES[kind], "video/mp4"
    if kind == "csv":
        return d / f"motion_{robot}_joints.csv", "text/csv"
    if kind == "summary":
        return d / "result.json", "application/json"
    return None, None


def start(pid: str, name: str, robot: str, avatar: str, force: bool = False) -> dict:
    cur = status(pid, name, robot, avatar)
    if cur["state"] == "running" or (cur["state"] == "done" and not force):
        return cur
    pt, vid = take_inputs(pid, name)
    if not pt or not vid:
        return {"state": "failed", "error": "No saved motion for this recording. Run the rating first."}
    d = out_dir(pid, name, robot, avatar)
    d.mkdir(parents=True, exist_ok=True)
    (d / "overrides.json").write_text(json.dumps(current_overrides(pid, robot)))
    (d / "status.json").write_text(json.dumps({"state": "running", "step": "Starting", "pct": 1, "t": time.time(), "pid": 0}))
    cmd = pipeline._conda(ENV_GMR, "python {} --robot {} --avatar {} --gvhmr_pred_file {} --video {} --name {} --out_dir {} --fixes {} --continuity {} --level {} --overrides {} --edit {} --ground {} --plant {}".format(
        shlex.quote(str(SCRIPT)), shlex.quote(robot), shlex.quote(avatar), shlex.quote(pt), shlex.quote(vid),
        shlex.quote(name), shlex.quote(str(d)), shlex.quote(str(fixes_path(pid, name, robot))),
        SMOOTHING[current_level(pid)], current_level(pid), shlex.quote(str(d / "overrides.json")), shlex.quote(str(edit_path(pid, name, robot))), current_ground(pid), ",".join(str(x) for x in current_plant(pid))))
    pipeline._run(cmd, cwd=SCRIPT.parent, log_path=d / "result.log")
    return {"state": "running", "step": "Starting", "pct": 1}


# ---- problem moments ------------------------------------------------------
MOMENTS_SCRIPT = Path(__file__).parent / "scripts" / "moments.py"


def moments(pid: str, name: str, robot: str, avatar: str) -> dict:
    """Short stretches of the motion that are likely to go wrong (jumps, too fast, stuck at a joint limit).
    Uses the rating run's G1 motion for the G1, or the generated result's motion for another robot."""
    import subprocess
    # What you see is what is checked: the generated result's motion if there is one (that is the video and the CSV),
    # otherwise the G1's rating-run motion.
    src = out_dir(pid, name, robot, avatar) / f"motion_{robot}.pkl"
    if not src.exists() and robot == "unitree_g1":
        src = projects.root(pid) / "rate_out" / "work" / name / f"{name}_gmr.pkl"
    if not src.exists():
        return {"state": "needs_result" if robot != "unitree_g1" else "no_data",
                "why": "Generate the result first, then the problem moments appear here." if robot != "unitree_g1"
                       else "This recording has no saved motion yet."}
    cache = projects.root(pid) / "results" / slug(name) / f"moments_{robot}.json"
    stale = True
    if cache.exists():
        try:
            c_ = json.loads(cache.read_text())
            stale = c_.get("source") != str(src) or c_.get("limits") != effective_limits(pid)
        except Exception:  # noqa: BLE001
            stale = True
    if stale or cache.stat().st_mtime < src.stat().st_mtime or cache.stat().st_mtime < MOMENTS_SCRIPT.stat().st_mtime:
        cache.parent.mkdir(parents=True, exist_ok=True)
        pt, _ = take_inputs(pid, name)
        cmd = pipeline._conda(ENV_GMR, "python {} --robot {} --pkl {} --out {} --limits {} {}".format(
            shlex.quote(str(MOMENTS_SCRIPT)), shlex.quote(robot), shlex.quote(str(src)), shlex.quote(str(cache)),
            shlex.quote(json.dumps(effective_limits(pid))),
            ("--gvhmr " + shlex.quote(pt)) if pt else ""))
        r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not cache.exists():
            return {"state": "failed", "why": (r.stderr.strip().splitlines() or ["unknown error"])[-1]}
    data = json.loads(cache.read_text())
    data["state"] = "ok"
    data["defaults"] = DEFAULT_LIMITS
    data["customised"] = bool(clean_limits(projects.get_preview(projects.load(pid)).get("moment_limits")))
    data["fixes"] = get_fixes(pid, name, robot)
    return data


# ---- fixes (local repairs of a motion) --------------------------------------
FIX_SCRIPT = Path(__file__).parent / "scripts" / "motion_fix.py"


def fixes_path(pid: str, name: str, robot: str) -> Path:
    return projects.root(pid) / "results" / slug(name) / f"fixes_{robot}.json"


def get_fixes(pid: str, name: str, robot: str) -> list:
    p = fixes_path(pid, name, robot)
    return json.loads(p.read_text()) if p.exists() else []


def _apply_to_rating_files(pid: str, name: str, robot: str):
    """For the G1 the rating run's own motion files are what 'Build training reference' and the moment check read,
    so the fixes go into them too (the original is kept next to them as .orig, and fixes always start from it)."""
    import subprocess
    if robot != "unitree_g1":
        return
    work = projects.root(pid) / "rate_out" / "work" / name
    pkl, csv = work / f"{name}_gmr.pkl", work / f"{name}_gmr_ground_30hz.csv"
    if not pkl.exists():
        return
    cmd = pipeline._conda(ENV_GMR, "python {} --robot unitree_g1 --pkl {} {} --fixes {} --keep_orig {}--plant {} --edit {}".format(
        shlex.quote(str(FIX_SCRIPT)), shlex.quote(str(pkl)),
        ("--csv " + shlex.quote(str(csv))) if csv.exists() else "", shlex.quote(str(fixes_path(pid, name, robot))),
        "--ground " if current_ground(pid) != "off" else "", ",".join(str(x) for x in current_plant(pid)), shlex.quote(str(edit_path(pid, name, robot)))))
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError((r.stderr.strip().splitlines() or ["could not apply the fix"])[-1])
    (projects.root(pid) / "results" / slug(name) / f"moments_{robot}.json").unlink(missing_ok=True)


def add_fix(pid: str, name: str, robot: str, avatar: str, fix) -> dict:
    """Add one fix (dict) or several (list) and remake the result once."""
    fx = get_fixes(pid, name, robot)
    new = fix if isinstance(fix, list) else [fix]
    now = time.time()
    for n_ in new: n_["at"] = now
    # pressing Fix again on the same moment replaces the older fix instead of stacking another on top of it
    def same(o, n):
        return o.get("kind") == n.get("kind") and (set(o["joints"]) & set(n["joints"])) and o["t0"] <= n["t1"] + 0.3 and n["t0"] <= o["t1"] + 0.3
    fx = [o for o in fx if not any(same(o, n) for n in new)] + new
    p = fixes_path(pid, name, robot)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(fx, indent=1))
    _apply_to_rating_files(pid, name, robot)
    (projects.root(pid) / "results" / slug(name) / f"moments_{robot}.json").unlink(missing_ok=True)
    return start(pid, name, robot, avatar, force=True)


def reset_fixes(pid: str, name: str, robot: str, avatar: str) -> dict:
    fixes_path(pid, name, robot).unlink(missing_ok=True)
    _apply_to_rating_files(pid, name, robot)
    (projects.root(pid) / "results" / slug(name) / f"moments_{robot}.json").unlink(missing_ok=True)
    return start(pid, name, robot, avatar, force=True)


def _rewrite(pid: str, name: str, robot: str, avatar: str, fx: list) -> dict:
    p = fixes_path(pid, name, robot)
    if fx:
        p.write_text(json.dumps(fx, indent=1))
    else:
        p.unlink(missing_ok=True)
    _apply_to_rating_files(pid, name, robot)
    (projects.root(pid) / "results" / slug(name) / f"moments_{robot}.json").unlink(missing_ok=True)
    return start(pid, name, robot, avatar, force=True)


def remove_fix(pid: str, name: str, robot: str, avatar: str, index: int) -> dict:
    fx = get_fixes(pid, name, robot)
    if not 0 <= index < len(fx):
        raise ValueError("no such fix")
    del fx[index]
    return _rewrite(pid, name, robot, avatar, fx)


def update_fix(pid: str, name: str, robot: str, avatar: str, index: int, strength: float) -> dict:
    fx = get_fixes(pid, name, robot)
    if not 0 <= index < len(fx):
        raise ValueError("no such fix")
    fx[index]["strength"] = min(0.2, max(0.03, float(strength)))
    return _rewrite(pid, name, robot, avatar, fx)


# ---- time edits: trim and speed ----------------------------------------------------------------------------------
def edit_path(pid: str, name: str, robot: str) -> Path:
    return projects.root(pid) / "results" / slug(name) / f"edit_{robot}.json"


def get_edit(pid: str, name: str, robot: str) -> dict:
    p = edit_path(pid, name, robot)
    return json.loads(p.read_text()) if p.exists() else {}


def source_seconds(pid: str, name: str, robot: str, avatar: str) -> float | None:
    res = out_dir(pid, name, robot, avatar) / "result.json"
    try:
        return float(json.loads(res.read_text()).get("source_seconds"))
    except Exception:  # noqa: BLE001
        return None


def set_edit(pid: str, name: str, robot: str, avatar: str, edit: dict) -> dict:
    """Save a new trim / speed edit (in original time), move the existing fixes to the same moments of the motion in the new
    timeline, update the G1 rating files and remake the result."""
    dur = source_seconds(pid, name, robot, avatar)
    if dur is None:
        raise ValueError("Generate the result first, then edit it.")
    old = timewarp.clean(get_edit(pid, name, robot), dur)
    new = timewarp.clean(edit, dur)
    fx = timewarp.remap_fixes(get_fixes(pid, name, robot), old, new, dur)
    fp = fixes_path(pid, name, robot)
    fp.parent.mkdir(parents=True, exist_ok=True)
    if fx:
        fp.write_text(json.dumps(fx, indent=1))
    else:
        fp.unlink(missing_ok=True)
    ep = edit_path(pid, name, robot)
    if new:
        ep.write_text(json.dumps(new))
    else:
        ep.unlink(missing_ok=True)
    _apply_to_rating_files(pid, name, robot)
    (projects.root(pid) / "results" / slug(name) / f"moments_{robot}.json").unlink(missing_ok=True)
    return start(pid, name, robot, avatar, force=True)


def prepare_training_motion(pid: str, name: str):
    """Before a training reference is built from a rated G1 recording: apply that recording's time edits and fixes, and put the
    standing foot exactly on the floor (stance-aware), so training never starts from a reference that floats."""
    _apply_to_rating_files(pid, name, "unitree_g1")
