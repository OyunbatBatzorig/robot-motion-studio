"""Filesystem-backed project storage. One project = one dance; a project holds several recordings
(uploaded video files) that get rated against each other. No database — everything is a folder under
webapp/data/<project_id>/, so a student can always just look at the files."""
import itertools
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

from .config import DATA

_save_seq = itertools.count()


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return s or "dance"


def new_project(name: str) -> dict:
    pid = f"{_slug(name)}-{uuid.uuid4().hex[:6]}"
    root = DATA / pid
    (root / "uploads").mkdir(parents=True, exist_ok=True)
    meta = {
        "id": pid,
        "name": name,
        "created": time.time(),
        "recordings": [],
        "status": "new",
        "best_recording": None,
        "job": None,
        "training": None,
    }
    save(meta)
    return meta


def root(pid: str) -> Path:
    return DATA / pid


def load(pid: str) -> dict:
    p = root(pid) / "meta.json"
    if not p.exists():
        raise FileNotFoundError(pid)
    return json.loads(p.read_text())


def save(meta: dict):
    """Atomic write (temp file + rename) so a concurrent read never sees a truncated meta.json.
    The tmp file is unique per call (pid + a counter) -- two overlapping saves for the same project
    (e.g. a background job finishing while the page's own poll triggers a reconcile-and-save) used to
    share one fixed tmp name, so the first rename could consume the file out from under the second,
    which then failed with ENOENT instead of just losing a harmless race to be the latest write."""
    p = root(meta["id"]) / "meta.json"
    tmp = p.with_suffix(f".json.tmp.{os.getpid()}.{next(_save_seq)}")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(p)


def list_projects() -> list:
    out = []
    if not DATA.exists():
        return out
    for d in sorted(DATA.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        mp = d / "meta.json"
        if mp.exists():
            try:
                out.append(json.loads(mp.read_text()))
            except Exception:
                pass
    return out


def add_recording(meta: dict, filename: str, saved_path: Path, side_of: str | None = None) -> dict:
    # Next-free-number, not len()+1 -- once a recording has been deleted, the list is shorter than
    # the highest id ever handed out, and len()+1 can reissue an id that's still in use elsewhere
    # (e.g. referenced by merged_from, or just a second live recording with the same id).
    existing_nums = [int(r["id"][1:]) for r in meta["recordings"] if re.fullmatch(r"r\d+", r["id"])]
    rid = f"r{max(existing_nums, default=0) + 1}"
    label = Path(filename).stem
    rec = {
        "id": rid,
        "label": label,
        "filename": filename,
        "path": str(saved_path),
        "side_of": side_of,
        "status": "uploaded",
    }
    meta["recordings"].append(rec)
    meta["status"] = "uploaded"
    save(meta)
    return rec


def rename_project(pid: str, name: str) -> dict:
    meta = load(pid)
    meta["name"] = name.strip() or meta["name"]
    save(meta)
    return meta


def delete_project(pid: str):
    shutil.rmtree(root(pid), ignore_errors=True)


def rkey(rec: dict) -> str:
    """The name a recording's rating files are stored under (its label when it was rated)."""
    return rec.get("key") or rec["label"]


def rename_recording(meta: dict, rid: str, label: str) -> dict:
    """Unlike project names (used to build a filesystem/URL-safe id), a recording's label is only
    ever displayed, so the user's own capitalization/spacing is kept as typed instead of slugified."""
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec:
        raise ValueError(f"no recording {rid!r} in project {meta['id']!r}")
    label = label.strip()
    if label:
        # Rating results, GVHMR output, merges and references are filed under the name the recording had when it was
        # rated. Remember that name as a stable `key`, so renaming never disconnects a recording from its results.
        if "key" not in rec and (root(meta["id"]) / "rate_out" / "work" / rec["label"]).exists():
            rec["key"] = rec["label"]
        rec["label"] = label
    save(meta)
    return rec


def replace_recording_file(meta: dict, rid: str, new_path: Path) -> dict:
    """Used by the trim tool's 'overwrite' mode -- swaps a recording's source video for a trimmed
    version in place. The pre-trim file is MOVED to uploads/originals/ (not deleted) so the overwrite
    can be undone with restore_original(); only the very first original is kept, not each intermediate
    trim. Stale thumbnail/preview clip/probe are dropped (the caller regenerates what it needs)."""
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec:
        raise ValueError(f"no recording {rid!r} in project {meta['id']!r}")
    old = Path(rec["path"])
    if old.exists() and old != new_path:
        if rec.get("original_path") and Path(rec["original_path"]).exists():
            old.unlink()
        else:
            orig_dir = root(meta["id"]) / "uploads" / "originals"
            orig_dir.mkdir(parents=True, exist_ok=True)
            dest = orig_dir / f"{rid}_{old.name}"
            shutil.move(str(old), str(dest))
            rec["original_path"] = str(dest)
    for key in ("thumbnail", "preview_clip"):
        p = rec.pop(key, None)
        if p and Path(p).exists():
            Path(p).unlink()
    for key in ("probe", "sha1", "size"):
        rec.pop(key, None)
    rec["path"] = str(new_path)
    save(meta)
    return rec


def restore_original(meta: dict, rid: str) -> dict:
    """Undo an 'overwrite' trim: puts the kept original back as the recording's file. The caller
    regenerates thumbnail/clip/duration for it."""
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec:
        raise ValueError(f"no recording {rid!r} in project {meta['id']!r}")
    orig = Path(rec.get("original_path") or "")
    if not orig.exists():
        raise ValueError("no saved original for this recording")
    cur = Path(rec["path"])
    name = orig.name[len(rid) + 1:] if orig.name.startswith(rid + "_") else orig.name
    dest = root(meta["id"]) / "uploads" / name
    if dest.exists() and dest != orig:
        dest = dest.with_name(f"{dest.stem}_restored{dest.suffix}")
    shutil.move(str(orig), str(dest))
    if cur.exists() and cur != dest:
        cur.unlink()
    for key in ("thumbnail", "preview_clip"):
        p = rec.pop(key, None)
        if p and Path(p).exists():
            Path(p).unlink()
    for key in ("probe", "sha1", "size", "original_path"):
        rec.pop(key, None)
    rec["path"] = str(dest)
    save(meta)
    return rec


def set_sync_offset(meta: dict, rid: str, offset: float | None) -> None:
    """Stores how far apart the two cameras of a pair are in time, on the SIDE recording, as
    side_time - main_time for the same real moment. `offset` here is given from rid's own point of
    view: linked_time - rid_time (what the trim tool measures for the recording being edited)."""
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec:
        raise ValueError(f"no recording {rid!r} in project {meta['id']!r}")
    side = rec if rec.get("side_of") else find_linked(meta, rid)
    if not side:
        return
    if offset is None:
        side.pop("sync_offset", None)
    else:
        side["sync_offset"] = -offset if rec is side else offset
        side["sync_offset"] = round(side["sync_offset"], 3)
    save(meta)


def get_sync_offset(meta: dict, rid: str) -> float | None:
    """Inverse of set_sync_offset: linked_time - rid_time, or None if never synced."""
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    side = rec if rec and rec.get("side_of") else find_linked(meta, rid)
    if not rec or not side or side.get("sync_offset") is None:
        return None
    return -side["sync_offset"] if rec is side else side["sync_offset"]


def find_linked(meta: dict, rid: str) -> dict | None:
    """The other camera angle of the same take, if rid is part of a main/side pair -- used so
    trimming one angle can trim its partner by the same range (they were filmed simultaneously)."""
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec:
        return None
    if rec.get("side_of"):
        return next((r for r in meta["recordings"] if r["id"] == rec["side_of"]), None)
    return next((r for r in meta["recordings"] if r.get("side_of") == rid), None)


def set_side_of(meta: dict, rid: str, side_of: str | None) -> dict:
    """Marks rid as the second camera angle of another recording (or back to standalone with None).
    The pair model is strictly main + at most one side: the target must exist and be a main, can't
    already have a different side, and rid can't itself be a main that has a side (no chains, no
    cycles, no two sides on one main) -- the trim tool and the report only handle a single pair."""
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec:
        raise ValueError(f"no recording {rid!r} in project {meta['id']!r}")
    if side_of:
        if side_of == rid:
            raise ValueError("a recording can't be a side angle of itself")
        target = next((r for r in meta["recordings"] if r["id"] == side_of), None)
        if not target:
            raise ValueError(f"no recording {side_of!r} to link to")
        if target.get("side_of"):
            raise ValueError(f'"{target["label"]}" is itself a side angle; link to its main recording instead')
        if any(r.get("side_of") == rid for r in meta["recordings"]):
            raise ValueError(f'"{rec["label"]}" already has a side angle of its own, so it can\'t become one')
        other = next((r for r in meta["recordings"] if r.get("side_of") == side_of and r["id"] != rid), None)
        if other:
            raise ValueError(f'"{target["label"]}" already has a side angle ("{other["label"]}")')
    rec["side_of"] = side_of or None
    save(meta)
    return rec


def delete_recording(meta: dict, rid: str):
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec:
        raise ValueError(f"no recording {rid!r} in project {meta['id']!r}")
    for key in ("path", "thumbnail", "preview_clip", "original_path"):
        p = rec.get(key)
        if p and Path(p).exists():
            Path(p).unlink()
    strip = root(meta["id"]) / "uploads" / "thumbs" / f"{rid}_strip.jpg"
    if strip.exists():
        strip.unlink()
    meta["recordings"] = [r for r in meta["recordings"] if r["id"] != rid]
    for r in meta["recordings"]:
        if r.get("side_of") == rid:
            r["side_of"] = None
    save(meta)


# ---- Preview choices (avatar + robot) ----
def get_preview(meta: dict) -> dict:
    from .catalog import DEFAULT_AVATAR, DEFAULT_ROBOT
    pv = dict(meta.get("choices") or {})
    pv.setdefault("avatar", DEFAULT_AVATAR)
    pv.setdefault("robot", DEFAULT_ROBOT)
    pv.setdefault("custom_avatars", [])
    pv.setdefault("custom_robots", [])
    pv.setdefault("smoothing", "normal")
    pv.setdefault("ground", "on")             # put the standing foot exactly on the floor (recommended)
    pv.setdefault("ground_plant_cm", [2.0, 4.0])   # standing below the first height, a hop above the second
    pv.setdefault("moment_limits", {})        # the user's own thresholds for the problem-moment check; {} = recommended
    return pv


def save_preview(meta: dict, pv: dict):
    meta["choices"] = pv
    save(meta)
