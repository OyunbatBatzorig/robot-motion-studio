"""Wraps the existing CLI pipeline (rate_takes.py, add_ending.py, add_intro.py, csv_to_npz.py,
train.py) as plain Python functions. Nothing here reimplements the pipeline -- it only calls the real
scripts the same way the runbooks do, and parses their output."""
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from pathlib import Path

import psutil

from .config import (DATA, ENV_GMR, ENV_ISAAC, ENV_MUJOCO, G1_PILOT, GENERIC_TASK, MINICONDA, MOTION_ENV_VAR,
                      SIM2SIM, UNITREE_RL_LAB)

def pid_alive(pid: int) -> bool:
    """psutil.pid_exists() is True for a zombie too (exited but not yet reaped by its parent) -- under
    uvicorn --reload the reaping parent can itself get replaced mid-run, so a finished subprocess can
    sit as <defunct> instead of disappearing. Treat zombie the same as gone."""
    if not psutil.pid_exists(pid):
        return False
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


TOOLS = G1_PILOT / "tools"
RATE_TAKES_DIR = G1_PILOT / "rate_takes"


def generate_thumbnail(video_path: Path, out_path: Path, at_seconds: float = 1.5) -> bool:
    """A single frame grabbed from the uploaded video, so a recording list shows what the dancer
    actually looks like instead of just a filename -- the only way to tell takes apart at a glance
    once there are more than one or two. Best-effort: a corrupt/odd video just gets no thumbnail,
    but the ffmpeg error is logged (not swallowed) so a real failure -- e.g. an unsupported codec --
    is diagnosable instead of just silently missing."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["ffmpeg", "-y", "-ss", str(at_seconds), "-i", str(video_path), "-frames:v", "1",
         "-vf", "scale=320:-2", str(out_path)],
        capture_output=True, text=True,
    )
    ok = out_path.exists()
    if not ok:
        (out_path.parent / "thumbnail_errors.log").open("a").write(
            f"{video_path.name}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'unknown ffmpeg error'}\n"
        )
    return ok


def generate_preview_clip(video_path: Path, out_path: Path, start: float = 0.3, duration: float = 5.0) -> bool:
    """A few seconds of the dance itself, silent, so hovering/clicking a thumbnail shows real motion
    instead of one static pose -- much easier to tell takes apart than a single frame or a filename.
    Best-effort, same as generate_thumbnail (including logging failures instead of swallowing them).
    -pix_fmt yuv420p forces 8-bit output: an HDR iPhone recording is 10-bit (yuv420p10le), and without
    this ffmpeg carries that into the H.264 stream as a High10 profile browsers can't decode -- it
    plays (duration/audio advance) but every frame renders black."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["ffmpeg", "-y", "-ss", str(start), "-t", str(duration), "-i", str(video_path),
         "-vf", "scale=480:-2", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "28",
         "-movflags", "+faststart", str(out_path)],
        capture_output=True, text=True,
    )
    ok = out_path.exists()
    if not ok:
        (out_path.parent / "thumbnail_errors.log").open("a").write(
            f"{video_path.name}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'unknown ffmpeg error'}\n"
        )
    return ok


def video_duration(video_path: Path) -> float:
    """Seconds, via ffprobe -- used to bound the trim tool's timeline."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video_path)],
        capture_output=True, text=True,
    )
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def video_fps(video_path: Path) -> float:
    """Frame rate, via ffprobe -- the trim tool's frame-step shortcuts move by 1/fps, not a fixed
    fraction of a second, so they land on an actual frame instead of repeating/skipping one."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
         "-of", "csv=p=0", str(video_path)],
        capture_output=True, text=True,
    )
    raw = r.stdout.strip().rstrip(",")
    try:
        if "/" in raw:
            num, den = raw.split("/")
            return float(num) / float(den) if float(den) else 30.0
        return float(raw)
    except ValueError:
        return 30.0


def probe_video(video_path: Path) -> dict:
    """Everything the upload page shows/validates about a raw recording, from one ffprobe call.
    Phone videos store portrait footage as landscape pixels plus a rotation flag, so width/height are
    swapped here when the rotation is 90/270 -- they're then the dimensions a viewer actually sees."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,r_frame_rate,pix_fmt,color_transfer:stream_side_data=rotation:stream_tags=rotate:format=duration",
         "-of", "json", str(video_path)],
        capture_output=True, text=True,
    )
    try:
        data = json.loads(r.stdout)
        st = data["streams"][0]
    except (ValueError, KeyError, IndexError):
        return {}
    w, h = int(st.get("width") or 0), int(st.get("height") or 0)
    rot = 0
    for sd in st.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    if not rot:
        try:
            rot = int(float((st.get("tags") or {}).get("rotate", 0)))
        except ValueError:
            rot = 0
    if abs(rot) % 180 == 90:
        w, h = h, w
    fps = 30.0
    try:
        num, den = st.get("r_frame_rate", "30/1").split("/")
        fps = float(num) / float(den) if float(den) else 30.0
    except ValueError:
        pass
    try:
        dur = float((data.get("format") or {}).get("duration") or 0)
    except ValueError:
        dur = 0.0
    pix = st.get("pix_fmt", "")
    return {
        "width": w, "height": h, "fps": round(fps, 2), "duration": dur, "codec": st.get("codec_name", ""),
        "pix_fmt": pix,
        "hdr": st.get("color_transfer") in ("smpte2084", "arib-std-b67") or "10" in pix,
    }


def video_warnings(probe: dict) -> list:
    """Plain-language problems/notes for the upload list, so a bad recording is flagged right when it
    is added instead of surfacing later as a poor rating or black preview. level: warn | info."""
    if not probe:
        return [{"level": "warn", "text": "couldn't read this video's properties"}]
    out = []
    short = min(probe.get("width", 0), probe.get("height", 0))
    if short and short < 720:
        out.append({"level": "warn", "text": f"low resolution ({probe['width']}x{probe['height']}); 1080p or more tracks better"})
    if probe.get("fps", 30) < 24:
        out.append({"level": "warn", "text": f"{probe['fps']:g} fps is low for fast moves; 30+ is better"})
    if 0 < probe.get("duration", 0) < 3:
        out.append({"level": "warn", "text": "very short (under 3 s)"})
    if probe.get("duration", 0) > 180:
        out.append({"level": "info", "text": "long recording; consider trimming to just the dance"})
    if probe.get("hdr"):
        out.append({"level": "info", "text": "HDR / 10-bit: the preview is converted automatically"})
    elif probe.get("codec") == "hevc":
        out.append({"level": "info", "text": "HEVC: the preview is converted automatically"})
    return out


def generate_filmstrip(video_path: Path, out_path: Path, duration: float, aspect: float,
                       target_w: int = 900, frame_h: int = 60) -> bool:
    """One wide JPEG of evenly spaced frames, used as the trim timeline's background. The frame count
    is chosen so the strip's width is ~target_w for this video's aspect ratio (portrait needs more,
    narrower frames than landscape), so stretching it to the timeline's width doesn't distort it."""
    if duration <= 0 or aspect <= 0:
        return False
    n = max(8, min(30, round(target_w / (frame_h * aspect))))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-vf", f"fps={n}/{duration:.3f},scale=-2:{frame_h},tile={n}x1",
         "-frames:v", "1", "-q:v", "5", str(out_path)],
        capture_output=True, text=True,
    )
    return out_path.exists()


def trim_video(video_path: Path, start: float, end: float, out_path: Path) -> bool:
    """Cut [start, end] seconds out of a raw recording -- re-encoded (not stream-copied) so the cut
    lands on the exact frame the user picked instead of snapping to the nearest keyframe, which matters
    here since the trimmed footage feeds straight into the reference/training pipeline."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-ss", str(start), "-to", str(end),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18", "-c:a", "aac",
         "-movflags", "+faststart", str(out_path)],
        capture_output=True, text=True,
    )
    ok = out_path.exists()
    if not ok:
        (out_path.parent / "thumbnail_errors.log").open("a").write(
            f"{video_path.name}: trim: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'unknown ffmpeg error'}\n"
        )
    return ok


_WEB_SAFE_CODECS = {"h264", "vp8", "vp9", "av1"}


def is_web_safe_video(video_path: Path) -> bool:
    """Chromium on Linux has no HEVC decoder (no license), so an iPhone video shot in its default
    'High Efficiency' setting loads metadata fine but renders as a black <video> -- this is what the
    raw-video routes (the trim tool, mainly) check before deciding whether to serve the file as-is."""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
         "-of", "csv=p=0", str(video_path)],
        capture_output=True, text=True,
    )
    # ffprobe's csv=p=0 output sometimes trails a stray "," after the one requested field
    return r.stdout.strip().rstrip(",").lower() in _WEB_SAFE_CODECS


def ensure_web_playable(video_path: Path, cache_path: Path) -> Path:
    """Returns a path safe to hand to a browser <video> tag: the original file if its codec already
    plays in-browser, otherwise a cached H.264 transcode (generated once, reused after)."""
    if is_web_safe_video(video_path):
        return video_path
    if cache_path.exists() and cache_path.stat().st_mtime >= video_path.stat().st_mtime:
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20", "-c:a", "aac",
         "-movflags", "+faststart", str(cache_path)],
        capture_output=True, text=True,
    )
    if not cache_path.exists():
        (cache_path.parent / "thumbnail_errors.log").open("a").write(
            f"{video_path.name}: web-transcode: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'unknown ffmpeg error'}\n"
        )
        return video_path
    return cache_path
SCRIPTS = Path(__file__).parent / "scripts"

WEIGHT = dict(
    res_short_side=1, fps=1, brightness=2, dark_frac=2, sharpness=2, cam_shift=2, fullbody=3, kp_conf=2,
    float_spread=2, slide=2, joint_speed=1, joint_acc=2, hand_speed=1,
    range_viol=2, self_contact=2, com_outside=2, motion_warn=1, agree_rmse=4,
)
GROUP = dict(
    res_short_side="input", fps="input", brightness="input", dark_frac="input", sharpness="input",
    cam_shift="input", fullbody="input", kp_conf="input",
    float_spread="extract", slide="extract", joint_speed="extract", joint_acc="extract", hand_speed="extract",
    range_viol="extract", self_contact="extract", com_outside="extract", motion_warn="extract", agree_rmse="agree",
)


def _run(cmd: str, cwd: Path, log_path: Path, env: dict | None = None) -> subprocess.Popen:
    """Launch a shell command (conda-wrapped), appending its output to log_path. Returns the Popen."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "a")
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    proc = subprocess.Popen(
        ["bash", "-lc", cmd], cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, env=full_env,
        preexec_fn=os.setsid,
    )
    return proc


def _conda(env_name: str, inner_cmd: str) -> str:
    return f"source {MINICONDA} && conda activate {env_name} && {inner_cmd}"


# ---------------------------------------------------------------------------
# 1. rating
# ---------------------------------------------------------------------------
def write_takes_json(meta: dict) -> Path:
    # a merged dance is a joint-angle file (no video), so there is nothing to rate: only real recordings go in
    mains = [r for r in meta["recordings"] if not r.get("side_of") and r.get("status") != "merged"]
    by_id = {r["id"]: r for r in meta["recordings"]}
    takes = []
    for r in mains:
        entry = {"name": r.get("key") or r["label"], "video": r["path"]}
        side = next((x for x in meta["recordings"] if x.get("side_of") == r["id"]), None)
        if side:
            entry["side_video"] = side["path"]
        takes.append(entry)
    path = DATA / meta["id"] / "takes.json"
    path.write_text(json.dumps({"takes": takes}, indent=2))
    return path


def start_rating(meta: dict) -> dict:
    for orig in (DATA / meta["id"] / "rate_out" / "work").glob("*/*.orig"):     # saved copies of the previous rating's motion
        orig.unlink(missing_ok=True)
    takes_path = write_takes_json(meta)
    out_dir = DATA / meta["id"] / "rate_out"
    log_path = DATA / meta["id"] / "rate.log"
    log_path.write_text("")
    cmd = _conda(ENV_GMR, f"python rate_takes.py {shlex.quote(str(takes_path))} --xvfb --out {shlex.quote(str(out_dir))}")
    proc = _run(cmd, cwd=RATE_TAKES_DIR, log_path=log_path)
    return {"pid": proc.pid, "log": str(log_path), "out_dir": str(out_dir)}


def rating_status(meta: dict) -> dict:
    job = meta.get("job") or {}
    log_path = Path(job.get("log", ""))
    running = job.get("pid") and pid_alive(job["pid"])
    tail = ""
    if log_path.exists():
        tail = "\n".join(log_path.read_text(errors="ignore").splitlines()[-4:])
    results_path = DATA / meta["id"] / "rate_out" / "results.json"
    done = results_path.exists() and not running
    return {"running": bool(running), "done": done, "tail": tail}


def reconcile_status(meta: dict) -> dict:
    """The background worker updates meta.json's status when a job finishes, but that worker is an
    in-process thread -- if the web server restarts mid-job, the subprocess keeps running (it's its
    own session via setsid) but nothing is left to notice it finished. Called on every status check,
    so a finished-but-unrecorded job is never stuck showing "still running"."""
    from . import projects

    status = meta["status"]
    if status == "rating" and meta.get("job") and not pid_alive(meta["job"]["pid"]):
        results_path = DATA / meta["id"] / "rate_out" / "results.json"
        meta["status"] = "rated" if results_path.exists() else "error"
        if meta["status"] == "error":
            meta["error"] = "rate_takes.py stopped without producing results.json (see rate.log)"
        projects.save(meta)
    elif status == "smoke_testing" and meta.get("smoke_job") and not pid_alive(meta["smoke_job"]["pid"]):
        meta["smoke_log"] = meta["smoke_job"]["log"]
        meta["smoke_ok"] = smoke_ok(Path(meta["smoke_log"]))
        meta["status"] = "smoke_passed" if meta["smoke_ok"] else "smoke_failed"
        projects.save(meta)
    elif status == "building_reference" and not meta.get("reference"):
        # the reference-build job has no persisted pid to check; if it's not running and left no
        # result, surface that instead of spinning forever (restart mid-build is the only way here)
        ref_log = DATA / meta["id"] / "reference.log"
        building_pids = [p.info["pid"] for p in psutil.process_iter(["pid", "cmdline"])
                          if p.info["cmdline"] and "csv_to_npz.py" in " ".join(p.info["cmdline"])
                          and str(meta["id"]) in " ".join(p.info["cmdline"])]
        if not building_pids and ref_log.exists() and time.time() - ref_log.stat().st_mtime > 30:
            meta["status"] = "error"
            meta["error"] = "the reference build stopped without finishing (see reference.log)"
            projects.save(meta)
    elif status == "smoothing":
        safety_log = DATA / meta["id"] / "safety.log"
        running_pids = [p.info["pid"] for p in psutil.process_iter(["pid", "cmdline"])
                        if p.info["cmdline"] and "csv_to_npz.py" in " ".join(p.info["cmdline"])
                        and str(meta["id"]) in " ".join(p.info["cmdline"])]
        if not running_pids and safety_log.exists() and time.time() - safety_log.stat().st_mtime > 30:
            meta["status"] = "error"
            meta["error"] = "the robot-safety smoothing stopped without finishing (see safety.log)"
            projects.save(meta)
    elif status == "training" and meta.get("training") and not pid_alive(meta["training"]["pid"]):
        if not meta["training"].get("end"):
            meta["training"]["end"] = training_outcome(meta["training"])
        meta["status"] = "trained"
        projects.save(meta)
    elif status == "previewing" and meta.get("preview") and not pid_alive(meta["preview"]["pid"]):
        video = find_preview_video(meta["preview"])
        if video:
            meta["preview"]["video"] = video
            meta["status"] = "trained"
        else:
            meta["status"] = "error"
            meta["error"] = "the preview render stopped without producing a video (see preview.log)"
        projects.save(meta)
    elif status == "mujoco_previewing" and meta.get("mujoco_preview") and not pid_alive(meta["mujoco_preview"]["pid"]):
        result = mujoco_preview_result(meta["mujoco_preview"])
        if result.get("video_ok"):
            meta["mujoco_preview"] = {**meta["mujoco_preview"], **result}
            meta["status"] = "trained"
        else:
            meta["status"] = "error"
            meta["error"] = "the MuJoCo preview stopped without producing a video (see mujoco_preview.log)"
        projects.save(meta)
    return meta


def load_results(meta: dict) -> list:
    """Each entry: name, metrics(raw from rate_takes.py), category scores (input/extract/agree) and a
    `score` that is the weighted overall total with the unreliable com_outside metric excluded."""
    results_path = DATA / meta["id"] / "rate_out" / "results.json"
    raw = json.loads(results_path.read_text())
    filenames = {(r.get("key") or r["label"]): r["filename"] for r in meta["recordings"]}
    merged_keys = {(r.get("key") or r["label"]) for r in meta["recordings"] if r.get("status") == "merged"}
    out = []
    for entry in raw:
        if entry["name"] in merged_keys:      # older rating runs also tried to rate merged dances and failed; hide those
            continue
        cats = {"input": [0, 0], "extract": [0, 0], "agree": [0, 0]}
        total_w = total_s = 0.0
        for key, m in entry["metrics"].items():
            if key == "com_outside":
                continue  # unreliable check (see HANDOFF) -- never counted
            w = WEIGHT.get(key, 1)
            cats[GROUP.get(key, "extract")][0] += w
            cats[GROUP.get(key, "extract")][1] += w * m["score"]
            total_w += w
            total_s += w * m["score"]
        cat_pct = {k: round(100 * v[1] / v[0], 1) if v[0] else None for k, v in cats.items()}
        out.append({
            "name": entry["name"],
            "file": filenames.get(entry["name"], entry["name"]),
            "score": round(100 * total_s / total_w, 1) if total_w else 0.0,
            "categories": cat_pct,
            "problems": entry.get("problems", []),
            "agreement": entry.get("agreement"),
        })
    out.sort(key=lambda e: -e["score"])
    return out


def merge_recordings(meta: dict, recording_ids: list, log_path: Path) -> dict:
    """Splice 2+ already-rated recordings into one longer dance (tools/ref_edit.py's
    concat_motions -- a short hermite bridge between each join, clipped back to this robot's own
    joint limits) and return a new pseudo-recording pointing at the result. It's registered into
    the project's recordings exactly like an uploaded take (same rate_out/work/<label>/ layout),
    so build_reference and everything downstream treats it the same way -- no special-casing."""
    import sys
    import numpy as np
    sys.path.insert(0, str(TOOLS))
    import ref_edit

    recs = {r["id"]: r for r in meta["recordings"]}
    labels = [recs[rid]["label"] for rid in recording_ids]
    parts = []
    for rid in recording_ids:
        label = recs[rid].get("key") or recs[rid]["label"]   # files live under the name used when it was rated
        try:        # join the dance as it will be trained: with its own fixes, edits and the current foot-grounding setting
            from . import results as _results
            _results.prepare_training_motion(meta["id"], label)
        except Exception as e:  # noqa: BLE001 -- merge with the files as they are
            with open(log_path, "a") as f:
                f.write(f"[merge] could not refine {label}: {e}\n")
        csv_path = DATA / meta["id"] / "rate_out" / "work" / label / f"{label}_gmr_ground_30hz.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"{label} hasn't been rated/extracted yet -- rate it first")
        parts.append(np.loadtxt(csv_path, delimiter=","))

    merged = ref_edit.concat_motions(parts, 30)
    merged_label = ("merged-" + "-".join(labels))[:80]
    out_dir = DATA / meta["id"] / "rate_out" / "work" / merged_label
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{merged_label}_gmr_ground_30hz.csv"
    np.savetxt(out_csv, merged, delimiter=",", fmt="%.6f")
    Path(str(out_csv) + ".orig").unlink(missing_ok=True)       # a copy from an earlier merge of the same dances would be stale

    with open(log_path, "a") as f:
        f.write(f"[merge] {' + '.join(labels)} -> {merged_label} ({len(merged)} frames = {len(merged) / 30:.1f}s)\n")

    used = {r["id"] for r in meta["recordings"]}
    n = len(meta["recordings"]) + 1
    while f"m{n}" in used:      # ids stay unique even after a merged dance was removed
        n += 1
    return {"id": f"m{n}", "label": merged_label,
            "filename": f"{merged_label} (merged)", "path": str(out_csv), "side_of": None,
            "status": "merged", "merged_from": recording_ids}


# ---------------------------------------------------------------------------
# 2. build a training reference from the winning recording
# ---------------------------------------------------------------------------
def _wait_file_stable(path: Path, timeout=600, poll=1.0, stable_for=2.0) -> bool:
    start = time.time()
    last_size = -1
    stable_since = None
    while time.time() - start < timeout:
        if path.exists():
            sz = path.stat().st_size
            if sz == last_size and sz > 0:
                stable_since = stable_since or time.time()
                if time.time() - stable_since >= stable_for:
                    return True
            else:
                stable_since = None
            last_size = sz
        time.sleep(poll)
    return False


def build_reference(meta: dict, recording_id: str, log_path: Path) -> dict:
    rec = next(r for r in meta["recordings"] if r["id"] == recording_id)
    label = rec.get("key") or rec["label"]
    work = DATA / meta["id"] / "rate_out" / "work" / label
    ground_csv = work / f"{label}_gmr_ground_30hz.csv"
    if not ground_csv.exists():
        raise FileNotFoundError(f"no ground-fixed CSV for {label} -- run rating first")
    try:        # edits, fixes and the stance-aware foot grounding (see results.prepare_training_motion)
        from . import results as _results
        _results.prepare_training_motion(meta["id"], label)
    except Exception as e:  # noqa: BLE001 -- never block a build on this; the CSV is still ground-fixed by the rating run
        with open(log_path, "a") as f:
            f.write(f"[build] could not refine the training motion: {e}\n")

    ref_dir = DATA / meta["id"] / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    end_csv = ref_dir / f"{label}_end_30hz.csv"
    intro_csv = ref_dir / f"{label}_intro_30hz.csv"
    npz_path = ref_dir / f"{label}_intro.npz"

    def log(line):
        with open(log_path, "a") as f:
            f.write(line + "\n")

    # 1. auto-detect a calm cut point
    out = subprocess.run(
        ["bash", "-lc", _conda(ENV_GMR, f"python {shlex.quote(str(SCRIPTS / 'auto_cut.py'))} {shlex.quote(str(ground_csv))}")],
        capture_output=True, text=True,
    )
    m = re.search(r"t_cut=([\d.]+)", out.stdout)
    if not m:
        raise RuntimeError(f"auto_cut.py failed: {out.stdout}\n{out.stderr}")
    t_cut = float(m.group(1))
    log(f"[reference] auto-detected calm point at {t_cut:.2f}s")

    # 2. calm ending (1s blend + 1s hold)
    cmd = _conda(ENV_GMR, f"python {shlex.quote(str(TOOLS / 'add_ending.py'))} "
                           f"{shlex.quote(str(ground_csv))} {shlex.quote(str(end_csv))} {t_cut:.3f} 1.0 1.0")
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    log(r.stdout + r.stderr)
    if not end_csv.exists():
        raise RuntimeError("add_ending.py did not produce an output file")

    # 3. 2s-to-start-pose + 1s hold intro
    cmd = _conda(ENV_GMR, f"python {shlex.quote(str(TOOLS / 'add_intro.py'))} "
                           f"{shlex.quote(str(end_csv))} {shlex.quote(str(intro_csv))} 2.0 1.0")
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    log(r.stdout + r.stderr)
    if not intro_csv.exists():
        raise RuntimeError("add_intro.py did not produce an output file")

    # 4. CSV (30 Hz) -> npz (50 Hz). This script never exits on its own once it saves -- wait for the
    # file to stop growing, then kill the process group (same workaround the runbooks use by hand).
    if npz_path.exists():
        npz_path.unlink()
    cmd = _conda(ENV_ISAAC, f"python scripts/mimic/csv_to_npz.py -f {shlex.quote(str(intro_csv))} "
                            f"--input_fps 30 --output_name {shlex.quote(str(npz_path))} --headless")
    proc = _run(cmd, cwd=UNITREE_RL_LAB, log_path=log_path)
    ok = _wait_file_stable(npz_path, timeout=300)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    if not ok:
        raise RuntimeError("csv_to_npz.py never produced a stable .npz file")
    log(f"[reference] wrote {npz_path}")
    return {"npz": str(npz_path), "csv": str(intro_csv), "t_cut": t_cut}


def reference_fingerprint(meta: dict, rec: dict) -> str:
    """What a training reference was made from: the recording's motion as it came out of rating (its untouched copy if the
    foot fix or fixes changed the working file), the fixes and time edits made to it, and the foot-grounding setting.
    If none of that changed since a reference was built, building it again would give the same thing."""
    import hashlib
    from . import results as _r
    label = rec.get("key") or rec["label"]
    csv = DATA / meta["id"] / "rate_out" / "work" / label / f"{label}_gmr_ground_30hz.csv"
    base = csv.with_name(csv.name + ".orig")
    base = base if base.exists() else csv
    h = hashlib.sha1()
    h.update(label.encode())
    if base.exists():
        h.update(base.read_bytes())
    for pth in (_r.fixes_path(meta["id"], label, "unitree_g1"), _r.edit_path(meta["id"], label, "unitree_g1")):
        if pth.exists():
            h.update(pth.read_bytes())
    h.update(f"{_r.current_ground(meta['id'])}|{_r.current_plant(meta['id'])}".encode())
    return h.hexdigest()


def reference_is_current(meta: dict, rec: dict) -> bool:
    """True when the project's training reference is already built from this recording and nothing it depends on has changed
    since, so 'Build' can go straight to the training set-up instead of waiting for a rebuild."""
    ref = meta.get("reference")
    if not ref or not Path(ref.get("npz", "")).exists():
        return False
    label = rec.get("key") or rec["label"]
    built_from = ref.get("recording_id") or (Path(ref["npz"]).stem.removesuffix("_intro") == label and rec["id"])
    if built_from != rec["id"]:
        return False
    try:
        fp = reference_fingerprint(meta, rec)
    except Exception:  # noqa: BLE001
        return False
    if ref.get("fingerprint"):
        return ref["fingerprint"] == fp
    return False


def smooth_reference(meta: dict, log_path: Path, mode: str = "auto") -> dict:
    """mode='auto': auto-detect frames where a joint or a hand moves faster than this robot can
    safely track (tools/ref_edit.py's auto_safety_ops, using the G1's own URDF joint-speed limits
    plus the ~3.5 m/s "too fast to be safe near a person" hand-speed line from the Schuhplattler
    project notes) and smooth only those windows, with a gentle ease in/out -- the rest of the
    dance, and its style, is left as is. mode='whole': one light, uniform pass over the entire
    dance instead (no windows, so no boundary to ease into/out of at all). Either way the previous
    reference is kept (never silently overwritten) so the before/after is visible."""
    import sys
    import numpy as np
    sys.path.insert(0, str(TOOLS))
    import ref_edit

    ref = meta["reference"]
    # older projects built before "csv" was saved alongside "npz" -- the 30hz CSV sits next to the
    # npz under the same stem (reference/<label>_intro.npz -> reference/<label>_intro_30hz.csv)
    npz_p = Path(ref["npz"])
    src_csv = Path(ref["csv"]) if ref.get("csv") else npz_p.with_name(npz_p.stem + "_30hz.csv")
    if not src_csv.exists():
        raise FileNotFoundError(f"can't find the source CSV for this reference ({src_csv}) -- rebuild it first")
    label = src_csv.stem.replace("_intro_30hz", "").replace("_safe_30hz", "").replace("_smooth_30hz", "")
    tag = "smooth" if mode == "whole" else "safe"
    ref_dir = DATA / meta["id"] / "reference"
    gen = len(meta.get("reference_history", [])) + 1
    out_csv = ref_dir / f"{label}_{tag}{gen}_30hz.csv"
    edits_path = ref_dir / f"{label}_{tag}{gen}_edits.json"
    npz_path = ref_dir / f"{label}_{tag}{gen}.npz"

    def log(line):
        with open(log_path, "a") as f:
            f.write(line + "\n")

    m = np.loadtxt(src_csv, delimiter=",")
    if mode == "whole":
        ops = ref_edit.whole_video_smooth_op(m, 30)
        info = {"mode": "whole", "frames_flagged": len(m), "windows": 1, "windows_still_over": 0}
    else:
        ops, info = ref_edit.auto_safety_ops(m, 30)
        info["mode"] = "auto"
    if not ops:
        log("[safety] nothing flagged -- reference is already within this robot's limits")
        return {"changed": False, **info}

    d, _, errors = ref_edit.apply(m, ops)
    np.savetxt(out_csv, d, delimiter=",", fmt="%.6f")
    edits_path.write_text(json.dumps({"base": src_csv.name, "ops": ops}, indent=2))
    log(f"[safety] mode={mode}: {info['frames_flagged']} frames in {info['windows']} window(s) smoothed -> {out_csv}")

    if npz_path.exists():
        npz_path.unlink()
    cmd = _conda(ENV_ISAAC, f"python scripts/mimic/csv_to_npz.py -f {shlex.quote(str(out_csv))} "
                            f"--input_fps 30 --output_name {shlex.quote(str(npz_path))} --headless")
    proc = _run(cmd, cwd=UNITREE_RL_LAB, log_path=log_path)
    ok = _wait_file_stable(npz_path, timeout=300)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    if not ok:
        raise RuntimeError("csv_to_npz.py never produced a stable .npz file")
    log(f"[safety] wrote {npz_path}")
    return {"changed": True, "npz": str(npz_path), "csv": str(out_csv), "edits": str(edits_path), **info}


# ---------------------------------------------------------------------------
# pose editor -- in-browser segment/joint editing on top of tools/ref_edit.py. The op math (smooth,
# reduce, offset, pose, speed, cut) already lives there and is shared with the CLI and
# smooth_reference above; this only adds forward kinematics (for drawing a 3D skeleton) and a small
# numerical IK solver (for drag-to-pose editing), then saves through the same CSV -> csv_to_npz.py
# path smooth_reference uses, so edits made in the browser land in the project directly instead of
# needing a copy-pasted edits.json run through the CLI by hand.
# ---------------------------------------------------------------------------
_EDITOR: dict = {}


def _editor_env():
    if not _EDITOR:
        import sys
        sys.path.insert(0, str(TOOLS))
        import ref_edit
        from motion_check import SDK, load_urdf, quat_xyzw, axis_angle
        J, LIM = load_urdf(ref_edit.DEFAULT_URDF)
        order, todo, known = [], dict(J), {"pelvis"}
        while todo:
            for c, j in list(todo.items()):
                if j["parent"] in known:
                    order.append(c); known.add(c); del todo[c]
        _EDITOR.update(ref_edit=ref_edit, SDK=SDK, J=J, LIM=LIM, order=order,
                        quat_xyzw=quat_xyzw, axis_angle=axis_angle)
    return _EDITOR


def _editor_fk(row, env, mats=None):
    """World position of every URDF link for one 36-col row (root pos(3) + quat xyzw(4) + 29 SDK
    joints), chaining from the pelvis -- the same walk ref_edit.hand_speeds() does, generalized to
    every link instead of just the two hands, so the whole skeleton can be drawn."""
    import numpy as np
    J, SDK, quat_xyzw, axis_angle = env["J"], env["SDK"], env["quat_xyzw"], env["axis_angle"]
    I = {n: i for i, n in enumerate(SDK)}
    T = {"pelvis": (np.asarray(row[:3], dtype=float), quat_xyzw(*row[3:7]))}
    out = {"pelvis": [float(v) for v in row[:3]]}
    if mats is not None:
        mats["pelvis"] = T["pelvis"][1]
    for c in env["order"]:
        j = J[c]
        P0, R0 = T[j["parent"]]
        Rc = R0 @ j["R"]
        if j["type"] == "revolute":
            Rc = Rc @ axis_angle(j["axis"], row[7 + I[j["name"]]])
        P = P0 + R0 @ j["xyz"]
        T[c] = (P, Rc)
        out[c] = P.tolist()
        if mats is not None:
            mats[c] = Rc
    return out


def _editor_inertials(env):
    """{link: (mass, centre-of-mass offset in the link frame)} from the robot's URDF, read once."""
    if "inertial" not in env:
        import numpy as np
        import xml.etree.ElementTree as ET
        ine = {}
        for l in ET.parse(env["ref_edit"].DEFAULT_URDF).getroot().findall("link"):
            i = l.find("inertial")
            if i is None or i.find("mass") is None:
                continue
            o = i.find("origin")
            ine[l.get("name")] = (float(i.find("mass").get("value")),
                                  np.array([float(v) for v in (o.get("xyz") if o is not None and o.get("xyz") else "0 0 0").split()]))
        env["inertial"] = ine
    return env["inertial"]


def _editor_rots(rows, env):
    """Orientation (quaternion x,y,z,w) of every link for every frame, in env order ('pelvis' first), so the browser
    can place the robot's real body parts. Returns (link names, [frame][link] -> [x, y, z, w])."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    names = ["pelvis"] + list(env["order"])
    ine = _editor_inertials(env)
    out, com = [], []
    for r in rows:
        mats = {}
        pos = _editor_fk(r, env, mats)
        q = Rotation.from_matrix(np.stack([mats[n] for n in names])).as_quat()
        out.append(np.round(q, 5).tolist())
        tot, acc = 0.0, np.zeros(3)      # whole-body centre of mass: the mass-weighted mean of every link's own centre
        for n, (mass, c) in ine.items():
            if n in pos:
                acc += mass * (np.asarray(pos[n]) + mats[n] @ c); tot += mass
        com.append(np.round(acc / tot, 4).tolist() if tot else [0.0, 0.0, 0.0])
    return names, out, com


def _editor_load_csv(meta: dict):
    import numpy as np
    ref = meta["reference"]
    npz_p = Path(ref["npz"])
    src_csv = Path(ref["csv"]) if ref.get("csv") else npz_p.with_name(npz_p.stem + "_30hz.csv")
    if not src_csv.exists():
        raise FileNotFoundError(f"can't find the source CSV for this reference ({src_csv}) -- rebuild it first")
    return np.loadtxt(src_csv, delimiter=","), src_csv


def editor_data(meta: dict) -> dict:
    """Everything the browser pose editor needs for one project: every frame's full-skeleton joint
    positions (so the 3D view never has to do its own forward kinematics) plus the hand-speed curve
    the rest of the safety tooling already flags unsafe stretches with."""
    env = _editor_env()
    d, src_csv = _editor_load_csv(meta)
    hv = env["ref_edit"].hand_speeds(d, 30, env["J"]).tolist()
    bones = [[c, env["J"][c]["parent"]] for c in env["order"]]
    skeleton = [_editor_fk(d[f], env) for f in range(len(d))]
    rot_links, rots, com = _editor_rots(d, env)
    return {
        "rot_links": rot_links, "rots": rots, "com": com,
        "fps": 30, "frames": len(d), "joint_names": env["SDK"],
        "parts": list(env["ref_edit"].PARTS.keys()), "hand_speed": hv,
        "skeleton": skeleton, "bones": bones, "base": src_csv.name,
    }


def editor_preview(meta: dict, ops: list) -> dict:
    """Apply `ops` (tools/ref_edit.py's op format) without saving, for a live before/after."""
    env = _editor_env()
    d, _ = _editor_load_csv(meta)
    out, _, errors = env["ref_edit"].apply(d, ops, fps=30)
    skeleton = [_editor_fk(out[f], env) for f in range(len(out))]
    hv = env["ref_edit"].hand_speeds(out, 30, env["J"]).tolist()
    _, rots_, com_ = _editor_rots(out, env)
    return {"frames": len(out), "skeleton": skeleton, "hand_speed": hv, "rots": rots_, "com": com_,
            "errors": [{"index": i, "message": m} for i, m in errors]}


_IK_CHAINS = {
    "left_arm": ("left_rubber_hand", ["left_shoulder_pitch_joint", "left_shoulder_roll_joint",
                                       "left_shoulder_yaw_joint", "left_elbow_joint"]),
    "right_arm": ("right_rubber_hand", ["right_shoulder_pitch_joint", "right_shoulder_roll_joint",
                                         "right_shoulder_yaw_joint", "right_elbow_joint"]),
    "left_leg": ("left_ankle_roll_link", ["left_hip_pitch_joint", "left_hip_roll_joint",
                                           "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint"]),
    "right_leg": ("right_ankle_roll_link", ["right_hip_pitch_joint", "right_hip_roll_joint",
                                             "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint"]),
}


def editor_ik(meta: dict, frame: int, chain: str, target: list, ops: list | None = None) -> tuple:
    """Damped-least-squares IK over just the dragged limb's own joints (finite-difference Jacobian,
    ~40 small steps) -- cheap enough to run per drag release. Returns {joint: delta_rad}, the exact
    shape ref_edit.py's `pose` op already expects (it was designed for exactly this: deltas found
    by dragging a hand/foot in a browser editor)."""
    import numpy as np
    env = _editor_env()
    if chain not in _IK_CHAINS:
        raise ValueError(f"unknown chain {chain!r}")
    ee_link, joints = _IK_CHAINS[chain]
    SDK = env["SDK"]
    I = {n: i for i, n in enumerate(SDK)}
    d, _ = _editor_load_csv(meta)
    if ops:        # solve from the pose the person is looking at: the edits made so far are already in it, and the new
        d, _, _errors = env["ref_edit"].apply(d, ops, fps=30)      # deltas are added on top of them (not on top of the original)
    if not (0 <= frame < len(d)):
        raise ValueError(f"frame {frame} out of range")
    row = d[frame].copy()
    tgt = np.array(target, dtype=float)
    orig = row.copy()
    LIM = env["LIM"]
    lo = {jn: (LIM.get(jn) or (-1e9, 1e9))[0] for jn in joints}
    hi = {jn: (LIM.get(jn) or (-1e9, 1e9))[1] for jn in joints}

    def ee_pos(r):
        return np.array(_editor_fk(r, env)[ee_link])

    best_row, best_err = row.copy(), np.linalg.norm(tgt - ee_pos(row))
    for _ in range(25):
        cur = ee_pos(row)
        err = tgt - cur
        if np.linalg.norm(err) < 1e-4:
            break
        h = 1e-3
        Jm = np.zeros((len(joints), 3))  # (n_joints, 3): row k = d(ee_pos)/d(q_k)
        for k, jn in enumerate(joints):
            c = 7 + I[jn]
            row[c] += h
            Jm[k] = (ee_pos(row) - cur) / h
            row[c] -= h
        JJt = Jm.T @ Jm + 5e-3 * np.eye(3)  # (3,3) damped -- keeps steps sane near singularities
        step = np.clip(Jm @ np.linalg.solve(JJt, err), -0.15, 0.15)
        for k, jn in enumerate(joints):
            c = 7 + I[jn]
            row[c] = float(np.clip(row[c] + step[k], lo[jn], hi[jn]))  # stay within this robot's own URDF limits
        new_err = np.linalg.norm(tgt - ee_pos(row))
        if new_err < best_err:
            best_row, best_err = row.copy(), new_err
    return ({jn: round(float(best_row[7 + I[jn]] - orig[7 + I[jn]]), 5) for jn in joints}, round(float(best_err), 4))


def editor_save(meta: dict, ops: list, log_path: Path) -> dict:
    """Apply `ops` and write a new reference generation -- same save pattern smooth_reference uses
    above (new CSV -> csv_to_npz.py in the Isaac Lab env -> new npz) -- so edits made in the browser
    land directly in the project instead of the copy-paste-into-the-CLI round trip the old editor
    needed. The previous reference is kept, never silently overwritten."""
    import numpy as np
    env = _editor_env()
    d, src_csv = _editor_load_csv(meta)
    out, _, errors = env["ref_edit"].apply(d, ops, fps=30)
    if errors:
        raise ValueError("; ".join(f"op {i}: {m}" for i, m in errors))

    label = src_csv.stem
    for suffix in ("_intro_30hz", "_safe_30hz", "_smooth_30hz", "_edit_30hz"):
        label = re.sub(re.escape(suffix) + r"\d*$", "", label)
    ref_dir = DATA / meta["id"] / "reference"
    gen = len(meta.get("reference_history", [])) + 1
    out_csv = ref_dir / f"{label}_edit{gen}_30hz.csv"
    edits_path = ref_dir / f"{label}_edit{gen}_edits.json"
    npz_path = ref_dir / f"{label}_edit{gen}.npz"

    np.savetxt(out_csv, out, delimiter=",", fmt="%.6f")
    edits_path.write_text(json.dumps({"base": src_csv.name, "ops": ops}, indent=2))

    def log(line):
        with open(log_path, "a") as f:
            f.write(line + "\n")
    log(f"[editor] applying {len(ops)} edit(s) -> {out_csv}")

    if npz_path.exists():
        npz_path.unlink()
    cmd = _conda(ENV_ISAAC, f"python scripts/mimic/csv_to_npz.py -f {shlex.quote(str(out_csv))} "
                            f"--input_fps 30 --output_name {shlex.quote(str(npz_path))} --headless")
    proc = _run(cmd, cwd=UNITREE_RL_LAB, log_path=log_path)
    ok = _wait_file_stable(npz_path, timeout=300)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    if not ok:
        raise RuntimeError("csv_to_npz.py never produced a stable .npz file")
    log(f"[editor] wrote {npz_path}")
    return {"npz": str(npz_path), "csv": str(out_csv), "edits": str(edits_path)}


# ---------------------------------------------------------------------------
# 3. smoke test + training
# ---------------------------------------------------------------------------
def reference_seconds(npz_path: str) -> float:
    import numpy as np
    d = np.load(npz_path)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    return len(d["joint_pos"]) / fps


def recommend_iterations(duration_s: float) -> int:
    """Calibrated on this project's own training runs: a 15 s dance needed ~30,000 iterations for a
    real-robot-ready policy, and a 2-minute dance was estimated at ~60,000-100,000 (longer motions need
    relatively fewer iterations per second, not more -- there's more motion to learn but also more
    varied starting points to sample). Fits iterations = a * duration^0.47 through both points."""
    duration_s = max(duration_s, 3.0)
    return int(round(8366 * duration_s ** 0.4716, -2))


# Mirrors unitree_rl_lab's residual_env_cfg.py TERRAIN_CATALOG/DR groups (plain data copy -- that
# module needs Isaac Sim's omni/pxr to import, so the web process can't import it directly). Keep
# the two in step if the real catalog changes.
TERRAIN_CATALOG = [
    ("flat", "Flat floor"),
    ("rough", "Slightly uneven floor (up to 1 cm bumps)"),
    ("stone", "Stone-like floor (up to 2.5 cm bumps)"),
    ("slope_gentle", "Gentle slope (up to 3°)"),
    ("slope_steep", "Steeper slope (up to 6°)"),
    ("slope_extreme", "Very steep slope (up to 17°)"),
]
TERRAIN_DEFAULT = ["flat", "rough", "stone", "slope_gentle"]

DR_GROUPS = [
    ("sensor_noise", "Sensor noise",
     "Small random noise added to the robot's measured joint angles/speeds and body rotation rate — "
     "makes the policy robust to a real sensor never reading perfectly."),
    ("gains", "Motor strength (PD gains)",
     "Randomizes each motor's stiffness/damping ±25% — so the policy isn't tuned to one exact motor."),
    ("mass", "Robot weight distribution",
     "Randomizes every link's mass ±30% — covers manufacturing variation, cables, payload."),
    ("friction", "Floor grip",
     "Randomizes how slippery or grippy the floor is — pick the range below."),
    ("latency", "Control delay",
     "Adds 0–20 ms of random delay to actions — real motors and networks aren't instant."),
    ("extras", "Sim-to-real extras",
     "Motor zero-point drift, battery/cable weight shift, motor rotor inertia, IMU drift — a bundle "
     "of small real-hardware imperfections."),
]
DR_DEFAULT = {"sensor_noise", "gains", "mass", "friction", "latency", "extras"}


def _dr_env(train_config: dict) -> dict:
    tc = train_config or {}
    dr = tc.get("dr") or {}
    env = {f"G1_PILOT_DR_{key.upper()}": ("1" if dr.get(key, key in DR_DEFAULT) else "0") for key, _, _ in DR_GROUPS}
    env["G1_PILOT_FRICTION"] = tc.get("friction_level", "mixed")
    if env["G1_PILOT_FRICTION"] == "custom":      # the person's own grip range
        env["G1_PILOT_FRICTION_MIN"] = str(tc.get("friction_min", 0.2))
        env["G1_PILOT_FRICTION_MAX"] = str(tc.get("friction_max", 2.0))
    env["G1_PILOT_TERRAIN_KEYS"] = ",".join(tc.get("terrain_keys") or TERRAIN_DEFAULT)
    return env


def smoke_signature(meta: dict) -> str:
    """What the quick check depends on: the training reference and the real-world changes / floors it runs with.
    The number of steps does not matter to it (it only runs 5), so changing only that does not need a new check."""
    import hashlib
    tc = meta.get("train_config") or {}
    ref = meta.get("reference") or {}
    try:
        mtime = int(Path(ref.get("npz", "")).stat().st_mtime)
    except OSError:
        mtime = 0
    custom = tc.get("friction_level") == "custom"
    parts = {"npz": ref.get("npz"), "mtime": mtime, "dr": {k: bool(v) for k, v in sorted((tc.get("dr") or {}).items())},
             "grip": tc.get("friction_level", "mixed"), "grip_range": [tc.get("friction_min"), tc.get("friction_max")] if custom else None,
             "terrain": sorted(tc.get("terrain_keys") or [])}
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def run_smoke(meta: dict, npz_path: str, log_path: Path, run_name: str) -> subprocess.Popen:
    env = {MOTION_ENV_VAR: npz_path, **_dr_env(meta.get("train_config"))}
    cmd = _conda(ENV_ISAAC, f"python scripts/rsl_rl/train.py --headless --task {GENERIC_TASK} "
                            f"--num_envs 64 --max_iterations 5 --run_name {shlex.quote(run_name)}")
    return _run(cmd, cwd=UNITREE_RL_LAB, log_path=log_path, env=env)


def smoke_ok(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    text = log_path.read_text(errors="ignore")
    if re.search(r"Traceback|Error|CUDA out of memory", text):
        return False
    # rsl_rl prints iterations 0-indexed, so --max_iterations 5 ends at "4/5", never "5/5"
    return bool(re.search(r"Learning iteration 4/5", text))


def start_training(meta: dict, npz_path: str, max_iterations: int, run_name: str) -> dict:
    log_path = DATA / meta["id"] / "train" / f"{run_name}.log"
    env = {MOTION_ENV_VAR: npz_path, **_dr_env(meta.get("train_config"))}
    cmd = _conda(ENV_ISAAC, f"python scripts/rsl_rl/train.py --headless --task {GENERIC_TASK} "
                            f"--max_iterations {max_iterations} --run_name {shlex.quote(run_name)}")
    proc = _run(cmd, cwd=UNITREE_RL_LAB, log_path=log_path, env=env)
    return {"pid": proc.pid, "log": str(log_path), "run_name": run_name, "max_iterations": max_iterations,
            "npz": npz_path, "started": time.time()}


def _find_checkpoint(training: dict) -> Path:
    """rsl_rl prefixes the run_name we pass with its own timestamp, so the actual run folder
    isn't exactly training['run_name'] -- find it by suffix match, then take its newest checkpoint."""
    run_dirs = sorted(UNITREE_RL_LAB.glob(f"logs/rsl_rl/g1_schuhplattler_residual/*_{training['run_name']}"))
    if not run_dirs:
        raise FileNotFoundError(f"no training-run folder found for run '{training['run_name']}'")
    ckpts = sorted(run_dirs[-1].glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint (model_*.pt) found in {run_dirs[-1]}")
    return ckpts[-1]


def start_preview(meta: dict, log_path: Path, video_length: int | None = None) -> dict:
    """Play the trained checkpoint and record a short video via play.py's built-in --video flag
    (same mechanism Isaac Lab always uses for this). ~50 Hz control rate (decimation 4 @ 200 Hz
    physics), so video_length defaults to the reference's own duration plus a safety margin.
    Uses the exact npz this checkpoint was trained on (not necessarily the project's current
    reference -- the two can differ if the reference was rebuilt/smoothed after training)."""
    ckpt = _find_checkpoint(meta["training"])
    npz_path = meta["training"].get("npz") or meta["reference"]["npz"]
    if video_length is None:
        video_length = int(reference_seconds(npz_path) * 50) + 150
    env = {MOTION_ENV_VAR: npz_path, **_dr_env(meta.get("train_config"))}
    cmd = _conda(ENV_ISAAC, f"python scripts/rsl_rl/play.py --headless --num_envs 1 --task {GENERIC_TASK} "
                            f"--checkpoint {shlex.quote(str(ckpt))} --video --video_length {video_length}")
    proc = _run(cmd, cwd=UNITREE_RL_LAB, log_path=log_path, env=env)
    return {"pid": proc.pid, "log": str(log_path), "checkpoint": str(ckpt), "video_length": video_length,
            "run_dir": str(ckpt.parent), "started": time.time()}


def find_preview_video(preview: dict) -> str | None:
    video_dir = Path(preview["run_dir"]) / "videos" / "play"
    if not video_dir.exists():
        return None
    vids = sorted(video_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    return str(vids[-1]) if vids else None


_MUJOCO_RESULT_RE = re.compile(
    r"nominal:\s*(OK|FELL[^\n]*?)\s+of\s+([\d.]+)\s*s\s+joint rmse\s+([\d.]+)\s*rad\s+body err\s+([\d.]+)\s*cm")


def start_mujoco_preview(meta: dict, log_path: Path, azimuth: float = 45.0, elevation: float = -15.0,
                          distance: float = 3.0, quality: str = "full") -> dict:
    """Render the trained checkpoint in MuJoCo instead of Isaac Sim, using the project's own
    tools/../sim2sim/sim2sim_dance.py (needs only mujoco+torch+numpy -- no Isaac Sim, so it starts
    in seconds instead of ~45s and the camera angle is a plain CLI flag). This is also the
    project's real sim2sim check: the printed joint-tracking RMSE and body-position error are
    parsed back out and shown alongside the video, not just the picture.
    quality='preview' renders at quarter resolution (a couple of seconds instead of ~15, so you can
    check the angle looks right before spending the time on a full-res 'full' render)."""
    ckpt = _find_checkpoint(meta["training"])
    npz_path = meta["training"].get("npz") or meta["reference"]["npz"]
    # 270 is not a multiple of 16 (H.264's macroblock size), so imageio/libx264 silently pads the
    # encoded stream to 272 while the container still claims 270 -- that mismatch is what makes
    # Chrome's decoder choke on an inter-frame partway through playback ("Failed to send video
    # packet for decoding"), intermittently, since it depends on which frame lands on a GOP boundary.
    # 1280x720 (the 'full' case) is already a clean multiple of 16, which is why only 'preview' hit this.
    w, h = (480, 272) if quality == "preview" else (1280, 720)
    video_path = DATA / meta["id"] / f"mujoco_{quality}.mp4"
    qpos_path = DATA / meta["id"] / "mujoco_qpos.npz"
    if video_path.exists():
        video_path.unlink()
    cmd = _conda(ENV_MUJOCO,
                 f"python sim2sim_dance.py --checkpoint {shlex.quote(str(ckpt))} --motion {shlex.quote(str(npz_path))} "
                 f"--action mimic --record {shlex.quote(str(video_path))} --record_qpos {shlex.quote(str(qpos_path))} "
                 f"--width {w} --height {h} --cam_azimuth {azimuth} --cam_elevation {elevation} --cam_distance {distance}")
    proc = _run(cmd, cwd=SIM2SIM, log_path=log_path)
    return {"pid": proc.pid, "log": str(log_path), "checkpoint": str(ckpt), "video": str(video_path),
            "qpos": str(qpos_path), "quality": quality, "azimuth": azimuth, "elevation": elevation,
            "distance": distance, "started": time.time()}


ROBUSTNESS_WIDEN = {"normal": 1.0, "harder": 1.5, "much_harder": 2.0}
# sim2sim_dance.py's own --terrain choices (a smaller, different set from TERRAIN_CATALOG above, which is for
# training itself); flatbox is a control case (same height-0 boxes used under rough/stone, instead of the plane)
ROBUSTNESS_TERRAIN = [("flat", "Flat floor (even, no bumps)"), ("flatbox", "Flat floor (boxes, control case)"),
                      ("rough", "Slightly uneven floor (up to 1 cm bumps)"),
                      ("stone", "Stone-like floor (up to 2.5 cm bumps)"), ("slope", "Sloped floor (5% grade)")]
_ROBUSTNESS_LINE_RE = re.compile(r"\[robustness\] (\d+)/(\d+) done")


def start_robustness_test(meta: dict, log_path: Path, runs: int, widen: str, terrain: str, procs: int = 8) -> dict:
    """Stress-test the project's current trained checkpoint with many randomized rollouts (varied motor strength,
    weight, floor grip and control delay, same mechanism as training's own domain randomization, optionally widened)
    instead of the single nominal MuJoCo check -- a success rate across conditions, not just one pass/fail. CPU-only
    (MuJoCo + multiprocessing), so it does not need the GPU a training run holds."""
    ckpt = _find_checkpoint(meta["training"])
    npz_path = meta["training"].get("npz") or meta["reference"]["npz"]
    out_dir = DATA / meta["id"] / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"run_{int(time.time())}"
    cmd = _conda(ENV_MUJOCO,
                 f"python sim2sim_dance.py --checkpoint {shlex.quote(str(ckpt))} --motion {shlex.quote(str(npz_path))} "
                 f"--action mimic --runs {runs} --widen {ROBUSTNESS_WIDEN[widen]} --terrain {shlex.quote(terrain)} "
                 f"--procs {procs} --name {shlex.quote(name)} --out {shlex.quote(str(out_dir))}")
    proc = _run(cmd, cwd=SIM2SIM, log_path=log_path)
    return {"pid": proc.pid, "log": str(log_path), "checkpoint": str(ckpt), "runs": runs, "widen": widen,
            "terrain": terrain, "json": str(out_dir / f"{name}.json"), "started": time.time()}


def robustness_progress(robustness: dict) -> dict:
    """Live progress across the whole batch: how many of runs*len(terrains) rollouts are done so far, walking
    the current floor's log for the in-progress count (floors before it already contributed their full share)."""
    terrains = robustness.get("terrains") or [robustness["terrain"]]
    runs = robustness.get("runs", 0)
    idx = robustness.get("current_index", 0)
    running = pid_alive(robustness.get("pid", 0))
    done_this = 0
    log_path = Path(robustness["log"]) if robustness.get("log") else None
    if log_path and log_path.exists():
        matches = _ROBUSTNESS_LINE_RE.findall(log_path.read_text(errors="ignore"))
        if matches:
            done_this = int(matches[-1][0])
    done = idx * runs + done_this
    total = runs * len(terrains)
    failed = (not running) and not robustness.get("done") and done_this < runs
    return {"running": running, "done": done, "total": total, "failed": failed,
            "floor_index": idx, "floor_total": len(terrains),
            "floor_key": terrains[idx] if idx < len(terrains) else None}


def reconcile_robustness(meta: dict) -> dict:
    """Mirrors reconcile_status() for the robustness test: if the worker (or a restart of this server) left it
    with no result and no error recorded, but the process is no longer running, settle it now instead of the
    page showing 'running' forever. A restart mid-batch can only recover the floor that had already finished
    when it hit -- the in-process loop over the rest of the floors is gone, so that is reported as an error.

    Between floors the previous floor's subprocess is dead and the next one hasn't started yet -- on disk
    that looks identical to "a restart abandoned this job". jobs.is_in_flight() is what tells them apart:
    while this process's worker thread is still stepping through the batch, skip reconciling entirely."""
    r = meta.get("robustness")
    if not r or r.get("error") or r.get("done"):
        return meta
    from . import jobs
    if jobs.is_in_flight(meta["id"]) or pid_alive(r.get("pid", 0)):
        return meta
    terrains = r.get("terrains") or [r.get("terrain")]
    idx = r.get("current_index", 0)
    cur = terrains[idx] if idx < len(terrains) else None
    try:
        if cur and Path(r.get("json", "")).exists():
            r.setdefault("results", {})[cur] = robustness_result(r)
        if cur in (r.get("results") or {}) and idx + 1 >= len(terrains):
            r["done"] = True
        else:
            r["error"] = "the server restarted before this batch finished -- run it again"
    except Exception as e:  # noqa: BLE001
        r["error"] = str(e)
    from . import projects
    projects.save(meta)
    return meta


def robustness_result(robustness: dict) -> dict:
    """Turn the saved <name>.json (same shape sim2sim_dance.py's own --runs/--name writes) into the summary the
    Robustness Test page shows: a success rate, why and when the failures fell, and tracking quality on the ones
    that finished -- the same numbers the script itself prints, just structured for the page."""
    import numpy as np

    path = Path(robustness["json"])
    if not path.exists():
        raise FileNotFoundError("the robustness test did not finish -- see its log")
    data = json.loads(path.read_text())
    runs = data.get("runs") or []
    n = len(runs)
    ok = [r for r in runs if r["success"]]
    fails = [r for r in runs if not r["success"]]
    out = {"n": n, "ok": len(ok), "pct": round(100 * len(ok) / n, 1) if n else None, "nominal": data.get("nominal")}
    if fails:
        tf = sorted(r["t_fail"] for r in fails if r.get("t_fail") is not None)
        causes = {}
        for r in fails:
            c = r.get("cause") or "unknown"
            causes[c] = causes.get(c, 0) + 1
        out["fail"] = {"median_s": round(float(np.median(tf)), 2) if tf else None,
                        "min_s": round(tf[0], 2) if tf else None, "max_s": round(tf[-1], 2) if tf else None,
                        "causes": sorted(causes.items(), key=lambda kv: -kv[1])}
    if ok:
        out["ok_stats"] = {"joint_rmse": round(float(np.mean([r["joint_rmse"] for r in ok])), 3),
                            "body_err_cm": round(100 * float(np.mean([r["body_err"] for r in ok])), 1)}
    return out


def mujoco_preview_result(preview: dict) -> dict:
    text = Path(preview["log"]).read_text(errors="ignore") if Path(preview["log"]).exists() else ""
    video_ok = Path(preview["video"]).exists()
    m = _MUJOCO_RESULT_RE.search(text)
    out = {"video_ok": video_ok, "skeleton_ok": bool(preview.get("qpos")) and Path(preview["qpos"]).exists()}
    if m:
        out.update(ok=m.group(1) == "OK", duration=float(m.group(2)),
                    joint_rmse=float(m.group(3)), body_err_cm=float(m.group(4)))
    return out


def _deploy_joint_ids(ckpt: Path) -> list:
    """The Isaac-Lab-index -> real-robot-SDK-index map this checkpoint's run was trained with (same file
    build_deploy_package reads), used to put a MuJoCo check's Isaac-order joint angles into SDK order."""
    import yaml

    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: list(l.construct_sequence(n)))
    run_deploy_yaml = ckpt.parent / "params" / "deploy.yaml"
    if not run_deploy_yaml.exists():
        raise FileNotFoundError(f"no params/deploy.yaml next to the checkpoint ({run_deploy_yaml})")
    return yaml.load(run_deploy_yaml.read_text(), Loader=_Loader)["joint_ids_map"]


def mujoco_skeleton_data(meta: dict) -> dict:
    """The MuJoCo check's recorded run (mujoco_qpos.npz), reshaped for the same browser 3D viewer the pose editor
    uses -- an interactive, orbitable view of the actual sim2sim run, not just its rendered video."""
    import numpy as np

    preview = meta.get("mujoco_preview") or {}
    qpos_path = Path(preview.get("qpos", ""))
    if not qpos_path.exists():
        raise FileNotFoundError("no recorded run for this MuJoCo check yet -- run it again")
    z = np.load(qpos_path)
    ids = _deploy_joint_ids(_find_checkpoint(meta["training"]))
    T = len(z["dof_pos"])
    sdk_q = np.zeros_like(z["dof_pos"])
    sdk_q[:, ids] = z["dof_pos"]
    rq = z["root_quat"]  # wxyz
    rows = np.concatenate([z["root_pos"], rq[:, [1, 2, 3, 0]], sdk_q], axis=1)  # -> xyzw, matching _editor_fk's row format

    env = _editor_env()
    skeleton = [_editor_fk(rows[f], env) for f in range(T)]
    rot_links, rots, com = _editor_rots(rows, env)
    fps = float(np.asarray(z["fps"]).reshape(-1)[0])
    return {"fps": fps, "frames": T, "skeleton": skeleton, "bones": [[c, env["J"][c]["parent"]] for c in env["order"]],
            "rot_links": rot_links, "rots": rots, "com": com}


_ITER_RE = re.compile(r"Learning iteration (\d+)/(\d+)")
_FIELD_RE = re.compile(r"Mean episode length:\s*([\d.]+)|Episode_Termination/time_out:\s*([\d.]+)|"
                        r"Metrics/motion/error_body_pos:\s*([\d.]+)|ETA:\s*([\d:]+)|Mean reward:\s*(-?[\d.]+)")


def training_status(training: dict) -> dict:
    log_path = Path(training["log"])
    running = pid_alive(training["pid"])
    if not log_path.exists():
        return {"running": running, "iteration": 0, "max_iterations": training["max_iterations"]}
    text = log_path.read_text(errors="ignore")
    iters = _ITER_RE.findall(text)
    iteration, total = (int(iters[-1][0]), int(iters[-1][1])) if iters else (0, training["max_iterations"])
    tail = "\n".join(text.splitlines()[-40:])
    ep_len = time_out = body_pos = eta = reward = None
    for m in _FIELD_RE.finditer(tail):
        if m.group(1): ep_len = float(m.group(1))
        if m.group(2): time_out = float(m.group(2))
        if m.group(3): body_pos = float(m.group(3))
        if m.group(4): eta = m.group(4)
        if m.group(5): reward = float(m.group(5))
    failed = bool(re.search(r"Traceback|CUDA out of memory", text[-4000:]))
    return {
        "running": running, "failed": failed, "iteration": iteration, "max_iterations": total,
        "episode_length": ep_len, "time_out": time_out, "body_pos_error": body_pos, "eta": eta, "reward": reward,
    }


def _last_checkpoint_iter(training: dict):
    try:
        return int(_find_checkpoint(training).stem.split("_")[1])
    except Exception:  # noqa: BLE001 -- no checkpoint saved yet
        return None


def training_outcome(training: dict, user_stopped: bool = False) -> dict:
    """How a training run ended, so the page can say the truth: finished, stopped by the person, or interrupted
    (power cut, restart, out of memory, a crash). A run that ends before its last step without the person stopping it
    is 'interrupted'; the log tells which kind."""
    st = training_status(training)
    it, mx = st["iteration"], st["max_iterations"]
    out = {"iteration": it, "max_iterations": mx, "checkpoint_iter": _last_checkpoint_iter(training), "at": time.time(), "why": "", "error_line": ""}
    if user_stopped:
        out["reason"] = "user"
        return out
    if it >= mx - 1:
        out["reason"] = "finished"
        return out
    out["reason"] = "interrupted"
    tail = ""
    try:
        tail = Path(training["log"]).read_text(errors="ignore")[-6000:]
    except OSError:
        pass
    if "CUDA out of memory" in tail or "OutOfMemoryError" in tail:
        out["why"] = "gpu_memory"
    elif re.search(r"(^|\n)Killed\b", tail):
        out["why"] = "killed"
    elif "Traceback" in tail:
        out["why"] = "error"
        lines = [l for l in tail.splitlines() if l.strip()]
        out["error_line"] = next((l.strip()[:240] for l in reversed(lines) if re.match(r"^[A-Za-z_.]*(Error|Exception)\b", l.strip())), "")
    else:
        out["why"] = "unknown"      # nothing written: the usual sign of a power cut, a restart or a closed session
    return out


def stop_training(meta: dict) -> dict:
    """Stop the running training on the person's request: remember that it was them, then end the whole process group
    (the run was started in its own session). What was saved so far is kept."""
    t = meta["training"]
    outcome = training_outcome(t, user_stopped=True)
    t["end"] = outcome
    from . import projects
    projects.save(meta)
    pid = t["pid"]
    try:
        pgid = os.getpgid(pid)
        os.killpg(pgid, signal.SIGTERM)
        for _ in range(30):
            if not pid_alive(pid):
                break
            time.sleep(0.5)
        if pid_alive(pid):
            os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return outcome


def training_history(training: dict, max_points: int = 150) -> list:
    """Per-iteration metric time series for the progress chart, downsampled to at most
    max_points rows so the page stays light even on a very long run."""
    log_path = Path(training["log"])
    if not log_path.exists():
        return []
    text = log_path.read_text(errors="ignore")
    blocks = _ITER_RE.split(text)
    rows = []
    for i in range(1, len(blocks) - 2, 3):
        seg = blocks[i + 2]
        ep_len = time_out = body_pos = reward = None
        for m in _FIELD_RE.finditer(seg):
            if m.group(1): ep_len = float(m.group(1))
            if m.group(2): time_out = float(m.group(2))
            if m.group(3): body_pos = float(m.group(3))
            if m.group(5): reward = float(m.group(5))
        if ep_len is None and time_out is None and body_pos is None and reward is None:
            continue
        rows.append({
            "iteration": int(blocks[i]),
            "episode_length": ep_len, "time_out": time_out, "body_pos_error": body_pos, "reward": reward,
        })
    if len(rows) > max_points:
        step = len(rows) / max_points
        rows = [rows[int(i * step)] for i in range(max_points)]
    return rows


# ---------------------------------------------------------------------------
# 4. music sync (optional, for the MuJoCo preview) and the real-robot deploy package
# ---------------------------------------------------------------------------
def mux_music(video_path: Path, music_path: Path, offset_s: float, out_path: Path) -> bool:
    """Lay the project's uploaded music under a (silent) preview video, delayed by offset_s so the
    student can line the beat up with the actual dance move instead of the standing intro."""
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-itsoffset", str(max(0.0, offset_s)), "-i", str(music_path),
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_path)],
        capture_output=True, text=True,
    )
    return out_path.exists()


def build_deploy_package(meta: dict, log_path: Path, preferred_dir: str | None = None) -> dict:
    """Package everything needed to run this trained policy on the real robot without a laptop
    tether: policy.onnx, a cleaned deploy.yaml, and the training reference re-ordered to the real
    robot's SDK joint order at 50 Hz (the exact file the policy was trained against -- its intro
    and calm ending are already baked in, nothing to rebuild).

    Uses the project's own deploy/export_onnx.py instead of Isaac Lab's built-in ONNX export: the
    built-in one is broken for the rsl_rl version installed here (TorchScript hits a None
    `._distribution` on export) -- export_onnx.py works around it by rebuilding the actor MLP
    directly from the checkpoint's state dict and exporting that instead. Same technique already
    used for the real v3s_floor deploy package (deploy/schuhplattler_v3s/)."""
    import numpy as np
    import yaml

    ckpt = _find_checkpoint(meta["training"])
    npz_path = meta["training"].get("npz") or meta["reference"]["npz"]
    out_dir = DATA / meta["id"] / "deploy"
    (out_dir / "exported").mkdir(parents=True, exist_ok=True)
    (out_dir / "params").mkdir(parents=True, exist_ok=True)

    def log(line):
        with open(log_path, "a") as f:
            f.write(line + "\n")

    # 1. ONNX export
    onnx_path = out_dir / "exported" / "policy.onnx"
    export_script = G1_PILOT / "deploy" / "export_onnx.py"
    cmd = _conda(ENV_ISAAC, f"python {shlex.quote(str(export_script))} export "
                            f"{shlex.quote(str(ckpt))} {shlex.quote(str(onnx_path))}")
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    log(r.stdout + r.stderr)
    if not onnx_path.exists():
        raise RuntimeError("ONNX export failed -- see deploy_package.log")

    # 2. deploy.yaml, cleaned: the C++ JointPositionAction only reads scale/offset/clip, and the
    # residual_*/ref_*/delay_substeps_range fields are residual-action-only (this project trains
    # with the full mimic action -- see the "full action beat pure residual" result) plus a Python
    # !!python/tuple YAML tag the C++ loader can't parse.
    run_deploy_yaml = ckpt.parent / "params" / "deploy.yaml"
    if not run_deploy_yaml.exists():
        raise FileNotFoundError(f"no params/deploy.yaml next to the checkpoint ({run_deploy_yaml})")

    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: list(l.construct_sequence(n)))
    d = yaml.load(run_deploy_yaml.read_text(), Loader=_Loader)
    ids = d["joint_ids_map"]
    act = d["actions"]["JointPositionAction"]
    for k in [k for k in list(act) if k.startswith(("residual", "ref_", "delay"))] + ["command_name"]:
        act.pop(k, None)
    (out_dir / "params" / "deploy.yaml").write_text(
        yaml.safe_dump(d, sort_keys=False, default_flow_style=None, width=110)
    )
    log("[deploy] wrote params/deploy.yaml (dropped residual-action-only fields)")

    # 3. reference CSV: npz (Isaac joint order, already 50 Hz with intro/ending baked in) -> SDK order
    z = np.load(npz_path)
    jp = z["joint_pos"]
    sdk_q = np.zeros_like(jp)
    sdk_q[:, ids] = jp
    rq = z["body_quat_w"][:, 0]  # wxyz
    rows = np.concatenate([z["body_pos_w"][:, 0], rq[:, [1, 2, 3, 0]], sdk_q], axis=1)
    csv_name = f"{meta['id']}_50hz.csv"
    np.savetxt(out_dir / "params" / csv_name, rows, fmt="%.6f", delimiter=",")
    fps = float(np.asarray(z["fps"]).reshape(-1)[0])
    duration_s = (len(rows) - 1) / fps
    log(f"[deploy] wrote params/{csv_name}: {len(rows)} frames at {fps:.0f} Hz = {duration_s:.2f}s")

    # 4. config_snippet.yaml: the actual Unitree controller button-combo entry, same shape as the
    # real Dance-102/Gangnam Style/Schuhplattler ones in deploy/robots/g1_29dof/config/config.yaml --
    # read that file (this machine's) to suggest an FSM id and LT(2s)+direction combo that aren't
    # already taken, instead of guessing blind. Still worth double-checking on whatever robot you
    # actually deploy to, since its config.yaml may differ from this dev machine's.
    base_name = re.sub(r"[^a-zA-Z0-9]+", "_", (meta.get("name") or meta["id"])).strip("_") or "Dance"
    fsm_name = f"Mimic_{base_name}"
    folder_name = base_name.lower()
    real_config = UNITREE_RL_LAB / "deploy" / "robots" / "g1_29dof" / "config" / "config.yaml"
    used_ids, used_dirs = set(), set()
    if real_config.exists():
        rc = yaml.safe_load(real_config.read_text())
        for spec in (rc.get("FSM", {}).get("_") or {}).values():
            if isinstance(spec, dict) and "id" in spec:
                used_ids.add(spec["id"])
        for tr in (rc.get("FSM", {}).get("Velocity", {}).get("transitions") or {}).values():
            m = re.search(r"LT\(2s\)\s*\+\s*(\w+)\.on_pressed", str(tr))
            if m:
                used_dirs.add(m.group(1))
    # Also avoid colliding with another project's package built on this same machine but not yet
    # pasted into any robot's config.yaml -- two students building packages around the same time
    # would otherwise both read the same "next free" id/combo from the file above and collide.
    from . import projects as _projects
    for other in _projects.list_projects():
        dp = other.get("deploy_package")
        if other.get("id") != meta["id"] and dp:
            if dp.get("fsm_id") is not None:
                used_ids.add(dp["fsm_id"])
            if dp.get("fsm_combo"):
                used_dirs.add(dp["fsm_combo"])
    next_id = max(used_ids, default=100) + 1
    if preferred_dir:
        if preferred_dir in used_dirs:
            raise ValueError(f"{preferred_dir} is already used by another dance -- pick a different direction")
        combo_dir = preferred_dir
    else:
        combo_dir = next((d for d in ("right", "up", "down", "left") if d not in used_dirs), "right")

    (out_dir / "config_snippet.yaml").write_text(
        "# Paste into deploy/robots/g1_29dof/config/config.yaml on the robot's own computer.\n"
        f"# id {next_id} and button combo LT(2s) + {combo_dir}.on_pressed were picked by reading this dev\n"
        "# machine's current config.yaml (so they don't collide with Dance-102/Gangnam Style) and every\n"
        "# other project's own deploy package built on this machine (so two students working around the\n"
        "# same time don't get handed the same id/combo before either has pasted theirs in) -- still\n"
        "# re-check against whatever config.yaml is actually on the robot you're deploying to.\n"
        f"# Keep fps at {fps:.0f}: in the v3s experiments, playing a dance slower made it fall MORE often\n"
        "# in MuJoCo (0.9x a little worse, 0.75x/0.5x much worse) -- a slower fps is not gentler.\n"
        "#\n"
        "# 1) under FSM._ (enabled fsms):\n"
        f"    {fsm_name}:\n"
        f"      id: {next_id}\n"
        "      type: Mimic\n"
        "#\n"
        f"# 2) in FSM.Velocity.transitions, add (if LT(2s) + {combo_dir}.on_pressed is still free):\n"
        f"      {fsm_name}: LT(2s) + {combo_dir}.on_pressed\n"
        "#\n"
        "# 3) the state itself, next to the existing Mimic_* entries:\n"
        f"  {fsm_name}:\n"
        "    transitions:\n"
        "      Passive: LT + B.on_pressed\n"
        "      Velocity: RB + X.on_pressed\n"
        f"    fps: {fps:.0f}\n"
        f"    motion_file: config/policy/mimic/{folder_name}/params/{csv_name}\n"
        f"    policy_dir: config/policy/mimic/{folder_name}/\n"
        "    time_start: 0.0\n"
        f"    time_end: {duration_s:.2f}\n"
    )
    log(f"[deploy] wrote config_snippet.yaml: id={next_id}, combo=LT(2s)+{combo_dir}, fsm={fsm_name}")

    (out_dir / "README.txt").write_text(
        "G1 deploy package -- copy this whole folder onto the robot's OWN onboard computer and run it there;\n"
        "no laptop tether needed once it's copied over.\n\n"
        "1. Build deploy/robots/g1_29dof once (cmake + make -- see unitree_rl_lab/README.md's Deploy section).\n"
        f"2. Copy this package's exported/ and params/ into that robot's config/policy/mimic/{folder_name}/.\n"
        "3. Paste config_snippet.yaml into config/config.yaml (already filled in with an id and controller\n"
        "   button combo -- see that file's own comments).\n"
        "4. Run ./g1_ctrl on the robot's own computer. 'eth0' there is the robot's own internal motor\n"
        "   network, not a cable back to your laptop -- that's what makes it tether-free.\n\n"
        "Known simplification: default_joint_pos/offset in deploy.yaml are exported as-is from training\n"
        "(one randomized-domain sample), not hand-centred to the nominal stance the way the v3s package's\n"
        "deploy/schuhplattler_v3s/params/deploy.yaml is -- close enough to run, worth comparing if the\n"
        "standing pose looks off on first power-up.\n"
    )

    zip_path = DATA / meta["id"] / "deploy_package.zip"
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=out_dir)
    log(f"[deploy] wrote {zip_path}")
    return {"dir": str(out_dir), "zip": str(zip_path), "onnx": str(onnx_path), "csv": csv_name,
            "fsm_name": fsm_name, "fsm_id": next_id, "fsm_combo": combo_dir}
