import hashlib
import json
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import catalog, ik_overrides, jobs, pipeline, projects, robot_mesh, results as results_mod

HERE = Path(__file__).parent
NO_CACHE = {"Cache-Control": "no-cache"}  # media files get replaced in place (trim/overwrite): always revalidate
app = FastAPI(title="Robot Motion Studio")
app.mount("/static", StaticFiles(directory=str(HERE.parent / "static")), name="static")
templates = Jinja2Templates(directory=str(HERE.parent / "templates"))


def _asset_v(rel: str) -> int:
    """mtime of a static file, used as a cache-busting query string so an edited style.css/base.html
    asset is picked up by already-open tabs instead of being served stale from the browser's HTTP
    cache (StaticFiles sends no Cache-Control, so browsers may reuse an old copy on reload)."""
    p = HERE.parent / "static" / rel
    return int(p.stat().st_mtime) if p.exists() else 0


def render(request: Request, name: str, **ctx):
    return templates.TemplateResponse(request, name, {**ctx, "asset_v": _asset_v})


def _fmt_date(epoch: float) -> str:
    import datetime
    return datetime.datetime.fromtimestamp(epoch).strftime("%b %-d, %Y")


def _fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def _project_summary(p: dict) -> dict:
    """Pulls the date and the dance's own length (the longest non-side-angle recording) out of a
    project's raw meta, so the project list can show them without re-probing any video files."""
    main_recs = [r for r in p.get("recordings", []) if not r.get("side_of") and r.get("duration")]
    duration = max((r["duration"] for r in main_recs), default=None)
    return {
        **p,
        "date_label": _fmt_date(p["created"]) if p.get("created") else None,
        "duration_label": _fmt_duration(duration) if duration else None,
    }


# ---------------------------------------------------------------------------
@app.get("/")
def home(request: Request):
    return render(request, "guide.html", active="guide")


@app.get("/projects")
def projects_list(request: Request):
    summaries = [_project_summary(p) for p in projects.list_projects()]
    return render(request, "projects.html", active="projects", projects=summaries)


@app.post("/projects")
def projects_create(name: str = Form(...)):
    meta = projects.new_project(name)
    return RedirectResponse(f"/projects/{meta['id']}/upload", status_code=303)


@app.post("/projects/{pid}/rename")
async def project_rename(pid: str, request: Request):
    body = await request.json()
    meta = projects.rename_project(pid, body.get("name", ""))
    return JSONResponse({"name": meta["name"]})


@app.post("/projects/{pid}/delete")
def project_delete(pid: str):
    projects.delete_project(pid)
    return JSONResponse({"ok": True})


# ---------------------------------------------------------------------------
def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _backfill_media_info(pid: str) -> None:
    """Recordings uploaded before probe/hash were stored get them filled in on first view. The slow
    part (ffprobe, hashing) runs on a snapshot and only the resulting fields are merged into a freshly
    loaded meta, so a concurrent edit made meanwhile isn't overwritten."""
    found = {}
    for r in projects.load(pid)["recordings"]:
        p = Path(r.get("path") or "")
        if r.get("status") == "merged" or not p.is_file():
            continue
        extra = {}
        if "probe" not in r:
            extra["probe"] = pipeline.probe_video(p)
        if "sha1" not in r:
            extra["sha1"] = _sha1_file(p)
            extra["size"] = p.stat().st_size
        if extra:
            found[r["id"]] = extra
    if not found:
        return
    meta = projects.load(pid)
    for r in meta["recordings"]:
        r.update(found.get(r["id"], {}))
    projects.save(meta)


@app.get("/projects/{pid}/upload")
def upload_page(request: Request, pid: str):
    _backfill_media_info(pid)
    meta = projects.load(pid)
    seen: dict = {}
    for r in meta["recordings"]:
        r["warnings_list"] = pipeline.video_warnings(r["probe"]) if r.get("probe") else []
        sha = r.get("sha1")
        if sha:
            if sha in seen:
                r["warnings_list"].append({"level": "warn", "text": f'identical file to "{seen[sha]}"'})
            else:
                seen[sha] = r["label"]
    known_files = [{"name": r["filename"], "size": r["size"], "label": r["label"]}
                   for r in meta["recordings"] if r.get("size")]
    return render(request, "upload.html", active="upload", meta=meta, known_files_json=json.dumps(known_files).replace("<", "\\u003c"))


async def _ingest_recording(pid: str, file: UploadFile, side_of: str | None) -> dict:
    """Saves one uploaded video, generates its thumbnail/preview clip/duration, and records it as a
    new recording -- shared by the single-file and 1-camera/2-cameras (paired) upload routes.
    A same-named file already in uploads/ is never overwritten (that would silently swap the video
    under an existing recording); the new one gets a numeric suffix instead."""
    safe_name = Path(file.filename).name
    dest = projects.root(pid) / "uploads" / safe_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = 2
    while dest.exists():
        dest = dest.with_name(f"{Path(safe_name).stem}_{n}{Path(safe_name).suffix}")
        n += 1
    h = hashlib.sha1()
    size = 0
    with open(dest, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
            size += len(chunk)
    probe = pipeline.probe_video(dest)
    if not probe or not probe.get("width"):
        dest.unlink(missing_ok=True)
        raise ValueError(f'"{file.filename}" is not a readable video file')
    meta = projects.load(pid)
    rec = projects.add_recording(meta, file.filename, dest, side_of=side_of or None)
    thumb_path = projects.root(pid) / "uploads" / "thumbs" / f"{rec['id']}.jpg"
    clip_path = projects.root(pid) / "uploads" / "thumbs" / f"{rec['id']}_clip.mp4"
    thumb_ok = pipeline.generate_thumbnail(dest, thumb_path)
    clip_ok = pipeline.generate_preview_clip(dest, clip_path)
    duration = pipeline.video_duration(dest)
    meta = projects.load(pid)
    for r in meta["recordings"]:
        if r["id"] == rec["id"]:
            if thumb_ok:
                r["thumbnail"] = str(thumb_path)
            if clip_ok:
                r["preview_clip"] = str(clip_path)
            if duration:
                r["duration"] = duration
            r["probe"], r["sha1"], r["size"] = probe, h.hexdigest(), size
    projects.save(meta)
    return rec


@app.post("/projects/{pid}/recordings")
async def upload_recording(pid: str, file: UploadFile = File(...), side_of: str = Form("")):
    try:
        await _ingest_recording(pid, file, side_of)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse({"ok": True})


@app.post("/projects/{pid}/recordings/pair")
async def upload_recording_pair(pid: str, file_a: UploadFile = File(...), file_b: UploadFile = File(...)):
    """1-camera/2-cameras 'Add recording': both angles of the same take in one submission, linked
    together immediately (file_b as a side angle of file_a) instead of a separate upload + dropdown.
    All-or-nothing: if the second file turns out unreadable, the first isn't kept either."""
    try:
        rec_a = await _ingest_recording(pid, file_a, None)
        try:
            await _ingest_recording(pid, file_b, rec_a["id"])
        except ValueError:
            projects.delete_recording(projects.load(pid), rec_a["id"])
            raise
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse({"ok": True})


@app.post("/projects/{pid}/recordings/batch")
async def upload_recording_batch(pid: str, files: list[UploadFile] = File(...), side_of_idx: list[str] = Form([])):
    """'Multiple videos at once': several takes in one submission. Each file is its own recording by
    default; side_of_idx[i], if set, is the list-position of another uploaded file this one is a
    side angle of (so the pairing can be marked right at upload time instead of as a later step).
    An unreadable file is skipped (reported in `problems`), not allowed to sink the rest."""
    recs: list = []
    problems: list = []
    for file in files:
        try:
            recs.append(await _ingest_recording(pid, file, None))
        except ValueError as e:
            recs.append(None)
            problems.append(str(e))
    for i, idx_str in enumerate(side_of_idx):
        if not idx_str or i >= len(recs) or recs[i] is None:
            continue
        j = int(idx_str)
        if 0 <= j < len(recs) and j != i and recs[j] is not None:
            try:
                projects.set_side_of(projects.load(pid), recs[i]["id"], recs[j]["id"])
            except ValueError as e:
                problems.append(f'couldn\'t link "{files[i].filename}": {e}')
    added = sum(1 for r in recs if r)
    if not added:
        return JSONResponse({"error": "; ".join(problems) or "no files received", "added": 0}, status_code=400)
    return JSONResponse({"ok": True, "added": added, "problems": problems})


@app.get("/projects/{pid}/recordings/{rid}/thumb.jpg")
def recording_thumb(pid: str, rid: str):
    meta = projects.load(pid)
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    thumb = (rec or {}).get("thumbnail")
    if not thumb or not Path(thumb).exists():
        raise HTTPException(404, "no thumbnail")
    return FileResponse(thumb, media_type="image/jpeg", headers=NO_CACHE)


@app.get("/projects/{pid}/recordings/{rid}/clip.mp4")
def recording_clip(pid: str, rid: str):
    meta = projects.load(pid)
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    clip = (rec or {}).get("preview_clip")
    if not clip or not Path(clip).exists():
        raise HTTPException(404, "no preview clip")
    return FileResponse(clip, media_type="video/mp4", headers=NO_CACHE)


@app.post("/projects/{pid}/recordings/{rid}/rename")
async def recording_rename(pid: str, rid: str, request: Request):
    meta = projects.load(pid)
    body = await request.json()
    rec = projects.rename_recording(meta, rid, body.get("label", ""))
    return JSONResponse({"label": rec["label"]})


@app.post("/projects/{pid}/recordings/{rid}/delete")
def recording_delete(pid: str, rid: str):
    meta = projects.load(pid)
    projects.delete_recording(meta, rid)
    return JSONResponse({"ok": True})


@app.post("/projects/{pid}/recordings/{rid}/link")
async def recording_link(pid: str, rid: str, request: Request):
    meta = projects.load(pid)
    body = await request.json()
    try:
        rec = projects.set_side_of(meta, rid, body.get("side_of") or None)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return JSONResponse({"side_of": rec["side_of"]})


@app.get("/projects/{pid}/recordings/{rid}/raw")
def recording_raw(pid: str, rid: str):
    meta = projects.load(pid)
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec or not Path(rec["path"]).exists():
        raise HTTPException(404, "no such recording")
    src = Path(rec["path"])
    cache = projects.root(pid) / "uploads" / "thumbs" / f"{rid}_web.mp4"
    playable = pipeline.ensure_web_playable(src, cache)
    return FileResponse(playable, headers=NO_CACHE)


@app.get("/projects/{pid}/recordings/{rid}/info")
def recording_info(pid: str, rid: str):
    meta = projects.load(pid)
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec:
        raise HTTPException(404, "no such recording")
    linked = projects.find_linked(meta, rid)
    return JSONResponse({
        "duration": pipeline.video_duration(Path(rec["path"])),
        "fps": pipeline.video_fps(Path(rec["path"])),
        "linked_id": linked["id"] if linked else None,
        "linked_label": linked["label"] if linked else None,
        "linked_fps": pipeline.video_fps(Path(linked["path"])) if linked else None,
        "sync_offset": projects.get_sync_offset(meta, rid) if linked else None,
    })


@app.get("/projects/{pid}/recordings/{rid}/strip.jpg")
def recording_strip(pid: str, rid: str):
    """Filmstrip image for the trim timeline (generated on first request, cached beside the thumbnails)."""
    meta = projects.load(pid)
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec or not Path(rec["path"]).exists():
        raise HTTPException(404, "no such recording")
    src = Path(rec["path"])
    out = projects.root(pid) / "uploads" / "thumbs" / f"{rid}_strip.jpg"
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        probe = rec.get("probe") or pipeline.probe_video(src)
        aspect = (probe.get("width", 16) / probe.get("height", 9)) if probe.get("height") else 16 / 9
        if not pipeline.generate_filmstrip(src, out, pipeline.video_duration(src), aspect):
            raise HTTPException(500, "couldn't build filmstrip")
    return FileResponse(out, media_type="image/jpeg", headers=NO_CACHE)


@app.post("/projects/{pid}/recordings/{rid}/sync")
async def recording_sync(pid: str, rid: str, request: Request):
    """Saves the time offset between a main/side pair (linked_time - this_time for the same moment)
    so the next trim of the pair starts already aligned. offset=null clears it."""
    meta = projects.load(pid)
    body = await request.json()
    off = body.get("offset")
    try:
        projects.set_sync_offset(meta, rid, None if off is None else float(off))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return JSONResponse({"ok": True})


@app.post("/projects/{pid}/recordings/{rid}/thumbnail")
async def recording_set_thumbnail(pid: str, rid: str, request: Request):
    """Use the frame at `at` seconds as the recording's list thumbnail (and start of its hover clip) --
    the automatic frame is often mid-walk-in or black, which makes takes hard to tell apart."""
    meta = projects.load(pid)
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec or not Path(rec["path"]).exists():
        raise HTTPException(404, "no such recording")
    at = max(0.0, float((await request.json()).get("at", 0)))
    src = Path(rec["path"])
    thumbs = projects.root(pid) / "uploads" / "thumbs"
    thumb_path = thumbs / f"{rid}.jpg"
    clip_path = thumbs / f"{rid}_clip.mp4"
    thumb_path.unlink(missing_ok=True)
    clip_path.unlink(missing_ok=True)
    thumb_ok = pipeline.generate_thumbnail(src, thumb_path, at_seconds=at)
    clip_ok = pipeline.generate_preview_clip(src, clip_path, start=at)
    meta = projects.load(pid)
    for r in meta["recordings"]:
        if r["id"] == rid:
            if thumb_ok:
                r["thumbnail"] = str(thumb_path)
            if clip_ok:
                r["preview_clip"] = str(clip_path)
    projects.save(meta)
    return JSONResponse({"ok": thumb_ok})


@app.post("/projects/{pid}/recordings/{rid}/restore")
def recording_restore(pid: str, rid: str):
    """Undo an overwrite-trim by putting the kept original back."""
    meta = projects.load(pid)
    try:
        rec = projects.restore_original(meta, rid)
    except ValueError as e:
        raise HTTPException(400, str(e))
    src = Path(rec["path"])
    thumbs = projects.root(pid) / "uploads" / "thumbs"
    thumb_path, clip_path = thumbs / f"{rid}.jpg", thumbs / f"{rid}_clip.mp4"
    thumb_ok = pipeline.generate_thumbnail(src, thumb_path)
    clip_ok = pipeline.generate_preview_clip(src, clip_path)
    duration = pipeline.video_duration(src)
    meta = projects.load(pid)
    for r in meta["recordings"]:
        if r["id"] == rid:
            if thumb_ok:
                r["thumbnail"] = str(thumb_path)
            if clip_ok:
                r["preview_clip"] = str(clip_path)
            if duration:
                r["duration"] = duration
    projects.save(meta)
    return JSONResponse({"ok": True})


@app.post("/projects/{pid}/recordings/{rid}/trim")
async def recording_trim(pid: str, rid: str, request: Request):
    meta = projects.load(pid)
    rec = next((r for r in meta["recordings"] if r["id"] == rid), None)
    if not rec:
        raise HTTPException(404, "no such recording")
    body = await request.json()
    start, end = float(body["start"]), float(body["end"])
    mode = body.get("mode", "new")
    custom_label = (body.get("label") or "").strip() or None
    sync_linked = body.get("sync_linked", True)
    # The linked recording's own start, chosen independently by the user watching ITS footage for the
    # matching moment (two cameras rarely start at the exact same instant) -- defaults to the same
    # absolute start if they never touched that control. Either way it gets the SAME DURATION as the
    # main trim, not the same absolute [start, end]: duration is what has to match, not the numbers.
    linked_start = body.get("linked_start")
    linked_start = start if linked_start is None else float(linked_start)
    if end <= start:
        raise HTTPException(400, "end must be after start")

    def _trim_and_store(src_rec: dict, side_of: str | None, label_override: str | None, t_start: float, t_end: float) -> str:
        src = Path(src_rec["path"])
        trimmed = projects.root(pid) / "uploads" / f"{src_rec['id']}_trim_{int(time.time())}{src.suffix}"
        if not pipeline.trim_video(src, t_start, t_end, trimmed):
            raise HTTPException(500, f'ffmpeg trim failed for "{src_rec["label"]}" -- see thumbnail_errors.log')
        thumbs_dir = projects.root(pid) / "uploads" / "thumbs"
        thumb_path = thumbs_dir / f"{trimmed.stem}.jpg"
        clip_path = thumbs_dir / f"{trimmed.stem}_clip.mp4"
        thumb_ok = pipeline.generate_thumbnail(trimmed, thumb_path)
        clip_ok = pipeline.generate_preview_clip(trimmed, clip_path)
        duration = pipeline.video_duration(trimmed)
        m = projects.load(pid)
        if mode == "overwrite":
            projects.replace_recording_file(m, src_rec["id"], trimmed)
            out_id = src_rec["id"]
        else:
            new_rec = projects.add_recording(
                m, f"{Path(src_rec['filename']).stem}_trimmed{src.suffix}", trimmed, side_of=side_of
            )
            out_id = new_rec["id"]
        if label_override:
            projects.rename_recording(m, out_id, label_override)
        m = projects.load(pid)
        for r in m["recordings"]:
            if r["id"] == out_id:
                if thumb_ok:
                    r["thumbnail"] = str(thumb_path)
                if clip_ok:
                    r["preview_clip"] = str(clip_path)
                if duration:
                    r["duration"] = duration
        projects.save(m)
        return out_id

    # If this recording is one angle of a linked main/side pair (same take, filmed at the same time)
    # AND the user left "also cut the linked one" checked, trim both -- not just the one clicked. The
    # recording actually being edited (rid) always uses [start, end] from the timeline; its linked
    # partner uses [linked_start, linked_start + duration] instead, so it stays the same LENGTH without
    # assuming the two cameras started at the same instant. Only rid gets the custom label; its
    # auto-included partner keeps the usual filename-derived one.
    linked_pair_exists_before = projects.find_linked(meta, rid) is not None
    linked = projects.find_linked(meta, rid) if sync_linked else None
    is_rec_main = not rec.get("side_of")
    main_rec, side_rec = (rec, linked) if is_rec_main else (linked, rec)
    duration = end - start

    out_ids = []
    main_out_id = None
    if main_rec:
        t_start, t_end = (start, end) if main_rec["id"] == rid else (linked_start, linked_start + duration)
        main_out_id = _trim_and_store(main_rec, side_of=None, label_override=custom_label if main_rec["id"] == rid else f'{main_rec["label"]} (trimmed)' if mode == "new" else None, t_start=t_start, t_end=t_end)
        out_ids.append(main_out_id)
    if side_rec:
        side_of_value = main_out_id if mode == "new" else side_rec.get("side_of")
        t_start, t_end = (start, end) if side_rec["id"] == rid else (linked_start, linked_start + duration)
        out_ids.append(_trim_and_store(side_rec, side_of=side_of_value, label_override=custom_label if side_rec["id"] == rid else f'{side_rec["label"]} (trimmed)' if mode == "new" else None, t_start=t_start, t_end=t_end))

    # Both angles were cut so the same real moment now sits at the same time in each -> the pair is
    # aligned (offset 0) if the user had set a sync point, otherwise it's still unknown. Cutting only
    # one angle in place shifts its timeline, so any stored offset would be stale.
    m = projects.load(pid)
    if len(out_ids) == 2:
        projects.set_sync_offset(m, out_ids[0], 0.0 if body.get("synced") else None)
    elif mode == "overwrite" and linked_pair_exists_before:
        projects.set_sync_offset(m, out_ids[0], None)
    return JSONResponse({"ids": out_ids})


# ---------------------------------------------------------------------------
# Preview: choose the avatar and the robot the motion will be shown / retargeted on
# ---------------------------------------------------------------------------
def _preview_ids(pv: dict) -> tuple[set, set]:
    av = {a["id"] for a in catalog.AVATARS} | {a["id"] for a in pv["custom_avatars"]}
    rb = {r["id"] for r in catalog.ROBOTS if r["ready"]} | {r["id"] for r in pv["custom_robots"]}
    return av, rb


@app.get("/projects/{pid}/preview")
def preview_page(request: Request, pid: str):
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    rdef_real = ik_overrides.defaults(pv["robot"])
    # placeholder values when the robot has no GMR config (card hidden); if GMR itself isn't
    # installed on this machine at all, even unitree_g1's own defaults come back None too, so fall
    # back to the same neutral numbers ik_overrides.defaults() itself uses when a GMR file is
    # missing fields -- the card is hidden either way, these just keep the template from crashing
    NEUTRAL_RDEF = {"scale_legs": 0.9, "scale_torso": 0.9, "scale_arms": 0.8, "hands_weight": 10.0, "chest_weight": 10.0}
    rdef = rdef_real or ik_overrides.defaults("unitree_g1") or NEUTRAL_RDEF
    rcur = {**rdef, **ik_overrides.clean(pv["robot"], (pv.get("retarget") or {}).get(pv["robot"], {}))} if rdef_real else dict(rdef)
    return render(request, "preview.html", active="preview", meta=meta, pv=pv,
                  avatars=catalog.AVATARS, robots=catalog.ROBOTS, gmr_robots=catalog.GMR_SUPPORTED,
                  rdef=rdef, rcur=rcur, rlimits=ik_overrides.LIMITS, rhidden=rdef_real is None)


@app.get("/projects/{pid}/preview/retarget")
def preview_retarget(pid: str):
    """The retargeting settings for the robot that is selected right now (the page calls this when the robot changes)."""
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    dfl = ik_overrides.defaults(pv["robot"])
    if not dfl:
        return JSONResponse({"available": False})
    cur = {**dfl, **ik_overrides.clean(pv["robot"], (pv.get("retarget") or {}).get(pv["robot"], {}))}
    return JSONResponse({"available": True, "robot": pv["robot"], "defaults": dfl, "current": cur,
                         "limits": {k: list(v) for k, v in ik_overrides.LIMITS.items()}})


@app.post("/projects/{pid}/preview")
async def preview_select(pid: str, request: Request):
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    body = await request.json()
    av_ids, rb_ids = _preview_ids(pv)
    if "avatar" in body:
        if body["avatar"] not in av_ids:
            raise HTTPException(400, "unknown avatar")
        pv["avatar"] = body["avatar"]
    if "robot" in body:
        if body["robot"] not in rb_ids:
            raise HTTPException(400, "unknown or not-ready robot")
        pv["robot"] = body["robot"]
    if "retarget" in body:       # {key: value} for the current robot; null / {} resets to GMR's defaults
        pv.setdefault("retarget", {})
        raw = body["retarget"] if isinstance(body["retarget"], dict) else {}
        cleaned = ik_overrides.clean(pv["robot"], raw)
        if cleaned:
            pv["retarget"][pv["robot"]] = cleaned
        else:
            pv["retarget"].pop(pv["robot"], None)
    if "smoothing" in body:
        if body["smoothing"] not in results_mod.SMOOTHING:
            raise HTTPException(400, "unknown smoothing level")
        pv["smoothing"] = body["smoothing"]
    if "ground" in body:
        if body["ground"] not in ("on", "off"):
            raise HTTPException(400, "ground must be on or off")
        pv["ground"] = body["ground"]
    if "ground_plant_cm" in body:
        pv["ground_plant_cm"] = results_mod.clean_plant(body["ground_plant_cm"])
    projects.save_preview(meta, pv)
    return JSONResponse({"avatar": pv["avatar"], "robot": pv["robot"], "smoothing": pv["smoothing"], "ground": pv["ground"], "ground_plant_cm": pv["ground_plant_cm"],
                         "retarget": (pv.get("retarget") or {}).get(pv["robot"], {})})


@app.post("/projects/{pid}/preview/robot")
async def preview_add_robot(pid: str, request: Request):
    """Register a URDF that already sits on this computer (path typed by the user)."""
    import xml.etree.ElementTree as ET
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    body = await request.json()
    path = Path(str(body.get("path", "")).strip()).expanduser()
    if not path.is_file() or path.suffix.lower() != ".urdf":
        raise HTTPException(400, "That path is not a .urdf file on this computer.")
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise HTTPException(400, f"Could not read the URDF: {e}")
    if root.tag != "robot":
        raise HTTPException(400, "This file is not a URDF (no <robot> element).")
    joints = [j for j in root.iter("joint") if j.get("type") in ("revolute", "continuous", "prismatic")]
    name = (str(body.get("name", "")).strip() or root.get("name") or path.stem)[:60]
    nid = "robot_" + hashlib.sha1(str(path).encode()).hexdigest()[:8]
    pv["custom_robots"] = [r for r in pv["custom_robots"] if r["id"] != nid]
    entry = {"id": nid, "name": name, "path": str(path), "dof": len(joints), "links": len(list(root.iter("link")))}
    pv["custom_robots"].append(entry)
    pv["robot"] = nid
    projects.save_preview(meta, pv)
    return JSONResponse(entry)


@app.post("/projects/{pid}/preview/avatar")
async def preview_add_avatar(pid: str, file: UploadFile = File(...)):
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".glb", ".gltf", ".vrm", ".fbx", ".obj"):
        raise HTTPException(400, "Use a .glb, .gltf, .vrm, .fbx or .obj file.")
    nid = "avatar_" + hashlib.sha1(f"{file.filename}{time.time()}".encode()).hexdigest()[:8]
    d = projects.root(pid) / "avatars"
    d.mkdir(exist_ok=True)
    dest = d / f"{nid}{ext}"
    size = 0
    with dest.open("wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > 200 * (1 << 20):
                f.close(); dest.unlink(missing_ok=True)
                raise HTTPException(400, "That file is larger than 200 MB.")
            f.write(chunk)
    entry = {"id": nid, "name": Path(file.filename).stem[:60], "file": str(dest), "size": size}
    pv["custom_avatars"].append(entry)
    pv["avatar"] = nid
    projects.save_preview(meta, pv)
    return JSONResponse(entry)


@app.post("/projects/{pid}/preview/remove")
async def preview_remove(pid: str, request: Request):
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    body = await request.json()
    rid = body.get("id")
    for a in [a for a in pv["custom_avatars"] if a["id"] == rid]:
        Path(a["file"]).unlink(missing_ok=True)
    pv["custom_avatars"] = [a for a in pv["custom_avatars"] if a["id"] != rid]
    pv["custom_robots"] = [r for r in pv["custom_robots"] if r["id"] != rid]   # the URDF itself is never touched
    if pv["avatar"] == rid: pv["avatar"] = catalog.DEFAULT_AVATAR
    if pv["robot"] == rid: pv["robot"] = catalog.DEFAULT_ROBOT
    projects.save_preview(meta, pv)
    return JSONResponse({"avatar": pv["avatar"], "robot": pv["robot"]})


@app.post("/projects/{pid}/rate")
def rate(pid: str):
    jobs.enqueue("rate", pid)
    return RedirectResponse(f"/projects/{pid}/report", status_code=303)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Report: per-recording result (chosen robot + avatar), generated on request
# ---------------------------------------------------------------------------
def _rated_names(pid: str, meta: dict) -> list[str]:
    try:
        return [t["name"] for t in pipeline.load_results(meta)]
    except Exception:  # noqa: BLE001
        return []


@app.post("/projects/{pid}/results/generate")
async def results_generate(pid: str, request: Request):
    meta = pipeline.reconcile_status(projects.load(pid))
    pv = projects.get_preview(meta)
    body = await request.json()
    ok, why = results_mod.robot_support(pv["robot"], pv)
    if not ok:
        raise HTTPException(400, why)
    if pv["avatar"] not in {a["id"] for a in catalog.AVATARS}:
        raise HTTPException(400, "Custom avatars can be chosen, but they cannot be drawn yet. Pick Neutral, Male or Female.")
    names = _rated_names(pid, meta)
    asked = [n for n in body.get("takes", []) if n in names]
    if not asked:
        raise HTTPException(400, "Nothing to generate: those recordings have not been rated.")
    out = {n: results_mod.start(pid, n, pv["robot"], pv["avatar"], force=bool(body.get("force"))) for n in asked}
    return JSONResponse(out)


@app.get("/projects/{pid}/results/status")
def results_status(pid: str):
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    names = _rated_names(pid, meta)
    ok, why = results_mod.robot_support(pv["robot"], pv)
    return JSONResponse({
        "robot": pv["robot"], "avatar": pv["avatar"], "supported": ok, "why": why, "smoothing": results_mod.current_level(pid), "ground": results_mod.current_ground(pid),
        "takes": {n: results_mod.status(pid, n, pv["robot"], pv["avatar"]) for n in names},
    })


@app.get("/projects/{pid}/results/moments")
def results_moments(pid: str, take: str):
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    if take not in _rated_names(pid, meta):
        raise HTTPException(404, "no such recording")
    return JSONResponse(results_mod.moments(pid, take, pv["robot"], pv["avatar"]))


@app.post("/projects/{pid}/results/limits")
async def results_limits(pid: str, request: Request):
    """Set the thresholds of the problem-moment check ({limits: {...}}), or go back to the recommended ones ({reset: true})."""
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    body = await request.json()
    pv["moment_limits"] = {} if body.get("reset") else results_mod.clean_limits(body.get("limits"))
    projects.save_preview(meta, pv)
    return JSONResponse({"limits": results_mod.effective_limits(pid), "defaults": results_mod.DEFAULT_LIMITS,
                         "customised": bool(pv["moment_limits"])})


def _clean_fix(f: dict) -> dict:
    kind = f.get("kind")
    if kind not in ("jump", "fast", "limit", "twist"):
        raise HTTPException(400, "unknown kind of moment")
    try:
        t0, t1 = float(f["t0"]), float(f["t1"])
        joints = [str(j) for j in f["joints"]][:12]
        strength = min(0.2, max(0.03, float(f.get("strength", 0.08))))
    except (KeyError, TypeError, ValueError):
        raise HTTPException(400, "bad fix")
    if not (0 <= t0 <= t1 <= 600) or not joints:
        raise HTTPException(400, "bad time range")
    return {"t0": round(t0, 2), "t1": round(t1, 2), "joints": joints, "kind": kind,
            "action": "ease" if kind == "limit" else "smooth", "strength": strength}


@app.post("/projects/{pid}/results/fix")
async def results_fix(pid: str, request: Request):
    """One fix ({take, kind, t0, t1, joints, strength}) or many ({take, fixes: [...]}), applied together."""
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    body = await request.json()
    take = body.get("take")
    if take not in _rated_names(pid, meta):
        raise HTTPException(404, "no such recording")
    ok, why = results_mod.robot_support(pv["robot"], pv)
    if not ok:
        raise HTTPException(400, why)
    raw = body["fixes"] if isinstance(body.get("fixes"), list) else [body]
    if not raw or len(raw) > 60:
        raise HTTPException(400, "nothing to fix" if not raw else "too many fixes at once")
    fixes = [_clean_fix(f) for f in raw]
    try:
        st = results_mod.add_fix(pid, take, pv["robot"], pv["avatar"], fixes)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e))
    return JSONResponse({"state": st.get("state"), "applied": len(fixes), "fixes": len(results_mod.get_fixes(pid, take, pv["robot"]))})


@app.post("/projects/{pid}/results/edit")
async def results_edit(pid: str, request: Request):
    """Trim and speed edit of one result: {take, trim: [a, b] | null, speed: [{t0, t1, factor}]}. Times are in the original motion."""
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    body = await request.json()
    take = body.get("take")
    if take not in _rated_names(pid, meta):
        raise HTTPException(404, "no such recording")
    try:
        st = results_mod.set_edit(pid, take, pv["robot"], pv["avatar"], {"trim": body.get("trim"), "speed": body.get("speed")})
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e))
    return JSONResponse({"state": st.get("state"), "edit": results_mod.get_edit(pid, take, pv["robot"])})


@app.post("/projects/{pid}/results/fix/remove")
async def results_fix_remove(pid: str, request: Request):
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    body = await request.json()
    if body.get("take") not in _rated_names(pid, meta):
        raise HTTPException(404, "no such recording")
    try:
        results_mod.remove_fix(pid, body["take"], pv["robot"], pv["avatar"], int(body.get("index", -1)))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e))
    return JSONResponse({"fixes": len(results_mod.get_fixes(pid, body["take"], pv["robot"]))})


@app.post("/projects/{pid}/results/fix/update")
async def results_fix_update(pid: str, request: Request):
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    body = await request.json()
    if body.get("take") not in _rated_names(pid, meta):
        raise HTTPException(404, "no such recording")
    try:
        results_mod.update_fix(pid, body["take"], pv["robot"], pv["avatar"], int(body.get("index", -1)), float(body.get("strength", 0.1)))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e))
    return JSONResponse({"ok": True})


@app.post("/projects/{pid}/results/fix/reset")
async def results_fix_reset(pid: str, request: Request):
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    take = (await request.json()).get("take")
    if take not in _rated_names(pid, meta):
        raise HTTPException(404, "no such recording")
    try:
        results_mod.reset_fixes(pid, take, pv["robot"], pv["avatar"])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e))
    return JSONResponse({"fixes": 0})


@app.get("/projects/{pid}/results/file")
def results_file(pid: str, take: str, kind: str, dl: int = 0):
    meta = projects.load(pid)
    pv = projects.get_preview(meta)
    if take not in _rated_names(pid, meta):
        raise HTTPException(404, "no such recording")
    p, mt = results_mod.file_path(pid, take, pv["robot"], pv["avatar"], kind)
    if p is None or not p.exists():
        raise HTTPException(404, "not generated yet")
    fname = None
    if dl:
        ext = {"csv": "csv", "summary": "json"}.get(kind, "mp4")
        tag = {"csv": f"{pv['robot']}_joints", "summary": "summary"}.get(kind, kind)
        fname = f"{results_mod.slug(take)}_{tag}.{ext}"
    return FileResponse(p, media_type=mt, filename=fname, headers=NO_CACHE)


def _selection_labels(pv: dict) -> dict:
    av = {a["id"]: a["name"] for a in catalog.AVATARS} | {a["id"]: a["name"] for a in pv["custom_avatars"]}
    rb = {r["id"]: r["name"] for r in catalog.ROBOTS} | {r["id"]: r["name"] for r in pv["custom_robots"]}
    ok, why = results_mod.robot_support(pv["robot"], pv)
    dof = {r["id"]: r.get("dof") for r in catalog.ROBOTS} | {r["id"]: r.get("dof") for r in pv["custom_robots"]}
    return {"avatar": av.get(pv["avatar"], pv["avatar"]), "robot": rb.get(pv["robot"], pv["robot"]),
            "robot_id": pv["robot"], "avatar_id": pv["avatar"], "dof": dof.get(pv["robot"]), "supported": ok, "why": why,
            "builtin_robot": pv["robot"] in {r["id"] for r in catalog.ROBOTS},
            "builtin_avatar": pv["avatar"] in {a["id"] for a in catalog.AVATARS}}


@app.get("/projects/{pid}/report")
def report_page(request: Request, pid: str):
    meta = pipeline.reconcile_status(projects.load(pid))
    results = None
    if meta["status"] not in ("new", "uploaded", "queued", "rating", "error"):
        try:
            results = pipeline.load_results(meta)
        except Exception as e:  # noqa: BLE001 -- show a friendly banner instead of a 500 page
            meta["status"] = "error"
            meta["error"] = f"couldn't read the rating results: {e}"
    rec_by_label = {projects.rkey(r): r for r in meta["recordings"]}
    pv = projects.get_preview(meta)
    ref_take = ""
    try:       # which dance the project's training reference was built from (files are named <dance>_intro.npz)
        ref_take = Path((meta.get("reference") or {}).get("npz", "")).stem.removesuffix("_intro")
    except Exception:  # noqa: BLE001
        pass
    fresh = [r["id"] for r in meta["recordings"] if pipeline.reference_is_current(meta, r)] if meta.get("reference") else []
    return render(request, "report.html", active="report", meta=meta, results=results, rec_by_label=rec_by_label, ref_take=ref_take, ref_fresh=fresh,
                  sel=_selection_labels(pv))


@app.get("/projects/{pid}/report/status")
def report_status(pid: str):
    meta = pipeline.reconcile_status(projects.load(pid))
    data = {"status": meta["status"]}
    if meta.get("job"):
        data.update(pipeline.rating_status(meta))
    return JSONResponse(data)


@app.post("/projects/{pid}/merge")
def merge(request: Request, pid: str, recording_ids: list[str] = Form(...)):
    if len(recording_ids) >= 2:
        jobs.enqueue("merge", pid, recording_ids=recording_ids)
    if request.headers.get("x-fetch"):         # the page merges in the background and updates itself, no reload
        return JSONResponse({"ok": len(recording_ids) >= 2})
    return RedirectResponse(f"/projects/{pid}/report?merging=1#merged", status_code=303)


@app.post("/projects/{pid}/merged/remove")
async def merged_remove(pid: str, request: Request):
    """Remove a merged dance from the project. Only merged dances can be removed, never an uploaded recording; the recordings
    it was made from are untouched, and a training reference that was already built from it stays."""
    import shutil
    meta = projects.load(pid)
    body = await request.json()
    rec = next((r for r in meta["recordings"] if r["id"] == body.get("recording_id")), None)
    if not rec or rec.get("status") != "merged":
        raise HTTPException(404, "no such merged dance")
    if meta.get("status") in ("queued", "merging", "building_reference"):
        raise HTTPException(409, "The project is busy. Try again when the current job has finished.")
    meta["recordings"] = [r for r in meta["recordings"] if r["id"] != rec["id"]]
    if meta.get("best_recording") == rec["id"]:
        meta["best_recording"] = None
    projects.save(meta)
    work = (pipeline.DATA / pid / "rate_out" / "work").resolve()
    d = (work / (rec.get("key") or rec["label"])).resolve()
    if d.parent == work and d.is_dir():        # the merged motion files only; they can be made again by merging
        shutil.rmtree(d, ignore_errors=True)
    return JSONResponse({"ok": True})


@app.post("/projects/{pid}/build")
def build(pid: str, recording_id: str = Form(...), then: str = Form("")):
    meta = projects.load(pid)
    rec = next((r for r in meta["recordings"] if r["id"] == recording_id), None)
    if rec and meta.get("status") in ("rated", "reference_ready", "error") and pipeline.reference_is_current(meta, rec):
        # already built from this recording and nothing changed since: no waiting, go straight on
        if meta["status"] != "reference_ready":
            meta["status"] = "reference_ready"
            projects.save(meta)
        return RedirectResponse(f"/projects/{pid}/editor" if then == "editor" else f"/projects/{pid}/train", status_code=303)
    jobs.enqueue("reference", pid, recording_id=recording_id)
    # then=editor: the Train page waits for the build and carries on to the 3D editor by itself
    return RedirectResponse(f"/projects/{pid}/editor" if then == "editor" else f"/projects/{pid}/train", status_code=303)


@app.post("/projects/{pid}/safety")
def safety(pid: str, mode: str = Form("auto")):
    jobs.enqueue("safety", pid, mode=mode)
    return RedirectResponse(f"/projects/{pid}/train", status_code=303)


# ---------------------------------------------------------------------------
@app.get("/projects/{pid}/editor")
def editor_page(request: Request, pid: str):
    meta = pipeline.reconcile_status(projects.load(pid))
    building = meta.get("status") in ("queued", "building_reference")      # the editor waits for the new reference itself
    if not meta.get("reference") and not building:
        return RedirectResponse(f"/projects/{pid}/train", status_code=303)
    return render(request, "editor.html", active="edit", meta=meta, building=building)


@app.get("/projects/{pid}/editor/data")
def editor_data(pid: str):
    meta = projects.load(pid)
    try:
        return JSONResponse(pipeline.editor_data(meta))
    except Exception as e:  # noqa: BLE001 -- surface the real reason to the editor UI
        raise HTTPException(400, str(e))


@app.get("/projects/{pid}/editor/robot")
def editor_robot(pid: str):
    """Which thinned-out 3D meshes draw the robot's body in the pose editor (built on first use)."""
    try:
        env = pipeline._editor_env()
        return JSONResponse(robot_mesh.manifest("unitree_g1", Path(env["ref_edit"].DEFAULT_URDF)))
    except Exception as e:  # noqa: BLE001 -- the editor falls back to the stick figure
        raise HTTPException(500, f"no robot meshes: {e}")


@app.post("/projects/{pid}/editor/preview")
async def editor_preview(pid: str, request: Request):
    meta = projects.load(pid)
    body = await request.json()
    try:
        return JSONResponse(pipeline.editor_preview(meta, body.get("ops", [])))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, str(e))


@app.post("/projects/{pid}/editor/ik")
async def editor_ik(pid: str, request: Request):
    meta = projects.load(pid)
    body = await request.json()
    try:
        deltas, miss = pipeline.editor_ik(meta, int(body["frame"]), body["chain"], body["target"], body.get("ops") or [])
        return JSONResponse({"deltas": deltas, "miss_m": miss})     # miss_m: how far (m) the hand or foot stops short of the target
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, str(e))


@app.post("/projects/{pid}/editor/save")
async def editor_save(pid: str, request: Request):
    body = await request.json()
    jobs.enqueue("pose_edit", pid, ops=body.get("ops", []))
    return JSONResponse({"queued": True})


# ---------------------------------------------------------------------------
@app.get("/projects/{pid}/train")
def train_page(request: Request, pid: str):
    meta = pipeline.reconcile_status(projects.load(pid))
    status = None
    history = []
    if meta.get("training") and meta.get("status") in ("training", "trained"):      # never show an old run's numbers while something else is going on
        status = pipeline.training_status(meta["training"])
        history = pipeline.training_history(meta["training"])
    smoke_log_tail = ""
    if meta.get("smoke_log"):
        p = Path(meta["smoke_log"])
        if p.exists():
            smoke_log_tail = p.read_text(errors="ignore")[-2000:]
    recommended = None
    if meta.get("reference"):
        duration = pipeline.reference_seconds(meta["reference"]["npz"])
        rec_it = pipeline.recommend_iterations(duration)
        sec_per_it = 1.95
        tiers = [
            ("Quick test", min(2000, rec_it)),
            ("Recommended for this dance", rec_it),
            ("Thorough", rec_it * 2),
        ]
        rec_k = int(round(rec_it / 1000.0)) * 1000 or 1000          # the slider moves in steps of 1,000
        recommended = {
            "duration": round(duration, 1),
            "iterations": rec_it,
            "rec_k": rec_k, "quick_k": min(2000, rec_k), "thorough_k": rec_k * 2,
            "slider_max": max(10000, int(-(-rec_k * 3 // 5000)) * 5000), "sec_per_it": sec_per_it,
            "tiers": [{"label": lbl, "iterations": it, "hours": round(it * sec_per_it / 3600, 1)} for lbl, it in tiers],
        }
    return render(request, "train.html", active="train", meta=meta, status=status, history=history,
                  smoke_log_tail=smoke_log_tail, recommended=recommended,
                  dr_groups=pipeline.DR_GROUPS, dr_default=pipeline.DR_DEFAULT,
                  terrain_catalog=pipeline.TERRAIN_CATALOG, terrain_default=pipeline.TERRAIN_DEFAULT)


@app.get("/projects/{pid}/robustness")
def robustness_page(request: Request, pid: str):
    """Stress-test the project's current trained checkpoint with many randomized rollouts before deciding to
    deploy, retrain, or try again -- not just the single nominal MuJoCo check."""
    meta = pipeline.reconcile_robustness(projects.load(pid))
    ckpt_name = None
    if meta.get("training"):
        try:
            ckpt_name = pipeline._find_checkpoint(meta["training"]).name
        except Exception:  # noqa: BLE001 -- no checkpoint saved yet
            ckpt_name = None
    r = meta.get("robustness")
    running = bool(r) and not r.get("done") and not r.get("error")
    return render(request, "robustness.html", active="robustness", meta=meta, ckpt_name=ckpt_name,
                  r=r, running=running, terrain_catalog=pipeline.ROBUSTNESS_TERRAIN)


@app.post("/projects/{pid}/robustness/start")
def robustness_start(pid: str, runs: int = Form(100), widen: str = Form("normal"), terrain: list[str] = Form(...)):
    meta = projects.load(pid)
    if widen not in pipeline.ROBUSTNESS_WIDEN:
        raise HTTPException(400, "unknown difficulty")
    catalog = dict(pipeline.ROBUSTNESS_TERRAIN)
    terrains = [t for t in dict.fromkeys(terrain) if t in catalog]  # dedupe, keep catalog order of selection
    if not terrains:
        raise HTTPException(400, "pick at least one floor")
    runs = min(1024, max(64, runs))
    jobs.enqueue("robustness", pid, set_status=False, runs=runs, widen=widen, terrains=terrains)
    return RedirectResponse(f"/projects/{pid}/robustness", status_code=303)


@app.get("/projects/{pid}/robustness/status")
def robustness_status_route(pid: str):
    meta = pipeline.reconcile_robustness(projects.load(pid))
    r = meta.get("robustness")
    if not r:
        return JSONResponse({"state": "none"})
    if r.get("done"):
        return JSONResponse({"state": "done"})
    if r.get("error"):
        return JSONResponse({"state": "error", "error": r["error"]})
    return JSONResponse({"state": "running", **pipeline.robustness_progress(r)})


@app.post("/projects/{pid}/robustness/reset")
def robustness_reset(pid: str):
    """Back to the set-up form. The finished run's log and saved json stay on disk; only this project's 'current' pointer moves."""
    meta = projects.load(pid)
    if meta.get("robustness"):
        meta.setdefault("robustness_history", []).append(meta["robustness"])
        meta["robustness"] = None
        projects.save(meta)
    return RedirectResponse(f"/projects/{pid}/robustness", status_code=303)


@app.get("/projects/{pid}/deploy")
def deploy_page(request: Request, pid: str):
    """Everything after a training run: check it in MuJoCo (the project's real sim2sim check), watch it in the
    full simulator, add music for preview, then download the real-robot deploy package and copy it over."""
    meta = pipeline.reconcile_status(projects.load(pid))
    ckpt_name = None
    if meta.get("training"):
        try:
            ckpt_name = pipeline._find_checkpoint(meta["training"]).name
        except Exception:  # noqa: BLE001 -- no checkpoint saved yet (stopped very early, or still training)
            ckpt_name = None
    busy = meta.get("status") in ("training", "queued", "building_reference", "smoothing", "editing", "smoke_testing")
    status = pipeline.training_status(meta["training"]) if meta.get("training") else None
    history = pipeline.training_history(meta["training"]) if meta.get("training") else []
    return render(request, "deploy.html", active="deploy", meta=meta, ckpt_name=ckpt_name, busy=busy,
                  status=status, history=history)


@app.get("/projects/{pid}/train/status")
def train_status(pid: str):
    meta = pipeline.reconcile_status(projects.load(pid))
    data = {"status": meta["status"]}
    if meta.get("training"):
        data["training"] = pipeline.training_status(meta["training"])
        data["history"] = pipeline.training_history(meta["training"])
    return JSONResponse(data)


@app.post("/projects/{pid}/setup")
def setup(pid: str, max_iterations: int = Form(...), friction_level: str = Form("mixed"),
          friction_min: float = Form(0.2), friction_max: float = Form(2.0),
          terrain_keys: list[str] = Form([]),
          dr_sensor_noise: bool = Form(False), dr_gains: bool = Form(False), dr_mass: bool = Form(False),
          dr_friction: bool = Form(False), dr_latency: bool = Form(False), dr_extras: bool = Form(False)):
    meta = projects.load(pid)
    if friction_level not in ("mixed", "grippy", "slippery", "custom"):
        raise HTTPException(400, "unknown floor grip option")
    f_lo = round(min(2.5, max(0.05, friction_min)), 2)                 # a custom grip range: sensible, and not a single value
    f_hi = round(min(3.0, max(f_lo + 0.1, friction_max)), 2)
    meta["train_config"] = {
        "max_iterations": max_iterations,
        "friction_level": friction_level,
        "friction_min": f_lo, "friction_max": f_hi,
        "terrain_keys": terrain_keys,
        "dr": {"sensor_noise": dr_sensor_noise, "gains": dr_gains, "mass": dr_mass,
               "friction": dr_friction, "latency": dr_latency, "extras": dr_extras},
    }
    if meta.get("smoke_ok") and meta.get("smoke_sig") and pipeline.smoke_signature(meta) == meta["smoke_sig"]:
        # the quick check already passed with exactly these settings (only the number of steps may differ): no need to run it again
        meta["status"] = "smoke_passed"
        projects.save(meta)
        return RedirectResponse(f"/projects/{pid}/train", status_code=303)
    projects.save(meta)
    jobs.enqueue("smoke", pid)
    return RedirectResponse(f"/projects/{pid}/train", status_code=303)


@app.post("/projects/{pid}/smoke")
def smoke(pid: str):
    jobs.enqueue("smoke", pid)
    return RedirectResponse(f"/projects/{pid}/train", status_code=303)


@app.post("/projects/{pid}/train/stop")
def train_stop(pid: str):
    """Stop the running training. Only while it is training; what the run saved so far is kept."""
    meta = projects.load(pid)
    if meta.get("status") != "training" or not meta.get("training"):
        raise HTTPException(409, "Nothing is training right now.")
    return JSONResponse(pipeline.stop_training(meta))


@app.post("/projects/{pid}/train/reset")
def train_reset(pid: str):
    """Back to the set-up step with the same reference: after a run that ended early, or to change the settings after the quick check."""
    meta = projects.load(pid)
    if meta.get("status") in ("trained", "smoke_passed", "smoke_failed") and meta.get("reference"):
        meta["status"] = "reference_ready"
        projects.save(meta)
    return RedirectResponse(f"/projects/{pid}/train", status_code=303)


@app.post("/projects/{pid}/train/start")
def train_start(pid: str):
    meta = projects.load(pid)
    max_iterations = (meta.get("train_config") or {}).get("max_iterations", 2000)
    jobs.enqueue("train", pid, max_iterations=max_iterations)
    return RedirectResponse(f"/projects/{pid}/train", status_code=303)


@app.post("/projects/{pid}/preview")
def preview_start(pid: str):
    jobs.enqueue("preview", pid)
    return RedirectResponse(f"/projects/{pid}/deploy", status_code=303)


@app.get("/projects/{pid}/preview.mp4")
def preview_video(pid: str):
    meta = projects.load(pid)
    video = (meta.get("preview") or {}).get("video")
    if not video or not Path(video).exists():
        raise HTTPException(404, "no preview video yet")
    return FileResponse(video, media_type="video/mp4")


@app.post("/projects/{pid}/mujoco_preview")
def mujoco_preview_start(pid: str, azimuth: float = Form(45.0), elevation: float = Form(-15.0),
                          distance: float = Form(3.0), quality: str = Form("full")):
    jobs.enqueue("mujoco_preview", pid, azimuth=azimuth, elevation=elevation, distance=distance, quality=quality)
    return RedirectResponse(f"/projects/{pid}/deploy", status_code=303)


@app.get("/projects/{pid}/mujoco_preview/skeleton")
def mujoco_preview_skeleton(pid: str):
    """The MuJoCo check's recorded run, reshaped for an interactive 3D view in the browser (not a video)."""
    meta = projects.load(pid)
    try:
        return JSONResponse(pipeline.mujoco_skeleton_data(meta))
    except Exception as e:  # noqa: BLE001 -- surface the real reason to the viewer
        raise HTTPException(404, str(e))


@app.get("/projects/{pid}/mujoco_preview.mp4")
def mujoco_preview_video(pid: str):
    meta = projects.load(pid)
    video = (meta.get("mujoco_preview") or {}).get("video")
    if not video or not Path(video).exists():
        raise HTTPException(404, "no preview video yet")
    return FileResponse(video, media_type="video/mp4")


@app.post("/projects/{pid}/music")
async def upload_music(pid: str, file: UploadFile = File(...), offset_s: float = Form(0.0)):
    meta = projects.load(pid)
    safe_name = Path(file.filename).name  # strip any directory components -- an uploaded filename is
                                           # attacker-controlled, and this path is used as-is below
    dest = projects.root(pid) / "music" / safe_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    meta["music"] = {"path": str(dest), "filename": safe_name, "offset_s": offset_s}
    projects.save(meta)
    return RedirectResponse(f"/projects/{pid}/deploy", status_code=303)


@app.post("/projects/{pid}/deploy_package")
def deploy_package_start(pid: str, direction: str = Form("")):
    if direction and direction not in ("up", "down", "left", "right", "a", "b", "x", "y"):
        raise HTTPException(400, "unknown direction")
    jobs.enqueue("deploy_package", pid, direction=direction or None)
    return RedirectResponse(f"/projects/{pid}/deploy", status_code=303)


@app.get("/projects/{pid}/deploy_package.zip")
def deploy_package_download(pid: str):
    meta = projects.load(pid)
    zp = (meta.get("deploy_package") or {}).get("zip")
    if not zp or not Path(zp).exists():
        raise HTTPException(404, "no deploy package yet")
    return FileResponse(zp, media_type="application/zip", filename=f"{pid}_deploy.zip")


# ---------------------------------------------------------------------------
@app.get("/edit")
def edit_page():
    """No project in the URL -- the pose editor needs one (it edits that project's own reference),
    so send the user to pick one instead of showing a dead page."""
    return RedirectResponse("/projects", status_code=303)
