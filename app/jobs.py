"""A single background worker that runs jobs one at a time, because only one GPU job can run at once
(rating, building a reference, and training all touch the GPU). Projects just enqueue work and poll
their own status -- nothing here blocks a web request."""
import queue
import threading
import time
import traceback
from pathlib import Path

from . import pipeline, projects
from .config import DATA

_Q: "queue.Queue[dict]" = queue.Queue()
_worker_started = False
# Project ids this process's worker thread is actively stepping through right now -- e.g. the
# robustness test's between-floors gap (previous subprocess dead, next one not started yet) looks
# identical on disk to a job a server restart abandoned. reconcile_robustness() checks this set first
# so it only ever tries to "settle" a job once the worker has genuinely stopped touching it (finished,
# or this process restarted and the set came back empty).
_IN_FLIGHT: set = set()


def is_in_flight(project_id: str) -> bool:
    return project_id in _IN_FLIGHT


def _wait_pid(pid: int, poll: float = 2.0):
    while pipeline.pid_alive(pid):
        time.sleep(poll)


def _process(item: dict):
    kind, pid_proj = item["kind"], item["project_id"]
    _IN_FLIGHT.add(pid_proj)
    meta = projects.load(pid_proj)
    try:
        if kind == "rate":
            meta["status"] = "rating"
            projects.save(meta)
            job = pipeline.start_rating(meta)
            meta["job"] = job
            projects.save(meta)
            _wait_pid(job["pid"])
            results_path = DATA / pid_proj / "rate_out" / "results.json"
            if not results_path.exists():
                raise RuntimeError("rate_takes.py did not produce results.json -- check rate.log")
            meta = projects.load(pid_proj)
            meta["status"] = "rated"
            projects.save(meta)

        elif kind == "merge":
            meta["status"] = "merging"
            projects.save(meta)
            log_path = DATA / pid_proj / "merge.log"
            log_path.write_text("")
            rec = pipeline.merge_recordings(meta, item["recording_ids"], log_path)
            meta = projects.load(pid_proj)
            meta["recordings"].append(rec)
            meta["status"] = "rated"
            projects.save(meta)

        elif kind == "reference":
            rec_id = item["recording_id"]
            meta["status"] = "building_reference"
            projects.save(meta)
            log_path = DATA / pid_proj / "reference.log"
            log_path.write_text("")
            result = pipeline.build_reference(meta, rec_id, log_path)
            meta = projects.load(pid_proj)
            if meta.get("reference"):  # don't silently drop a prior build (e.g. edits made since) --
                meta.setdefault("reference_history", []).append(meta["reference"])  # same as safety/pose_edit
            rec_ = next((r for r in meta["recordings"] if r["id"] == rec_id), None)
            if rec_:      # remember what it was built from, so building the same thing again can be skipped
                result["recording_id"] = rec_id
                result["fingerprint"] = pipeline.reference_fingerprint(meta, rec_)
            meta["reference"] = result
            meta["best_recording"] = rec_id
            meta["status"] = "reference_ready"
            projects.save(meta)

        elif kind == "safety":
            meta["status"] = "smoothing"
            projects.save(meta)
            log_path = DATA / pid_proj / "safety.log"
            log_path.write_text("")
            result = pipeline.smooth_reference(meta, log_path, mode=item.get("mode", "auto"))
            meta = projects.load(pid_proj)
            if result.get("changed"):
                meta.setdefault("reference_history", []).append(meta["reference"])
                meta["reference"] = {
                    "npz": result["npz"], "csv": result["csv"],
                    "t_cut": meta["reference"].get("t_cut"),
                    "recording_id": meta["reference"].get("recording_id"), "fingerprint": meta["reference"].get("fingerprint"),
                }
            meta["safety_info"] = result
            meta["status"] = "reference_ready"
            projects.save(meta)

        elif kind == "pose_edit":
            meta["status"] = "editing"
            projects.save(meta)
            log_path = DATA / pid_proj / "editor.log"
            log_path.write_text("")
            result = pipeline.editor_save(meta, item["ops"], log_path)
            meta = projects.load(pid_proj)
            meta.setdefault("reference_history", []).append(meta["reference"])
            meta["reference"] = {
                "npz": result["npz"], "csv": result["csv"],
                "t_cut": meta["reference"].get("t_cut"),
                "recording_id": meta["reference"].get("recording_id"), "fingerprint": meta["reference"].get("fingerprint"),
            }
            meta["status"] = "reference_ready"
            projects.save(meta)

        elif kind == "smoke":
            # the previous quick check's process info must not be there while this one starts: a page refresh in these first
            # moments would see "a finished process, an empty log" and report a failure that never happened
            meta["smoke_job"] = None
            meta["status"] = "smoke_testing"
            projects.save(meta)
            log_path = DATA / pid_proj / "smoke.log"
            log_path.write_text("")
            proc = pipeline.run_smoke(meta, meta["reference"]["npz"], log_path, run_name=f"smoke_{pid_proj}")
            meta["smoke_job"] = {"pid": proc.pid, "log": str(log_path)}
            projects.save(meta)
            _wait_pid(proc.pid)
            ok = pipeline.smoke_ok(log_path)
            meta = projects.load(pid_proj)
            meta["smoke_ok"] = ok
            meta["smoke_sig"] = pipeline.smoke_signature(meta) if ok else None      # so the same check is not run twice
            meta["smoke_log"] = str(log_path)
            meta["status"] = "smoke_passed" if ok else "smoke_failed"
            projects.save(meta)

        elif kind == "preview":
            if meta.get("preview"):
                meta["preview_prev"], meta["preview"] = meta["preview"], None     # same reason as the quick check above
            meta["status"] = "previewing"
            projects.save(meta)
            log_path = DATA / pid_proj / "preview.log"
            log_path.write_text("")
            info = pipeline.start_preview(meta, log_path)
            meta["preview"] = info
            projects.save(meta)
            _wait_pid(info["pid"])
            video = pipeline.find_preview_video(info)
            meta = projects.load(pid_proj)
            if not video:
                raise RuntimeError("play.py finished but produced no video -- see preview.log")
            meta["preview"]["video"] = video
            meta["status"] = "trained"
            projects.save(meta)

        elif kind == "mujoco_preview":
            if meta.get("mujoco_preview"):
                meta["mujoco_preview_prev"], meta["mujoco_preview"] = meta["mujoco_preview"], None
            meta["status"] = "mujoco_previewing"
            projects.save(meta)
            log_path = DATA / pid_proj / "mujoco_preview.log"
            log_path.write_text("")
            info = pipeline.start_mujoco_preview(
                meta, log_path, azimuth=item.get("azimuth", 45.0),
                elevation=item.get("elevation", -15.0), distance=item.get("distance", 3.0),
                quality=item.get("quality", "full"),
            )
            meta["mujoco_preview"] = info
            projects.save(meta)
            _wait_pid(info["pid"])
            result = pipeline.mujoco_preview_result(info)
            meta = projects.load(pid_proj)
            if not result.get("video_ok"):
                raise RuntimeError("sim2sim_dance.py finished but produced no video -- see mujoco_preview.log")
            music = meta.get("music")
            if music and music.get("path"):
                muxed = DATA / pid_proj / "mujoco_preview_music.mp4"
                if pipeline.mux_music(Path(info["video"]), Path(music["path"]), music.get("offset_s", 0.0), muxed):
                    info["video"] = str(muxed)
            meta["mujoco_preview"] = {**info, **result}
            meta["status"] = "trained"
            projects.save(meta)

        elif kind == "deploy_package":
            meta["status"] = "packaging"
            projects.save(meta)
            log_path = DATA / pid_proj / "deploy_package.log"
            log_path.write_text("")
            result = pipeline.build_deploy_package(meta, log_path, preferred_dir=item.get("direction"))
            meta = projects.load(pid_proj)
            meta["deploy_package"] = result
            meta["status"] = "trained"
            projects.save(meta)

        elif kind == "train":
            meta["status"] = "training"
            if meta.get("training"):      # the previous run must not look like this one (its numbers, its process) while this one starts
                meta["training_prev"] = meta["training"]
                meta["training"] = None
            projects.save(meta)
            info = pipeline.start_training(
                meta, meta["reference"]["npz"], item["max_iterations"],
                run_name=f"train_{pid_proj}_{int(time.time())}"
            )
            meta["training"] = info
            projects.save(meta)
            _wait_pid(info["pid"])
            meta = projects.load(pid_proj)
            if not (meta.get("training") or {}).get("end"):      # a stop by the person already wrote its own
                meta["training"]["end"] = pipeline.training_outcome(meta["training"])
            meta["status"] = "trained"
            projects.save(meta)

        elif kind == "robustness":
            runs, widen, terrains = item["runs"], item["widen"], item["terrains"]
            meta["robustness"] = {"runs": runs, "widen": widen, "terrains": terrains, "current_index": 0,
                                   "results": {}, "started": time.time(), "done": False}
            projects.save(meta)
            for idx, terrain in enumerate(terrains):
                log_path = DATA / pid_proj / f"robustness_{terrain}.log"
                log_path.write_text("")
                info = pipeline.start_robustness_test(meta, log_path, runs=runs, widen=widen, terrain=terrain)
                meta = projects.load(pid_proj)
                meta["robustness"].update(current_index=idx, pid=info["pid"], log=info["log"],
                                           json=info["json"], checkpoint=info["checkpoint"])
                projects.save(meta)
                _wait_pid(info["pid"])
                meta = projects.load(pid_proj)
                meta["robustness"]["results"][terrain] = pipeline.robustness_result(meta["robustness"])
                projects.save(meta)
            meta = projects.load(pid_proj)
            meta["robustness"]["done"] = True
            projects.save(meta)

    except Exception as e:  # noqa: BLE001 -- surface any pipeline failure
        traceback.print_exc()
        meta = projects.load(pid_proj)
        if kind == "robustness":      # a side job: record its own error, never the project's main status
            meta.setdefault("robustness", {})["error"] = f"{kind}: {e}"
        else:
            meta["status"] = "error"
            meta["error"] = f"{kind}: {e}"
        projects.save(meta)
    finally:
        _IN_FLIGHT.discard(pid_proj)


def _worker_loop():
    while True:
        item = _Q.get()
        _process(item)
        _Q.task_done()


def ensure_worker():
    global _worker_started
    if not _worker_started:
        threading.Thread(target=_worker_loop, daemon=True).start()
        _worker_started = True


def enqueue(kind: str, project_id: str, set_status: bool = True, **kwargs):
    ensure_worker()
    meta = projects.load(project_id)
    if set_status:      # a side job (e.g. the robustness test) must not clobber the project's main status --
        meta["status"] = "queued"    # Train/Deploy keep reading that to show their own, unrelated progress
        projects.save(meta)
    _Q.put({"kind": kind, "project_id": project_id, **kwargs})


def queue_depth() -> int:
    return _Q.qsize()
