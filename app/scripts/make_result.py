"""Make one recording's result for a chosen robot + avatar. Runs in the `gmr` conda env (CPU only, ~20 s).

  video + avatar + robot side by side (mp4), the robot's joint trajectory (csv), a small summary (json).
Progress is written to <out_dir>/status.json so the web page can show it.
"""
import argparse, json, os, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--robot", required=True)
ap.add_argument("--avatar", required=True)
ap.add_argument("--gvhmr_pred_file", required=True)
ap.add_argument("--video", required=True, help="the 30 fps video GVHMR was run on")
ap.add_argument("--name", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--fixes", default="")
ap.add_argument("--continuity", type=float, default=6.0)
ap.add_argument("--level", default="normal")
ap.add_argument("--ground", default="stance", choices=["stance", "rolling", "off"])
ap.add_argument("--plant", default="2,4", help="foot heights in cm: standing below the first, a hop above the second")
ap.add_argument("--overrides", default="")
ap.add_argument("--edit", default="", help="time edit (trim / speed) JSON")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.out_dir, exist_ok=True)
status_path = os.path.join(a.out_dir, "status.json")
env = dict(os.environ, MUJOCO_GL="egl")

def status(state, step="", error=None, pct=0):
    json.dump({"state": state, "step": step, "error": error, "pct": pct, "t": time.time(), "pid": os.getpid()}, open(status_path, "w"))

def run(cmd, step, pct):
    status("running", step, pct=pct)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0 and not os.path.exists(cmd[-1] if cmd[-2] == "--out" else a.out_dir):
        raise RuntimeError(f"{step} failed: " + (r.stderr.strip().splitlines() or ["unknown error"])[-1])
    return r

try:
    py = sys.executable
    status("running", "Reading the human motion and moving it onto the robot", pct=5)
    base_dir = os.path.join(a.out_dir, "_before")
    if a.continuity > 0:
        run([py, os.path.join(here, "retarget_robot.py"), "--robot", a.robot, "--gvhmr_pred_file", a.gvhmr_pred_file,
             "--out_dir", base_dir, "--name", "plain", "--continuity", "0", "--overrides", a.overrides, "--ground", a.ground, "--plant", a.plant], "Moving the motion onto the robot (plain)", 5)
    status("running", "Moving the motion onto the robot" + (", smoothly" if a.continuity > 0 else ""), pct=20)
    run([py, os.path.join(here, "retarget_robot.py"), "--robot", a.robot, "--gvhmr_pred_file", a.gvhmr_pred_file,
         "--out_dir", a.out_dir, "--name", "motion", "--continuity", str(a.continuity), "--overrides", a.overrides, "--ground", a.ground, "--plant", a.plant], "Moving the motion onto the robot", 20)
    pkl = os.path.join(a.out_dir, f"motion_{a.robot}.pkl")
    if not os.path.exists(pkl):
        raise RuntimeError("Retargeting did not produce a motion file.")
    import pickle
    sys.path.insert(0, os.path.dirname(here))
    import timewarp
    src_frames = len(pickle.load(open(pkl, "rb"))["dof_pos"])
    src_seconds = (src_frames - 1) / 30.0
    edit_in = json.load(open(a.edit)) if a.edit and os.path.exists(a.edit) else {}
    edit = timewarp.clean(edit_in, src_seconds)
    segs = timewarp.segments(edit, src_seconds) if edit else None
    has_fixes = bool(a.fixes and os.path.exists(a.fixes))
    if edit or has_fixes:
        status("running", "Applying your edits and fixes", pct=30)
        edit_file = os.path.join(a.out_dir, "_edit.json"); json.dump(edit, open(edit_file, "w"))
        subprocess.run([py, os.path.join(here, "motion_fix.py"), "--robot", a.robot, "--pkl", pkl,
                        "--csv", os.path.join(a.out_dir, f"motion_{a.robot}_joints.csv"), "--csv_header",
                        "--fixes", a.fixes if has_fixes else os.path.join(a.out_dir, "_nofixes.json"), "--edit", edit_file],
                       env=env, capture_output=True, text=True)
    robot_mp4 = os.path.join(a.out_dir, "robot.mp4"); avatar_mp4 = os.path.join(a.out_dir, "avatar.mp4")
    run([py, os.path.join(here, "robot_video.py"), "--robot", a.robot, "--pkl", pkl, "--out", robot_mp4], "Drawing the robot", 40)
    run([py, os.path.join(here, "avatar_video.py"), "--gvhmr_pred_file", a.gvhmr_pred_file, "--gender", a.avatar, "--out", avatar_mp4], "Drawing the avatar", 65)
    status("running", "Putting the videos side by side", pct=85)
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    lab = lambda t: f"drawtext=fontfile={font}:text='{t}':fontcolor=white:fontsize=18:box=1:boxcolor=black@0.55:boxborderw=6:x=10:y=10"
    def chain(idx, pre, label):
        """Filter chain for one input: optional first filters, then the time edit (trim / speed) the same way the robot motion got it."""
        if not segs:
            return f"[{idx}:v]{pre or 'null'}[{label}];"
        n = len(segs)
        outs = "".join(f"[{label}_i{k}]" for k in range(n))
        s = f"[{idx}:v]{pre}{',' if pre else ''}split={n}{outs};"
        for k, (x, y, f) in enumerate(segs):
            s += f"[{label}_i{k}]trim=start={x:.4f}:end={y:.4f},setpts=PTS-STARTPTS,setpts=PTS/{f:.4f},fps=30[{label}_s{k}];"
        s += "".join(f"[{label}_s{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=0[{label}];"
        return s
    fc = (chain(0, "trim=start_frame=1,setpts=PTS-STARTPTS,fps=30", "o") + "[o]scale=-2:480,setsar=1," + lab("Video") + "[a];"
          + chain(1, "", "v") + "[v]setsar=1," + lab("Avatar: " + a.avatar.capitalize()) + "[b];"
          + "[2:v]setsar=1," + lab("Robot: " + a.robot.replace("_", " ")) + "[c];"
          "[a][b][c]hstack=inputs=3:shortest=1[vv]")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", a.video, "-i", avatar_mp4, "-i", robot_mp4, "-filter_complex", fc,
                        "-map", "[vv]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-an", "-movflags", "+faststart",
                        os.path.join(a.out_dir, "side_by_side.mp4")], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("Could not combine the videos: " + (r.stderr.strip().splitlines() or ["?"])[-1])
    if segs:     # the avatar-only video gets the same time edit, so the three views stay in step when played one at a time
        av2 = os.path.join(a.out_dir, "avatar_edited.mp4")
        n = len(segs)
        fcv = f"[0:v]split={n}" + "".join(f"[i{k}]" for k in range(n)) + ";" + "".join(
            f"[i{k}]trim=start={x:.4f}:end={y:.4f},setpts=PTS-STARTPTS,setpts=PTS/{f:.4f},fps=30[s{k}];" for k, (x, y, f) in enumerate(segs)) + \
            "".join(f"[s{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=0[o]"
        rr = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", avatar_mp4, "-filter_complex", fcv, "-map", "[o]", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "24", av2], capture_output=True, text=True)
        if rr.returncode == 0: os.replace(av2, avatar_mp4)
    summ = json.load(open(os.path.join(a.out_dir, f"motion_{a.robot}_summary.json")))
    if edit:        # the numbers describe the motion the person sees, so measure the edited one
        import numpy as np
        dd_ = np.asarray(pickle.load(open(pkl, "rb"))["dof_pos"]); v_ = np.abs(np.diff(dd_, axis=0)) * 30
        summ["frames"] = int(len(dd_)); summ["joint_speed_p99_rad_s"] = round(float(np.percentile(v_, 99)), 2)
        summ["joint_speed_max_rad_s"] = round(float(v_.max()), 2)
    bpath = os.path.join(base_dir, f"plain_{a.robot}_summary.json")
    before = json.load(open(bpath)) if os.path.exists(bpath) else summ
    smoothing = {"level": a.level, "cost": a.continuity, "before": {"max_step_rad": before.get("max_step_rad"), "snap_frames": before.get("snap_frames")},
                 "after": {"max_step_rad": summ.get("max_step_rad"), "snap_frames": summ.get("snap_frames")}}
    import shutil; shutil.rmtree(base_dir, ignore_errors=True)
    ov = json.load(open(a.overrides)) if a.overrides and os.path.exists(a.overrides) else {}
    json.dump({"robot": a.robot, "avatar": a.avatar, "name": a.name, "smoothing": smoothing, "retarget": ov, "ground": a.ground, "ground_plant_cm": [float(x) for x in a.plant.split(",")], "floor_marks": 1, "ground_rule": 2,
               "edit": edit, "source_seconds": round(src_seconds, 3),
               **{k: v for k, v in summ.items() if k != "joint_names"}},
              open(os.path.join(a.out_dir, "result.json"), "w"), indent=2)
    status("done", "Done", pct=100)
except Exception as e:  # noqa: BLE001
    status("failed", "Failed", error=str(e), pct=0)
    sys.exit(1)
