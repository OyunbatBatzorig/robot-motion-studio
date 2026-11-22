"""Find the short stretches of a retargeted robot motion that are likely to go wrong, with their times.

  python moments.py --robot unitree_g1 --pkl motion.pkl --out moments.json     (run in the `gmr` conda env)

Three kinds, all measured on the robot's own joint angles:
  jump   a joint moves a lot in a single frame (the solver flipped to another solution, or tracking glitched)
  fast   a joint stays faster than a robot can follow for a few frames in a row
  limit  a joint sits against the end of its range for a while (the pose is out of the robot's reach, so it looks cramped)
  twist  the robot's chest is turned away from where the dancer's chest is (needs --gvhmr)
A whole-take score hides these, because they cover only a handful of frames.
"""
import argparse, json, pickle
import numpy as np
import mujoco
from general_motion_retargeting import params

ap = argparse.ArgumentParser()
ap.add_argument("--robot", required=True)
ap.add_argument("--pkl", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--gvhmr", default="", help="GVHMR results (.pt) of the same take: lets us compare the robot's chest with the dancer's")
ap.add_argument("--limits", default="", help="JSON with the user's thresholds (see DEFAULT_LIMITS); empty = recommended values")
a = ap.parse_args()

mo = pickle.load(open(a.pkl, "rb"))
dof, fps = np.asarray(mo["dof_pos"]), float(mo["fps"])
m = mujoco.MjModel.from_xml_path(str(params.ROBOT_XML_DICT[a.robot]))
J = [j for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in J]
lo = np.array([m.jnt_range[j][0] for j in J]); hi = np.array([m.jnt_range[j][1] for j in J])
T = len(dof)

DEFAULT_LIMITS = {"jump": {"watch": 11.0, "serious": 12.6},      # degrees a joint moves in ONE frame
                  "fast": {"watch": 9.0, "serious": 20.0},       # rad/s
                  "twist": {"watch": 20.0, "serious": 40.0},     # degrees the chest is turned away from the dancer
                  "limit": {"watch": 0.5, "serious": 1.0},       # seconds pressed against a joint limit
                  "chest": {"watch": 15.0, "serious": 30.0},     # degrees the chest points differently from the dancer's
                  "arms": {"watch": 30.0, "serious": 60.0}}      # degrees an arm bone points differently (forearm: +5)
LIM = {k: dict(v) for k, v in DEFAULT_LIMITS.items()}
if a.limits:
    try:
        for k, v in json.loads(a.limits).items():
            if k in LIM and isinstance(v, dict):
                for kk in ("watch", "serious"):
                    if isinstance(v.get(kk), (int, float)): LIM[k][kk] = float(v[kk])
    except Exception:  # noqa: BLE001
        pass
for v in LIM.values(): v["serious"] = max(v["serious"], v["watch"])       # serious can never be milder than worth-a-look
JUMP_RAD = float(np.radians(LIM["jump"]["watch"]))          # rad in one frame (about 6.6 rad/s): a joint covering this in a single frame reads as a snap
SNAP_ACC = 0.15 * JUMP_RAD / 0.22          # rad/frame^2: the joint's speed changes this much between two frames (starts or reverses abruptly)
FAST_RAD_S, FAST_FRAMES = LIM["fast"]["watch"], 6
LIMIT_FRAC, LIMIT_SECONDS = 0.03, LIM["limit"]["watch"]

# Joints near the middle of the body swing the whole upper body (head, both arms) with them, so a small angle already looks
# like a lurch. They get tighter limits than an elbow or wrist.
LEVER = {"waist": 0.4, "hip": 0.7}

PARTS = [("shoulder", "shoulder"), ("elbow", "elbow"), ("wrist", "wrist"), ("hip", "hip"), ("knee", "knee"),
         ("ankle", "ankle"), ("waist", "waist"), ("neck", "neck"), ("head", "neck")]
def part_of(n):
    n = n.lower()
    side = "left" if n.startswith("left") else "right" if n.startswith("right") else ""
    for k, p in PARTS:
        if k in n: return side, p
    return side, "body"

def runs(mask):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None: s = i
        if not v and s is not None: out.append((s, i - 1)); s = None
    if s is not None: out.append((s, len(mask) - 1))
    return out

d = np.abs(np.diff(dof, axis=0))            # (T-1, N): change from frame i to i+1
acc = np.abs(np.diff(dof, n=2, axis=0))      # (T-2, N): how much the step itself changes from one frame to the next
raw = []                                    # (kind, t0, t1, joint index, peak)
for j in range(len(names)):
    lev = LEVER.get(part_of(names[j])[1], 1.0)
    for s, e in runs(d[:, j] > JUMP_RAD * lev):
        raw.append(("jump", s / fps, (e + 1) / fps, j, float(d[s:e + 1, j].max()), "step"))
    for s, e in runs(acc[:, j] > SNAP_ACC * lev):
        raw.append(("jump", s / fps, (e + 2) / fps, j, float(acc[s:e + 1, j].max()), "snap"))
    fast = (d[:, j] * fps > FAST_RAD_S) & (d[:, j] <= JUMP_RAD)
    for s, e in runs(fast):
        if e - s + 1 >= FAST_FRAMES:
            raw.append(("fast", s / fps, (e + 1) / fps, j, float(d[s:e + 1, j].max() * fps), ""))
    span = hi[j] - lo[j]
    if span > 0.5:
        near_hi = dof[:, j] > hi[j] - LIMIT_FRAC * span
        near_lo = dof[:, j] < lo[j] + LIMIT_FRAC * span
        # a straight knee sits on its lower limit all the time while standing; that is normal, not a problem
        if part_of(names[j])[1] == "knee": near_lo = np.zeros_like(near_lo)
        near = near_hi | near_lo
        for s, e in runs(near):
            if (e - s + 1) / fps >= LIMIT_SECONDS:
                raw.append(("limit", s / fps, (e + 1) / fps, j, (e - s + 1) / fps, ""))

# ---- hands, head and feet: a link that suddenly lunges several times faster than it was moving a frame earlier ----
try:
    side_of_body = lambda n: "left" if n.lower().startswith("left") else "right" if n.lower().startswith("right") else ""
    links = []
    for b in range(m.nbody):
        bn = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
        if any(k in bn for k in ("wrist", "hand", "palm")) and "wrist" in bn.split("_")[1:3] + [bn][:0] or bn.endswith("wrist_yaw_link") or bn.endswith("hand_link"):
            links.append((b, bn))
    seen = set(); uniq = []
    for b, bn in links:
        key = (side_of_body(bn), "hand")
        if key not in seen: seen.add(key); uniq.append((b, bn, key[0]))
    dd = mujoco.MjData(m); pos = {b: np.zeros((T, 3)) for b, _, _ in uniq}
    for i in range(T):
        rr = mo["root_rot"][i]
        dd.qpos[:3] = mo["root_pos"][i]; dd.qpos[3:7] = [rr[3], rr[0], rr[1], rr[2]]; dd.qpos[7:7 + len(J)] = dof[i]
        mujoco.mj_kinematics(m, dd)
        for b, _, _ in uniq: pos[b][i] = dd.xpos[b]
    for b, bn, side in uniq:
        st = np.linalg.norm(np.diff(pos[b], axis=0), axis=1)            # metres per frame
        arm = [n for n in names if side and n.lower().startswith(side) and any(k in n.lower() for k in ("shoulder", "elbow", "wrist"))]
        for i in range(len(st)):
            lo_i, hi_i = max(0, i - 5), min(len(st), i + 6)
            nb = np.r_[st[lo_i:i], st[i + 1:hi_i]]
            base = float(np.median(nb)) if len(nb) else 0.0
            if st[i] > 0.05 and st[i] > 2.5 * max(base, 0.01) and arm:
                raw.append(("jump", i / fps, (i + 1) / fps, names.index(arm[0]), float(st[i]), "hand"))
                for a_ in arm[1:]: raw.append(("jump", i / fps, (i + 1) / fps, names.index(a_), float(st[i]), "hand"))
except Exception:   # noqa: BLE001 -- the hand check is an extra; the joint checks still run
    pass

# ---- twist: robot chest vs dancer chest, both measured relative to the pelvis ----
twist_info = None
if a.gvhmr:
    try:
        import torch
        from scipy.spatial.transform import Rotation as Rot
        torso_b = next((b for b in range(m.nbody) if any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower() for k in ("torso", "chest"))), None)
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        pel_b = int(m.jnt_bodyid[free[0]]) if free else 1
        if torso_b is not None:
            d_ = mujoco.MjData(m); rel_r = []
            for i in range(T):
                rr = mo["root_rot"][i]
                d_.qpos[:3] = mo["root_pos"][i]; d_.qpos[3:7] = [rr[3], rr[0], rr[1], rr[2]]; d_.qpos[7:7 + len(J)] = dof[i]
                mujoco.mj_kinematics(m, d_)
                Rp, Rt = d_.xmat[pel_b].reshape(3, 3), d_.xmat[torso_b].reshape(3, 3)
                rel_r.append(Rot.from_matrix(Rp.T @ Rt).as_euler("ZYX")[0])
            bp = torch.load(a.gvhmr)["smpl_params_global"]["body_pose"].numpy().reshape(-1, 21, 3)[1:1 + T]
            Rs = Rot.from_rotvec(bp[:, 2]) * Rot.from_rotvec(bp[:, 5]) * Rot.from_rotvec(bp[:, 8])
            human = np.unwrap(Rs.as_euler("YXZ")[:, 0]); robot = np.unwrap(np.array(rel_r))
            n_ = min(len(human), len(robot)); human, robot = human[:n_], robot[:n_]
            human -= np.median(human[:10]); robot -= np.median(robot[:10])
            diffs = [np.degrees(robot - sg * human) for sg in (1, -1)]
            diff = diffs[int(np.median(np.abs(diffs[1])) < np.median(np.abs(diffs[0])))]
            twist_joints = [n for n in names if "torso" in n.lower() or "waist_yaw" in n.lower()]
            for s_, e_ in runs(np.abs(diff) > LIM["twist"]["watch"]):
                if (e_ - s_ + 1) / fps >= 0.3 and twist_joints:
                    raw.append(("twist", s_ / fps, (e_ + 1) / fps, names.index(twist_joints[0]), float(np.abs(diff[s_:e_ + 1]).max()), ""))
            twist_info = {"max_deg": float(np.abs(diff).max())}
    except Exception as ex:  # noqa: BLE001 -- the chest check is optional; the other checks still run
        twist_info = {"error": str(ex)[:120]}

# ---- mismatch: a robot limb or the chest pointing somewhere else than the same part of the dancer ----
# Compares the DIRECTION of each bone (shoulder to elbow, elbow to wrist, pelvis to neck), so twisting an arm about its own
# axis does not count. Each part has its own tolerance: a wrist can be off a lot without anyone noticing, a chest cannot.
mismatch = []
if a.gvhmr:
    try:
        import os as _os, torch as _t, smplx as _smplx
        import general_motion_retargeting as _g
        from scipy.spatial.transform import Rotation as Rot2
        body = _smplx.create(_os.path.join(_os.path.dirname(_os.path.dirname(_g.__file__)), "assets", "body_models"), "smplx", gender="neutral", use_pca=False)
        pred = _t.load(a.gvhmr)["smpl_params_global"]
        nf = pred["body_pose"].shape[0]
        with _t.no_grad():
            out_ = body(betas=_t.tensor(np.pad(pred["betas"][0].numpy(), (0, 6))).float().view(1, -1), global_orient=pred["global_orient"].float(),
                        body_pose=pred["body_pose"].float(), transl=pred["transl"].float(), left_hand_pose=_t.zeros(nf, 45), right_hand_pose=_t.zeros(nf, 45),
                        jaw_pose=_t.zeros(nf, 3), leye_pose=_t.zeros(nf, 3), reye_pose=_t.zeros(nf, 3))
        HJ = out_.joints.numpy()[1:1 + T]
        n2 = min(T, len(HJ))
        gor = Rot2.from_rotvec(pred["global_orient"].numpy()[1:1 + n2])
        def hdir(a_, b_):      # direction in the pelvis frame, axes mapped to the robot's (x forward, y left, z up)
            v = gor.inv().apply(HJ[:n2, b_] - HJ[:n2, a_]); v = np.stack([v[:, 2], v[:, 0], v[:, 1]], 1)
            return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        free2 = [jj for jj in range(m.njnt) if m.jnt_type[jj] == mujoco.mjtJoint.mjJNT_FREE]
        pel2 = int(m.jnt_bodyid[free2[0]]) if free2 else 1
        def find(pats, side=""):
            for pat in pats:
                for b_ in range(m.nbody):
                    bn_ = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b_) or "").lower()
                    if pat in bn_ and (not side or bn_.startswith(side)): return b_
            return None
        SEG = []   # label, side, start body, end body, human a, human b, tolerance deg, joint key
        for side, sj in (("left", 16), ("right", 17)):
            sh = find(["shoulder_pitch", "shoulder_roll", "shoulder"], side); el = find(["elbow"], side); wr = find(["wrist_roll", "wrist_yaw", "wrist", "hand"], side)
            if sh is not None and el is not None: SEG.append(("upper arm", side, sh, el, sj, sj + 2, LIM["arms"]["watch"], "shoulder"))
            if el is not None and wr is not None and wr != el: SEG.append(("forearm", side, el, wr, sj + 2, sj + 4, LIM["arms"]["watch"] + 5.0, "elbow"))
        hd = find(["head", "neck"]); 
        if hd is not None: SEG.append(("chest", "", pel2, hd, 0, 12, LIM["chest"]["watch"], "waist"))
        d3 = mujoco.MjData(m)
        dirs = {i: [] for i in range(len(SEG))}
        for i in range(n2):
            rr = mo["root_rot"][i]
            d3.qpos[:3] = mo["root_pos"][i]; d3.qpos[3:7] = [rr[3], rr[0], rr[1], rr[2]]; d3.qpos[7:7 + len(J)] = dof[i]
            mujoco.mj_kinematics(m, d3)
            Rp = d3.xmat[pel2].reshape(3, 3)
            for k, (lab, side, b0, b1, *_r) in enumerate(SEG):
                v = Rp.T @ (d3.xpos[b1] - d3.xpos[b0]); dirs[k].append(v / (np.linalg.norm(v) + 1e-9))
        for k, (lab, side, b0, b1, ha, hb, thr, jkey) in enumerate(SEG):
            r_ = np.array(dirs[k]); h_ = hdir(ha, hb)[:len(r_)]
            ang = np.degrees(np.arccos(np.clip((r_ * h_).sum(1), -1, 1)))
            ang -= np.median(ang[:10])                      # forget a small constant difference in how the two bodies stand at rest
            ang = np.abs(ang)
            jts = [n for n in names if jkey in n.lower() and (not side or n.lower().startswith(side))]
            if lab == "chest": jts += [n for n in names if "torso" in n.lower() and n not in jts]
            for s_, e_ in runs(ang > thr):
                if (e_ - s_ + 1) / fps >= 0.25:
                    mismatch.append({"label": lab, "side": side, "t0": s_ / fps, "t1": (e_ + 1) / fps, "peak": float(ang[s_:e_ + 1].max()), "joints": jts})
    except Exception as ex:  # noqa: BLE001 -- optional check
        mismatch = []

# merge events of the same kind and body part that touch or overlap into one moment
raw.sort(key=lambda r: (r[0], part_of(names[r[3]])[1], r[1]))
moments = []
for kind, t0, t1, j, peak, sub in raw:
    side, part = part_of(names[j])
    if sub == "hand": part = "arm"      # the arm's joints together make the hand lunge
    for mo_ in moments:
        if mo_["kind"] == kind and mo_["part"] == part and t0 <= mo_["t1"] + 0.25 and t1 >= mo_["t0"] - 0.25:
            mo_["t0"] = min(mo_["t0"], t0); mo_["t1"] = max(mo_["t1"], t1)
            mo_["sides"].add(side); mo_["joints"].add(names[j])
            if sub == "snap": mo_["snap"] = max(mo_["snap"], peak)
            elif sub == "hand": mo_["hand"] = max(mo_["hand"], peak)
            else: mo_["peak"] = max(mo_["peak"], peak)
            break
    else:
        moments.append({"kind": kind, "part": part, "t0": t0, "t1": t1, "sides": {side}, "joints": {names[j]},
                        "peak": peak if sub == "step" else 0.0, "snap": peak if sub == "snap" else 0.0,
                        "hand": peak if sub == "hand" else 0.0})

def who(sides, part):
    s = sorted(x for x in sides if x)
    if len(s) == 2: return f"Both {part}s"
    return f"{s[0].capitalize()} {part}" if s else part.capitalize()

out = []
for mo_ in sorted(moments, key=lambda x: x["t0"]):
    w = who(mo_["sides"], mo_["part"])
    dur = mo_["t1"] - mo_["t0"]
    if mo_["kind"] == "jump":
        big = max(np.degrees(mo_["peak"]), np.degrees(mo_["snap"]) * (0.22 / 0.15) if mo_["snap"] else 0.0)
        sev = "high" if (mo_["hand"] or big >= LIM["jump"]["serious"]) else "medium"   # a hand lunge always counts as serious
        title, hint = f"{w}: sudden jump", "The joint snaps or changes direction abruptly within a frame or two. A snap like this is a risk for the robot: the motors cannot follow it. Smoothing this moment fixes it."
        parts_ = []
        if mo_["peak"]: parts_.append(f"moves {mo_['peak']:.2f} rad in one frame")
        if mo_["snap"]: parts_.append("starts or reverses abruptly")
        if mo_["hand"]: parts_.append(f"the hand lunges {mo_['hand'] * 100:.0f} cm in one frame")
        detail = " and ".join(parts_)
    elif mo_["kind"] == "twist":
        sev = "high" if mo_["peak"] >= LIM["twist"]["serious"] else "medium"
        title, hint = "Chest turned away from the dancer", "The robot's chest twists while the dancer's chest does not. Usually the solver turned the body to reach the hands. Straightening it fixes the posture, but the hands may reach a little less."
        detail = f"up to {mo_['peak']:.0f}° off for {dur:.1f} s"
    elif mo_["kind"] == "fast":
        sev = "high" if mo_["peak"] >= LIM["fast"]["serious"] else "medium"
        title, hint = f"{w}: too fast", "Faster than the robot's motors can follow, so training will lag behind here. Slow this moment down or smooth it."
        detail = f"up to {mo_['peak']:.0f} rad/s"
    else:
        sev = "high" if dur >= LIM["limit"]["serious"] else "medium"
        title, hint = f"{w}: stuck at the joint limit", "The pose is beyond what the robot can reach, so the joint is pressed against its end stop and the pose looks cramped. Re-pose this part."
        detail = f"held for {dur:.1f} s"
    out.append({"kind": mo_["kind"], "severity": sev, "title": title, "hint": hint, "detail": detail,
                "t0": round(mo_["t0"], 2), "t1": round(mo_["t1"], 2), "joints": sorted(mo_["joints"]), "part": mo_["part"]})
# merge left/right mismatches of the same kind of part that overlap in time
mm_out = []
for mm in sorted(mismatch, key=lambda x: (x["label"], x["t0"])):
    for o in mm_out:
        if o["label"] == mm["label"] and mm["t0"] <= o["t1"] + 0.25 and mm["t1"] >= o["t0"] - 0.25:
            o["t0"] = min(o["t0"], mm["t0"]); o["t1"] = max(o["t1"], mm["t1"]); o["peak"] = max(o["peak"], mm["peak"])
            o["sides"].add(mm["side"]); o["joints"] = sorted(set(o["joints"]) | set(mm["joints"]))
            break
    else:
        mm_out.append({**mm, "sides": {mm["side"]}})
for o in mm_out:
    sd = sorted(x for x in o["sides"] if x)
    who_ = (f"Both {o['label']}s" if len(sd) == 2 else f"{sd[0].capitalize()} {o['label']}") if sd else o["label"].capitalize()
    dur_ = o["t1"] - o["t0"]
    out.append({"kind": "mismatch", "severity": "high" if o["peak"] >= LIM["chest" if o["label"] == "chest" else "arms"]["serious"] else "medium",
                "title": f"{who_}: pose differs from the dancer",
                "hint": "The robot's {} points a different way than the dancer's does here. Either the pose is out of the robot's reach, or a fix (which slows a fast move down) made it lag behind the dancer. Check the history below, or re-pose it in Edit.".format(o["label"]),
                "detail": f"up to {o['peak']:.0f}\u00b0 off for {dur_:.1f} s", "t0": round(o["t0"], 2), "t1": round(o["t1"], 2),
                "joints": o["joints"], "part": o["label"], "label": o["label"], "sides": sorted(x for x in o["sides"] if x)})
out.sort(key=lambda x: x["t0"])
json.dump({"robot": a.robot, "duration": round(T / fps, 2), "fps": fps, "frames": T, "moments": out,
           "twist": twist_info, "limits": LIM, "defaults": DEFAULT_LIMITS, "source": a.pkl, "generated": __import__("time").time()}, open(a.out, "w"), indent=1)
print(len(out), "moments")
