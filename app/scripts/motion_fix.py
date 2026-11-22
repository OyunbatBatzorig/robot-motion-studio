"""Small, local repairs of a retargeted robot motion, on the robot's own joint angles.

A fix is {"t0", "t1", "joints": [names], "action": "smooth" | "ease", "strength": 0.05..0.2}. Only the listed joints change, and only
inside [t0, t1] (plus a short fade in/out, so nothing creates a new jump). Run in the `gmr` conda env:

  python motion_fix.py --robot unitree_g1 --pkl motion.pkl [--csv motion.csv --csv_header] --fixes fixes.json [--keep_orig]

With --keep_orig the first run saves <file>.orig and every later run starts again from that original, so fixes can be undone
by deleting the fixes and re-running (or by restoring the .orig).
"""
import argparse, json, os, pickle, shutil
import numpy as np


def _fade(n, edge):
    w = np.ones(n)
    e = min(edge, n // 2)
    if e > 0:
        r = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, e + 2)[1:-1])
        w[:e] = r; w[n - e:] = r[::-1]
    return w


def hermite_fill(x, a, b):
    """Replace x[a+1:b] with a smooth cubic between frames a and b, keeping the speed going in and out."""
    n = len(x)
    a, b = max(1, a), min(n - 2, b)
    if b - a < 2: return
    T = b - a
    p0, p1 = x[a].copy(), x[b].copy()
    v0, v1 = x[a] - x[a - 1], x[b + 1] - x[b]
    for k in range(1, T):
        s = k / T
        h00, h10, h01, h11 = 2*s**3 - 3*s**2 + 1, s**3 - 2*s**2 + s, -2*s**3 + 3*s**2, s**3 - s**2
        x[a + k] = h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1


def ease_bridge(x, a, b):
    """Replace x[a+1:b] by a cosine ease from x[a] to x[b] (zero speed at both ends, so it cannot overshoot)."""
    n = len(x)
    a, b = max(0, a), min(n - 1, b)
    if b - a < 2: return
    p0, p1 = x[a].copy(), x[b].copy()
    for k in range(1, b - a):
        s = 0.5 - 0.5 * np.cos(np.pi * k / (b - a))
        x[a + k] = p0 + (p1 - p0) * s


def smooth_window(x, a, b, sigma_frames):
    """Gaussian-smooth x[a:b], fading the effect in and out at the ends."""
    n = len(x)
    pad = int(3 * sigma_frames) + 1
    lo, hi = max(0, a - pad), min(n, b + pad)
    seg = x[lo:hi]
    k = np.exp(-0.5 * (np.arange(-pad, pad + 1) / sigma_frames) ** 2); k /= k.sum()
    padded = np.r_[np.repeat(seg[:1], pad, axis=0), seg, np.repeat(seg[-1:], pad, axis=0)]
    sm = np.stack([np.convolve(padded[:, j], k, mode="valid") for j in range(seg.shape[1])], 1)
    w = np.zeros(len(seg)); w[a - lo:b - lo] = _fade(b - a, int(0.15 * 30))
    x[lo:hi] = seg * (1 - w[:, None]) + sm * w[:, None]


def smooth_until(x, a, b, target_step, target_acc):  # targets: scalars or one value per column
    """Make x[a:b] (and a margin around it) free of snaps: no joint moves more than target_step rad in a frame, and its
    speed never changes by more than target_acc between two frames. Smooths harder, then over a wider stretch, until that
    holds; the fast move is spread over more time and starts and stops gradually."""
    n = len(x)
    best = x
    for widen in (0, 8, 15, 24, 36, 54):
        wa, wb = max(0, a - widen), min(n, b + widen)
        lo, hi = max(0, wa - 10), min(n, wb + 10)
        for sig in (1.5, 2.5, 4, 6, 9, 13, 18):
            cand = x.copy()
            smooth_window(cand, wa, wb, sig)
            seg = cand[lo:hi]
            if len(seg) < 4:
                x[:] = cand
                return
            best = cand
            if (np.abs(np.diff(seg, axis=0)) <= target_step).all() and (np.abs(np.diff(seg, n=2, axis=0)) <= target_acc).all():
                x[:] = cand
                return
    x[:] = best


def ease_limit(x, a, b, lo_lim, hi_lim, margin):
    """Pull values that sit against a joint limit a little way inside it, fading in and out."""
    target = np.clip(x[a:b], lo_lim + margin, hi_lim - margin)
    w = _fade(b - a, int(0.2 * 30))
    x[a:b] = x[a:b] + (target - x[a:b]) * w[:, None]


def apply_fixes(dof, fps, names, lo, hi, fixes):
    x = np.array(dof, dtype=float)
    idx = {n: i for i, n in enumerate(names)}
    for f in fixes:
        cols = [idx[j] for j in f["joints"] if j in idx]
        if not cols: continue
        a, b = max(0, int(np.floor(f["t0"] * fps))), min(len(x), int(np.ceil(f["t1"] * fps)) + 1)
        if b - a < 2: continue
        sub = x[:, cols]
        if f["action"] == "ease":
            span = hi[cols] - lo[cols]
            ease_limit(sub, a, b, lo[cols], hi[cols], float(f.get("strength", 0.08)) * span)
        else:
            if f.get("kind") == "twist":
                ease_bridge(sub, a - 12, b + 12)         # ease from the straight chest before to the straight chest after
                smooth_window(sub, max(0, a - 2), min(len(x), b + 2), 2.0)
            else:
                if f.get("kind") == "jump":
                    hermite_fill(sub, a - 2, b + 2)      # replace the glitch frames by a smooth path
                # then spread the fast change over more time until no joint snaps (strength = how gentle the result must be)
                st_ = float(f.get("strength", 0.1))
                lever = np.array([0.4 if 'waist' in names[c].lower() else 0.7 if 'hip' in names[c].lower() else 1.0 for c in cols])
                target = float(np.interp(st_, [0.05, 0.1, 0.2], [0.20, 0.15, 0.10])) * lever   # rad per frame, tighter near the body's middle
                target_acc = float(np.interp(st_, [0.05, 0.1, 0.2], [0.12, 0.08, 0.05])) * lever    # rad per frame^2
                pad = int(0.25 * fps)
                smooth_until(sub, max(0, a - pad), min(len(x), b + pad), target, target_acc)
        x[:, cols] = sub
    return np.clip(x, lo, hi)


def _limits(robot):
    import mujoco
    from general_motion_retargeting import params
    m = mujoco.MjModel.from_xml_path(str(params.ROBOT_XML_DICT[robot]))
    J = [j for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    return ([mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in J],
            np.array([m.jnt_range[j][0] for j in J]), np.array([m.jnt_range[j][1] for j in J]))


def _orig(path, keep):
    if not keep: return path
    o = path + ".orig"
    if not os.path.exists(o): shutil.copy(path, o)
    return o


def _foot_geoms(m):
    import mujoco
    out = []
    for g in range(m.ngeom):
        bname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").lower()
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and any(k in bname for k in ("ankle", "foot", "toe")):
            mid = m.geom_dataid[g]; a0 = m.mesh_vertadr[mid]
            out.append((g, np.array(m.mesh_vert[a0:a0 + m.mesh_vertnum[mid]])))
    return out


def ground_offset(robot, root_pos, root_quat_xyzw, dof, fps, plant_cm=(2.0, 4.0)):
    """Stance-aware floor height per frame: a foot within a few cm of the floor is the standing foot and goes exactly on the floor;
    when both feet are clearly off the floor (a hop of more than about 4 cm) the root keeps its height. Same rule as retarget_robot.py."""
    import mujoco
    from general_motion_retargeting import params
    m = mujoco.MjModel.from_xml_path(str(params.ROBOT_XML_DICT[robot])); d = mujoco.MjData(m); fg = _foot_geoms(m)
    low = []
    for i in range(len(dof)):
        q = root_quat_xyzw[i]
        d.qpos[:3] = root_pos[i]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.qpos[7:7 + dof.shape[1]] = dof[i]
        mujoco.mj_kinematics(m, d)
        z = [(d.geom_xpos[g][2] + v @ d.geom_xmat[g].reshape(3, 3)[2]).min() for g, v in fg]
        low.append(min(z) if z else float(root_pos[i][2]))
    low = np.array(low)
    p_lo, p_hi = plant_cm[0] / 100.0, plant_cm[1] / 100.0       # a foot below p_lo (default 2 cm) is standing; both feet above p_hi (4 cm): a hop, keep its height
    plant = np.clip((p_hi - low) / (p_hi - p_lo), 0.0, 1.0)
    off = np.empty(len(low)); off[0] = low[0]
    for i in range(1, len(low)):
        off[i] = plant[i] * low[i] + (1.0 - plant[i]) * off[i - 1]
    w = max(3, int(0.2 * fps) | 1); k = np.hanning(w + 2)[1:-1]; k /= k.sum(); h = w // 2
    pad = np.r_[np.full(h, off[0]), off, np.full(w - 1 - h, off[-1])]
    return np.convolve(pad, k, mode="valid"), low


def warp(root_pos, root_quat_xyzw, dof, fps, segs):
    """Re-sample a motion so the kept stretches play one after another, each at its own speed (30 fps output)."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    n = len(dof)
    t_orig = np.arange(n) / fps
    new_len = sum((y - x) / f for x, y, f in segs)
    n_new = max(2, int(round(new_len * fps)) + 1)
    src_t = np.empty(n_new)
    acc = 0.0
    k = 0
    for i in range(n_new):
        t = min(i / fps, new_len)
        while k < len(segs) - 1 and t > acc + (segs[k][1] - segs[k][0]) / segs[k][2] + 1e-9:
            acc += (segs[k][1] - segs[k][0]) / segs[k][2]; k += 1
        x, y, f = segs[k]
        src_t[i] = min(y, x + (t - acc) * f)
    src_t = np.clip(src_t, 0, t_orig[-1])
    pos = np.stack([np.interp(src_t, t_orig, root_pos[:, c]) for c in range(3)], 1)
    q = Slerp(t_orig, Rot.from_quat(root_quat_xyzw))(src_t).as_quat()
    dd = np.stack([np.interp(src_t, t_orig, dof[:, c]) for c in range(dof.shape[1])], 1)
    return pos, q, dd


def _segs(edit_path, n_frames, fps):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import timewarp
    ed = json.load(open(edit_path)) if edit_path and os.path.exists(edit_path) else {}
    dur = (n_frames - 1) / fps
    ed = timewarp.clean(ed, dur)
    return timewarp.segments(ed, dur) if ed else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True)
    ap.add_argument("--pkl"); ap.add_argument("--csv"); ap.add_argument("--csv_header", action="store_true")
    ap.add_argument("--fixes", required=True); ap.add_argument("--keep_orig", action="store_true")
    ap.add_argument("--edit", default="", help="time edit (trim / speed) JSON, applied before the fixes")
    ap.add_argument("--plant", default="2,4", help="foot heights in cm used by --ground: standing below the first, a hop above the second")
    ap.add_argument("--ground", action="store_true", help="finally put the standing foot on the floor (stance-aware root height)")
    a = ap.parse_args()
    PL = tuple(float(x) for x in a.plant.split(","))
    fixes = json.load(open(a.fixes)) if os.path.exists(a.fixes) else []
    names, lo, hi = _limits(a.robot)
    n = len(names)
    fps = 30
    if a.pkl and os.path.exists(a.pkl):
        src = _orig(a.pkl, a.keep_orig)
        mo = dict(pickle.load(open(src, "rb")))
        fps = mo["fps"]
        dof = np.asarray(mo["dof_pos"], dtype=float)
        segs = _segs(a.edit, len(dof), fps)
        if segs:
            mo["root_pos"], mo["root_rot"], dof = warp(np.asarray(mo["root_pos"]), np.asarray(mo["root_rot"]), dof, fps, segs)
        mo["dof_pos"] = apply_fixes(dof, fps, names, lo, hi, fixes) if fixes else dof
        if a.ground:
            off, low = ground_offset(a.robot, np.asarray(mo["root_pos"], dtype=float), np.asarray(mo["root_rot"], dtype=float), np.asarray(mo["dof_pos"]), fps, PL)
            rp = np.array(mo["root_pos"], dtype=float); rp[:, 2] -= off; mo["root_pos"] = rp
            print(f"ground: lowest foot {np.median(low)*100:.1f} cm median -> {np.median(low - off)*100:.1f} cm; max {np.max(low - off)*100:.1f} cm")
        pickle.dump(mo, open(a.pkl, "wb"))
    if a.csv and os.path.exists(a.csv):
        src = _orig(a.csv, a.keep_orig)
        skip = 1 if a.csv_header else 0
        head = open(src).readline().rstrip("\n") if a.csv_header else ""
        d = np.loadtxt(src, delimiter=",", skiprows=skip)
        segs = _segs(a.edit, len(d), fps)
        # layouts: rating  = pos(3) quat xyzw(4) joints | result = time(1) pos(3) quat wxyz(4) joints. Joints are the last n columns.
        off = 1 if a.csv_header else 0
        if segs:
            pos, q, dof = warp(d[:, off:off + 3], (d[:, off + 3:off + 7][:, [1, 2, 3, 0]] if a.csv_header else d[:, off + 3:off + 7]), d[:, -n:], fps, segs)
            cols = [pos, (q[:, [3, 0, 1, 2]] if a.csv_header else q), dof]
            if a.csv_header:
                cols.insert(0, (np.arange(len(dof)) / fps)[:, None])
            d = np.hstack(cols)
        d[:, -n:] = apply_fixes(d[:, -n:], fps, names, lo, hi, fixes) if fixes else d[:, -n:]
        if a.ground:
            quat = d[:, off + 3:off + 7][:, [1, 2, 3, 0]] if a.csv_header else d[:, off + 3:off + 7]
            goff, glow = ground_offset(a.robot, d[:, off:off + 3], quat, d[:, -n:], fps, PL)
            d[:, off + 2] -= goff
            print(f"ground (csv): lowest foot {np.median(glow)*100:.1f} cm median -> {np.median(glow - goff)*100:.1f} cm; max {np.max(glow - goff)*100:.1f} cm")
        np.savetxt(a.csv, d, delimiter=",", header=head, comments="", fmt="%.6f")
    print("fixes applied:", len(fixes), "| time edit:", bool(a.edit and os.path.exists(a.edit) and os.path.getsize(a.edit) > 2))
