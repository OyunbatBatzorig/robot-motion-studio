"""Headless GVHMR -> any GMR-supported robot retarget. Saves a joint trajectory CSV (time + root pose + one
column per joint, named from the robot's own model), a GMR-style pkl, and a small quality summary.

Run inside the `gmr` conda env:
  python retarget_robot.py --robot unitree_h1 --gvhmr_pred_file .../hmr4d_results.pt --out_dir OUT --name take
GMR itself is not modified; this only imports it.
"""
import argparse, json, os, pickle, sys
import numpy as np
import mujoco
import general_motion_retargeting as gmr_pkg
from general_motion_retargeting import params
from general_motion_retargeting.utils.smpl import get_gvhmr_data_offline_fast, load_gvhmr_pred_file


def foot_geoms(m):
    """Mesh geoms on foot/ankle/toe bodies (their lowest vertex defines where the floor is)."""
    out = []
    for g in range(m.ngeom):
        bname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").lower()
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and any(k in bname for k in ("ankle", "foot", "toe")):
            mid = m.geom_dataid[g]; a0 = m.mesh_vertadr[mid]
            out.append((g, np.array(m.mesh_vert[a0:a0 + m.mesh_vertnum[mid]])))
    return out


def lowest_point(m, d, fg):
    z = []
    for g, v in fg:
        w = d.geom_xpos[g][2] + v @ d.geom_xmat[g].reshape(3, 3)[2]
        z.append(w.min())
    return min(z) if z else float(min(d.geom_xpos[g][2] for g in range(m.ngeom) if m.geom_bodyid[g] > 0))


ap = argparse.ArgumentParser()
ap.add_argument("--robot", required=True)
ap.add_argument("--gvhmr_pred_file", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--name", default="take")
ap.add_argument("--plant", default="2,4", help="foot heights in cm: standing below the first, a hop above the second")
ap.add_argument("--ground", default="stance", choices=["stance", "rolling", "off"], help="how the root height is fixed so the feet touch the floor")
ap.add_argument("--overrides", default="", help="JSON file with GMR setting overrides (see app/ik_overrides.py)")
ap.add_argument("--continuity", type=float, default=10.0,
                help="how strongly each frame is kept close to the previous one (0 = off). GMR alone solves every frame separately, which makes the joints snap now and then.")
a = ap.parse_args()

gmr_root = os.path.dirname(os.path.dirname(os.path.abspath(gmr_pkg.__file__)))
smplx_folder = os.path.join(gmr_root, "assets", "body_models")
smplx_data, body_model, smplx_output, height = load_gvhmr_pred_file(a.gvhmr_pred_file, smplx_folder)
frames, fps = get_gvhmr_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=30)
print(f"human height {height:.2f} m, {len(frames)} frames @ {fps} Hz")

if a.overrides and os.path.exists(a.overrides):
    ov = json.load(open(a.overrides))
    if ov:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import ik_overrides
        cfg = ik_overrides.apply(json.load(open(str(params.IK_CONFIG_DICT["smplx"][a.robot]))), ov)
        os.makedirs(a.out_dir, exist_ok=True)
        custom = os.path.join(a.out_dir, f"_ik_{a.robot}.json")
        json.dump(cfg, open(custom, "w"), indent=1)
        params.IK_CONFIG_DICT["smplx"][a.robot] = custom        # same dict GMR reads from
retarget = gmr_pkg.GeneralMotionRetargeting(actual_human_height=height, src_human="smplx", tgt_robot=a.robot, verbose=False)
# The solver starts from the robot's default pose, so the first few frames are just it settling onto the dancer's first pose.
# Let it settle on frame 1 before recording, so the take does not open with a fake jump.
for _ in range(25):
    retarget.retarget(frames[1])
post = None
if a.continuity > 0:
    import mink
    cost = np.full(retarget.model.nv, float(a.continuity)); cost[:6] = 0.0      # never hold the free base
    post = mink.PostureTask(retarget.model, cost=cost)
    post.set_target_from_configuration(retarget.configuration)
    retarget.tasks1.append(post); retarget.tasks2.append(post)
rows = []
for i in range(1, len(frames)):
    if post is not None and rows: post.set_target(rows[-1])        # stay close to where the previous frame ended
    rows.append(retarget.retarget(frames[i]).copy())
qpos = np.array(rows)

m = mujoco.MjModel.from_xml_path(str(params.ROBOT_XML_DICT[a.robot]))
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
lo = np.array([m.jnt_range[j][0] for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE])
hi = np.array([m.jnt_range[j][1] for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE])
dof = qpos[:, 7:]
assert dof.shape[1] == len(names), (dof.shape, len(names))

# Raw GMR output leaves the root floating (it does not know where the floor is). Put the lowest point of
# the robot on z = 0 (2nd percentile over the take, so brief foot lifts do not count as the floor).
d_ = mujoco.MjData(m)
fg = foot_geoms(m)
lowest = []
for q in qpos:
    d_.qpos[:] = q
    mujoco.mj_kinematics(m, d_)
    lowest.append(lowest_point(m, d_, fg))
lowest = np.array(lowest)
# Same idea as tools/ground_fix.py: a rolling minimum over 0.6 s (so a lifted foot does not count as the
# floor), smoothed, subtracted from root z. Only root height changes; joint angles are untouched.
def _rolling_min(x, w):
    h = w // 2
    pad = np.r_[np.full(h, x[0]), x, np.full(h, x[-1])]
    return np.array([pad[i:i + w].min() for i in range(len(x))])
def _smooth(x, w):
    k = np.hanning(w + 2)[1:-1]; k /= k.sum(); h = w // 2
    pad = np.r_[np.full(h, x[0]), x, np.full(w - 1 - h, x[-1])]
    return np.convolve(pad, k, mode="valid")
w = max(3, int(0.6 * fps) | 1)
offset_rolling = _smooth(_rolling_min(lowest, w), w)
# Stance-aware (default): look at each frame separately. If a foot is within a few cm of the floor the dancer is standing on it,
# so that foot is put exactly on the floor. If both feet are clearly off the floor (a jump or hop of more than about 4 cm) the root keeps the height it had,
# so real airtime stays. The root height only changes; joint angles are untouched.
P_LO, P_HI = (float(x) / 100.0 for x in a.plant.split(","))
plant = np.clip((P_HI - lowest) / (P_HI - P_LO), 0.0, 1.0)          # 1: a foot is within 2 cm of the floor, 0: both feet more than 4 cm up (a hop stays a hop)
off_s = np.empty(len(lowest)); off_s[0] = lowest[0]
for i in range(1, len(lowest)):
    off_s[i] = plant[i] * lowest[i] + (1.0 - plant[i]) * off_s[i - 1]
offset_stance = _smooth(off_s, max(3, int(0.2 * fps) | 1))
offset = offset_stance if a.ground == "stance" else offset_rolling if a.ground == "rolling" else np.zeros_like(lowest)
after = lowest - offset
print(f"feet above the floor after the fix: {a.ground}: {int((after > 0.03).sum())}/{len(after)} frames over 3 cm "
      f"(the other method: {int(((lowest - (offset_rolling if a.ground == 'stance' else offset_stance)) > 0.03).sum())})")
qpos[:, 2] -= offset
ground = float(np.median(offset))
print(f"ground fix: root z lowered by {offset.min():.2f} .. {offset.max():.2f} m (median {ground:.2f} m)")

os.makedirs(a.out_dir, exist_ok=True)
t = (np.arange(len(qpos)) / fps)[:, None]
cols = ["time_s", "root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz"] + names
np.savetxt(os.path.join(a.out_dir, f"{a.name}_{a.robot}_joints.csv"), np.hstack([t, qpos]), delimiter=",",
           header=",".join(cols), comments="", fmt="%.6f")
pickle.dump({"fps": fps, "root_pos": qpos[:, :3], "root_rot": qpos[:, 3:7][:, [1, 2, 3, 0]], "dof_pos": dof,
             "joint_names": names}, open(os.path.join(a.out_dir, f"{a.name}_{a.robot}.pkl"), "wb"))

vel = np.abs(np.diff(dof, axis=0)) * fps
span = hi - lo
viol = ((dof < lo - 1e-3) | (dof > hi + 1e-3)).mean()
summary = {"robot": a.robot, "continuity": a.continuity, "frames": int(len(qpos)), "fps": fps, "joints": len(names), "ground_fix_m": round(ground, 3),
           "frames_outside_joint_limits_pct": round(float(((dof < lo - 1e-3) | (dof > hi + 1e-3)).any(1).mean() * 100), 2),
           "joint_speed_p99_rad_s": round(float(np.percentile(vel, 99)), 2),
           "joint_speed_max_rad_s": round(float(vel.max()), 2),
           "joint_names": names}
_st = np.abs(np.diff(dof, axis=0)); _ac = np.abs(np.diff(dof, n=2, axis=0))
summary["max_step_rad"] = round(float(_st.max()), 3)
summary["snap_frames"] = int((((_st[1:] >= 0.22) | (_ac >= 0.15)).any(axis=1)).sum())   # frames where some joint snaps
json.dump(summary, open(os.path.join(a.out_dir, f"{a.name}_{a.robot}_summary.json"), "w"), indent=2)
print(json.dumps({k: v for k, v in summary.items() if k != "joint_names"}, indent=2))
