"""Render a retargeted robot motion (the pkl written by retarget_robot.py) as an mp4. Run in the `gmr` env."""
import argparse, os, pickle
import numpy as np, mujoco, imageio
from general_motion_retargeting import params

ap = argparse.ArgumentParser()
ap.add_argument("--robot", required=True)
ap.add_argument("--pkl", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--size", default="360x480")
a = ap.parse_args()
W, H = (int(x) for x in a.size.split("x"))
mo = pickle.load(open(a.pkl, "rb"))
m = mujoco.MjModel.from_xml_path(str(params.ROBOT_XML_DICT[a.robot])); d = mujoco.MjData(m)
m.vis.global_.offwidth = W; m.vis.global_.offheight = H
r = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.azimuth = 270; cam.elevation = -18; cam.distance = 3.4   # looking down a little, so distances on the floor can be read

# ---- floor marks: where the robot started, where its centre of mass is now (straight below it), and the path so far ----
# The camera follows the robot, so without these you cannot tell how far it has really travelled.
T = len(mo["dof_pos"]); com = np.zeros((T, 2))
for i in range(T):
    rr = mo["root_rot"][i]
    d.qpos[:3] = mo["root_pos"][i]; d.qpos[3:7] = [rr[3], rr[0], rr[1], rr[2]]; d.qpos[7:] = mo["dof_pos"][i]
    mujoco.mj_forward(m, d)
    com[i] = d.subtree_com[0][:2]                 # whole-body centre of mass; only its position on the floor is drawn
START_RGBA, TRAIL_RGBA, COM_RGBA = [0.95, 0.95, 0.95, 1], [1.0, 0.62, 0.15, 1], [0.2, 0.95, 0.65, 1]
def _add(scene, kind, size, pos, rgba):
    if scene.ngeom >= scene.maxgeom: return None
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, kind, np.asarray(size, dtype=float), np.asarray(pos, dtype=float), np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
    scene.ngeom += 1
    return g
def draw_floor_marks(scene, i):
    _add(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.09, 0.003, 0], [com[0, 0], com[0, 1], 0.004], START_RGBA)
    idx = list(range(0, i + 1, 2))
    for a_, b_ in zip(idx[:-1], idx[1:]):
        if np.linalg.norm(com[b_] - com[a_]) < 1e-4: continue
        g = _add(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, [0.008, 0, 0], [0, 0, 0], TRAIL_RGBA)
        if g is not None:
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.008, np.array([*com[a_], 0.007]), np.array([*com[b_], 0.007]))
    _add(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.06, 0.004, 0], [com[i, 0], com[i, 1], 0.008], COM_RGBA)

wr = imageio.get_writer(a.out, fps=mo["fps"], codec="libx264", quality=7, macro_block_size=1)
for i in range(T):
    rr = mo["root_rot"][i]                                   # xyzw in the pkl, MuJoCo wants wxyz
    d.qpos[:3] = mo["root_pos"][i]; d.qpos[3:7] = [rr[3], rr[0], rr[1], rr[2]]; d.qpos[7:] = mo["dof_pos"][i]
    mujoco.mj_forward(m, d)
    cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.85]
    r.update_scene(d, camera=cam); draw_floor_marks(r.scene, i); wr.append_data(r.render())
wr.close(); print("ok", a.out)
