"""Render the human motion from a GVHMR result on a SMPL-X avatar (neutral / male / female) as an mp4.

Run in the `gmr` conda env (needs smplx, torch, mujoco, imageio):
  python avatar_video.py --gvhmr_pred_file .../hmr4d_results.pt --gender neutral --out avatar.mp4
The body shape comes from the same SMPL parameters GVHMR estimated; only the base mesh (gender) changes.
"""
import argparse, os, sys, tempfile
import numpy as np
import torch, smplx, mujoco, imageio
import general_motion_retargeting as gmr_pkg

ap = argparse.ArgumentParser()
ap.add_argument("--gvhmr_pred_file", required=True)
ap.add_argument("--gender", default="neutral", choices=["neutral", "male", "female"])
ap.add_argument("--out", required=True)
ap.add_argument("--skip_first", type=int, default=1, help="GMR's robot motion starts at frame 1; keep the two in step")
ap.add_argument("--size", default="360x480")
a = ap.parse_args()
W, H = (int(x) for x in a.size.split("x"))

gmr_root = os.path.dirname(os.path.dirname(os.path.abspath(gmr_pkg.__file__)))
pred = torch.load(a.gvhmr_pred_file)["smpl_params_global"]
n = pred["body_pose"].shape[0]
model = smplx.create(os.path.join(gmr_root, "assets", "body_models"), "smplx", gender=a.gender, use_pca=False)
betas = torch.tensor(np.pad(pred["betas"][0].numpy(), (0, 6))).float().view(1, -1)
with torch.no_grad():
    out = model(betas=betas, global_orient=pred["global_orient"].float(), body_pose=pred["body_pose"].float(),
                transl=pred["transl"].float(), left_hand_pose=torch.zeros(n, 45), right_hand_pose=torch.zeros(n, 45),
                jaw_pose=torch.zeros(n, 3), leye_pose=torch.zeros(n, 3), reye_pose=torch.zeros(n, 3))
v = out.vertices.numpy()[a.skip_first:]                     # (T, V, 3), y-up
faces = model.faces.astype(np.int64)
T = len(v)
v = np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)       # -> z-up

# keep the feet on the floor: rolling minimum of the lowest vertex (same idea as ground_fix.py)
low = v[..., 2].min(1)
w = max(3, int(0.6 * 30) | 1); h = w // 2
pad = np.r_[np.full(h, low[0]), low, np.full(h, low[-1])]
rm = np.array([pad[i:i + w].min() for i in range(T)])
k = np.hanning(w + 2)[1:-1]; k /= k.sum()
sm = np.convolve(np.r_[np.full(h, rm[0]), rm, np.full(w - 1 - h, rm[-1])], k, mode="valid")
v[..., 2] -= sm[:, None]

tmp = tempfile.mkdtemp()
obj = os.path.join(tmp, "body.obj")
with open(obj, "w") as f:
    for p in v[0]: f.write("v %.5f %.5f %.5f\n" % tuple(p))
    for t in faces: f.write("f %d %d %d\n" % tuple(t + 1))
xml = f"""<mujoco>
  <visual><global offwidth="{W}" offheight="{H}"/><headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6"/></visual>
  <asset>
    <mesh name="b" file="body.obj"/>
    <texture type="skybox" builtin="gradient" rgb1="0.75 0.8 0.85" rgb2="0.08 0.09 0.1" width="64" height="64"/>
    <texture name="g" type="2d" builtin="checker" rgb1="0.22 0.23 0.25" rgb2="0.17 0.18 0.2" width="256" height="256"/>
    <material name="gm" texture="g" texrepeat="12 12" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="2 -2 4" dir="-0.4 0.4 -1" diffuse="0.7 0.7 0.7"/>
    <geom type="plane" size="30 30 0.1" material="gm"/>
    <body name="avatar"><geom type="mesh" mesh="b" rgba="0.82 0.84 0.86 1"/></body>
  </worldbody></mujoco>"""
open(os.path.join(tmp, "s.xml"), "w").write(xml)
m = mujoco.MjModel.from_xml_path(os.path.join(tmp, "s.xml")); d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
# MuJoCo re-centres and rotates the mesh internally; recover that rigid transform from frame 0.
cw, ci = v[0].mean(0), np.array(m.mesh_vert).mean(0)
Hm = (v[0] - cw).T @ (np.array(m.mesh_vert) - ci)
U, _, Vt = np.linalg.svd(Hm); Rm = U @ Vt
if np.linalg.det(Rm) < 0: U[:, -1] *= -1; Rm = U @ Vt
r = mujoco.Renderer(m, H, W)

def vertex_normals(vv):
    fn = np.cross(vv[faces[:, 1]] - vv[faces[:, 0]], vv[faces[:, 2]] - vv[faces[:, 0]])
    nn = np.zeros_like(vv)
    for j in range(3): np.add.at(nn, faces[:, j], fn)
    return nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9)

# facing direction at the start (hips axis x up) -> put the camera in front of the dancer
j = model.joints if hasattr(model, "joints") else None
fwd = np.cross(np.array([0, 0, 1.0]), (v[0][np.argmax(v[0][:, 1])] - v[0][np.argmin(v[0][:, 1])]))
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.elevation = -8; cam.distance = 3.6
wr = imageio.get_writer(a.out, fps=30, codec="libx264", quality=7, macro_block_size=1)
for t in range(T):
    d_internal = (v[t] - cw) @ Rm + ci
    m.mesh_vert[:] = d_internal.astype(np.float32)
    m.mesh_normal[:] = (vertex_normals(v[t]) @ Rm).astype(np.float32)
    mujoco.mjr_uploadMesh(m, r._mjr_context, 0)
    c = v[t].mean(0)
    cam.lookat[:] = [c[0], c[1], 0.85]
    cam.azimuth = 270
    r.update_scene(d, camera=cam); wr.append_data(r.render())
wr.close(); print("ok", a.out, T, "frames")
