"""Light-weight 3D meshes of a robot for the browser pose editor.

The robot's own STL files are big (about 20 MB for the G1), so they are thinned out once (vertex clustering) into small
binary files under static/robots3d/<robot>/ and described by a manifest: per link, which mesh to draw, where it sits
in the link's frame and its colour. The browser then only needs each link's pose per frame to draw the real robot body.

Binary mesh file: uint32 vertex count, uint32 face count, float32 xyz per vertex, uint32 vertex indices per face.
"""
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "static" / "robots3d"
TARGET_FACES = 3500
VERSION = 1


def _rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def _cluster(v, f, cell):
    q = np.floor(v / cell).astype(np.int64)
    _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    nv = np.zeros((counts.size, 3))
    np.add.at(nv, inv, v)
    nv /= counts[:, None]
    f2 = inv[f]
    keep = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
    f2 = f2[keep]
    if len(f2):
        _, first = np.unique(np.sort(f2, axis=1), axis=0, return_index=True)
        f2 = f2[np.sort(first)]
    return nv, f2


def simplify(v, f, target=TARGET_FACES):
    """Thin a mesh out to about `target` faces by merging vertices that fall into the same small cube."""
    if len(f) <= target:
        return v, f
    diag = float(np.linalg.norm(v.max(0) - v.min(0))) or 1.0
    lo, hi, best = diag / 600, diag / 4, None
    for _ in range(14):
        cell = (lo * hi) ** 0.5
        v2, f2 = _cluster(v, f, cell)
        if len(f2) > target:
            lo = cell
        else:
            hi, best = cell, (v2, f2)
    return best if best else _cluster(v, f, hi)


def build(robot: str, urdf: Path) -> dict:
    """Write the thinned meshes and manifest for `robot` from its URDF; returns the manifest."""
    import trimesh
    d = OUT / robot
    d.mkdir(parents=True, exist_ok=True)
    root = ET.parse(urdf).getroot()
    colors = {}
    for m in root.findall("material"):
        c = m.find("color")
        if c is not None and c.get("rgba"):
            colors[m.get("name")] = [float(x) for x in c.get("rgba").split()][:3]
    links = {}
    for link in root.findall("link"):
        for i, vis in enumerate(link.findall("visual")):
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is None:
                continue
            path = (urdf.parent / mesh_el.get("filename")).resolve()
            if not path.exists():
                continue
            tm = trimesh.load(str(path), force="mesh", process=True)
            sc = mesh_el.get("scale")
            v = np.asarray(tm.vertices, dtype=float) * (np.array([float(x) for x in sc.split()]) if sc else 1.0)
            v, f = simplify(v, np.asarray(tm.faces, dtype=np.int64))
            name = f"{link.get('name')}_{i}.bin"
            (d / name).write_bytes(struct.pack("<II", len(v), len(f)) + v.astype("<f4").tobytes() + f.astype("<u4").tobytes())
            o = vis.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, 3] = [float(x) for x in (o.get("xyz") or "0 0 0").split()]
                T[:3, :3] = _rpy_matrix(*[float(x) for x in (o.get("rpy") or "0 0 0").split()])
            mat = vis.find("material")
            col = colors.get(mat.get("name") if mat is not None else None, [0.7, 0.7, 0.7])
            links.setdefault(link.get("name"), []).append(
                {"file": name, "matrix": T.reshape(-1).round(6).tolist(), "color": col})
    manifest = {"version": VERSION, "robot": robot, "links": links}
    (d / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def manifest(robot: str, urdf: Path) -> dict:
    """The manifest for `robot`, building the thinned meshes on first use (a few seconds)."""
    mp = OUT / robot / "manifest.json"
    if mp.exists():
        try:
            m = json.loads(mp.read_text())
            if m.get("version") == VERSION:
                return m
        except Exception:  # noqa: BLE001
            pass
    return build(robot, urdf)
