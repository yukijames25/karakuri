"""形を三角形にして、表示用（base64 の Float32 / Uint32）にする。"""
from __future__ import annotations

import base64

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS


def tessellate(shape, deflection=0.3, angular=0.5):
    BRepMesh_IncrementalMesh(shape, deflection, False, angular, True)
    pos, idx = [], []
    base = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n = tri.NbNodes()
            for i in range(1, n + 1):
                p = tri.Node(i).Transformed(trsf)
                pos.append((p.X(), p.Y(), p.Z()))
            rev = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                if rev:
                    b, c = c, b
                idx.append((base + a - 1, base + b - 1, base + c - 1))
            base += n
        exp.Next()
    p = np.asarray(pos, dtype=np.float32).reshape(-1, 3)
    i = np.asarray(idx, dtype=np.uint32).reshape(-1, 3)
    return weld(p, i)


def weld(p, i, q=1e-3):
    """同じ位置の頂点をまとめる（ファイルを小さくする）。"""
    if len(p) == 0:
        return p, i
    key = np.round(p / q).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return p[first], inv.reshape(-1)[i].astype(np.uint32)


def encode(p, i):
    return {
        "p": base64.b64encode(np.ascontiguousarray(p, dtype=np.float32).tobytes()).decode("ascii"),
        "i": base64.b64encode(np.ascontiguousarray(i, dtype=np.uint32).tobytes()).decode("ascii"),
        "nv": int(len(p)), "nt": int(len(i)),
    }
