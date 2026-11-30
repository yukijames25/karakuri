"""同じ部品の「姿勢違い」の STEP を比べて、動くまとまり（剛体）と関節を推定する。

1. 部品ごとに、基準の姿勢から各姿勢への剛体変換（回転 R・移動 t）を求める。
   - 頂点の並びが同じなら Kabsch（最小二乗の重ね合わせ）。
   - 並びが変わっていても形が同じなら、主軸で大まかに合わせてから最近点の反復（ICP）。
   - 形そのものが変わる部品（姿勢によって長さが違う、など）は「変形」として別に報告する。
2. すべての姿勢で同じ変換をする部品を 1 つのまとまり（ボディ）にする。動かないものは「固定」。
3. ボディどうしの相対的な動きが「1 本の軸まわりの回転」「1 方向の直進」、
   または「同じ軸の回転＋直進（関節 2 つ）」で説明できるかを調べ、関節の木を作る。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GeomAbs import GeomAbs_Line
from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

MATCH_TOL = 0.05     # mm: 剛体で重なったとみなすずれ
JOINT_TOL = 0.5      # mm: 1 自由度で説明できたとみなすずれ


def vertices(shape, samples=8) -> np.ndarray:
    """頂点と、曲線の辺の上の点（円柱は頂点が継ぎ目の 2 つしかなく、回転が決まらないため）。"""
    pts = []
    exp = TopExp_Explorer(shape, TopAbs_VERTEX)
    while exp.More():
        p = BRep_Tool.Pnt_s(TopoDS.Vertex(exp.Current()))
        pts.append((p.X(), p.Y(), p.Z()))
        exp.Next()
    # 頂点が十分ある形はそれだけで向きが決まる。曲線の辺の点は姿勢によって取れる位置がずれることがあるので、
    # 頂点が少ない形（円柱など）にだけ足す。
    if len(np.unique(np.round(np.asarray(pts, dtype=float), 6), axis=0)) >= 8:
        return np.asarray(pts, dtype=float)
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        c = BRepAdaptor_Curve(TopoDS.Edge(exp.Current()))
        if c.GetType() != GeomAbs_Line:
            u0, u1 = c.FirstParameter(), c.LastParameter()
            for k in range(1, samples):
                p = c.Value(u0 + (u1 - u0) * k / samples)
                pts.append((p.X(), p.Y(), p.Z()))
        exp.Next()
    return np.asarray(pts, dtype=float)


def kabsch(a: np.ndarray, b: np.ndarray):
    """対応する点の組 a→b の剛体変換 (R, t) と最大のずれ（mm）。"""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    h = (a - ca).T @ (b - cb)
    u, _, vt = np.linalg.svd(h)
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    t = cb - r @ ca
    err = float(np.max(np.linalg.norm((a @ r.T + t) - b, axis=1))) if len(a) else 0.0
    return r, t, err


def _nn(src: np.ndarray, dst: np.ndarray):
    """src の各点に一番近い dst の点（総当たり、ブロックごと）。"""
    idx = np.empty(len(src), dtype=int)
    dist = np.empty(len(src))
    for i in range(0, len(src), 256):
        d = ((src[i:i + 256, None, :] - dst[None, :, :]) ** 2).sum(-1)
        j = d.argmin(axis=1)
        idx[i:i + 256] = j
        dist[i:i + 256] = np.sqrt(d[np.arange(len(j)), j])
    return idx, dist


def _dedup(p: np.ndarray):
    return np.unique(np.round(p, 6), axis=0)


def register(a: np.ndarray, b: np.ndarray, sample=600, iters=30):
    """点の並びが違っても、同じ形 a を b に重ねる剛体変換。重ならなければ None。"""
    a, b = _dedup(a), _dedup(b)
    if len(a) != len(b) or len(a) < 4:
        return None
    ca, cb = a.mean(0), b.mean(0)
    _, sa, va = np.linalg.svd(a - ca, full_matrices=False)
    _, sb, vb = np.linalg.svd(b - cb, full_matrices=False)
    if not np.allclose(sa, sb, rtol=1e-3, atol=1e-3):
        return None
    rng = np.random.default_rng(0)
    sub = a[rng.choice(len(a), size=min(sample, len(a)), replace=False)]
    best = None
    for s in product([1, -1], repeat=3):
        r = vb.T @ np.diag(s) @ va
        if np.linalg.det(r) < 0:
            continue
        t = cb - r @ ca
        for _ in range(iters):
            moved = sub @ r.T + t
            j, dist = _nn(moved, b)
            r, t, _ = kabsch(sub, b[j])
            if dist.max() < 1e-6:
                break
        _, dist = _nn(sub @ r.T + t, b)
        err = float(dist.max())
        if best is None or err < best[2]:
            best = (r, t, err)
        if err < MATCH_TOL:
            break
    if best is None or best[2] > MATCH_TOL:
        return None
    # 全点で確かめる
    _, dist = _nn(a @ best[0].T + best[1], b)
    return (best[0], best[1], float(dist.max())) if dist.max() <= MATCH_TOL else None


def to_m(r, t):
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = t
    return m


def axis_angle(r):
    """回転行列 → (単位軸, 角度[度])。角度は 0〜180。"""
    ang = float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
    if ang < 1e-6:
        return np.array([0.0, 0.0, 1.0]), 0.0
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if np.linalg.norm(v) < 1e-6:            # 180 度: 固有ベクトルで
        w, vec = np.linalg.eig(r)
        v = np.real(vec[:, int(np.argmin(np.abs(w - 1)))])
    return v / np.linalg.norm(v), ang


def rodrigues(axis, deg):
    th = np.radians(deg)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * (k @ k)


@dataclass
class Body:
    id: int
    parts: list[str]
    poses: list[np.ndarray]              # 姿勢ごとの 4x4（基準の姿勢から）
    fixed: bool = False


@dataclass
class Joint:
    child: int
    parent: int
    kind: str                            # "revolute" | "prismatic" | "cylindrical" | "complex"
    axis: list[float]
    point: list[float]                   # 回転軸の上の 1 点（回転のとき）
    values: list[float]                  # 姿勢ごとの角度（度）または移動量（mm）
    slide: list[float] = field(default_factory=list)   # cylindrical の直進量（mm）
    residual: float = 0.0
    note: str = ""


@dataclass
class Deform:
    part: str
    kind: str                            # "renamed"（姿勢によって無い）| "stretched"（形が変わる）
    detail: str


@dataclass
class Kinematics:
    pose_names: list[str]
    bodies: list[Body]
    joints: list[Joint]
    part_body: dict[str, int]
    deforms: list[Deform] = field(default_factory=list)


def same(m1, m2, tol_r=1e-4, tol_t=0.01):
    return np.allclose(m1[:3, :3], m2[:3, :3], atol=tol_r) and np.allclose(m1[:3, 3], m2[:3, 3], atol=tol_t)


def _extent(v):
    return np.ptp(v, axis=0)


def _pca_extent(v):
    c = v - v.mean(axis=0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return np.sort(np.ptp(c @ vt.T, axis=0))


def part_motions(pose_names, pose_parts: list[dict[str, np.ndarray]]):
    base = pose_parts[0]
    motions, deforms = {}, []
    all_names = set().union(*[set(p) for p in pose_parts])
    for name in sorted(all_names):
        present = [name in pp for pp in pose_parts]
        if not all(present):
            have = [pose_names[i] for i, ok in enumerate(present) if ok]
            deforms.append(Deform(name, "renamed", "この部品は一部の姿勢にしかありません（" + "・".join(have) + "）。付け替えで名前が変わった、または消えた部品です"))
            continue
        v0 = base[name]
        ms = [np.eye(4)]
        bad = None
        for i, pp in enumerate(pose_parts[1:], start=1):
            v = pp[name]
            fit = None
            if v.shape == v0.shape:
                r, t, err = kabsch(v0, v)
                if err <= MATCH_TOL:
                    fit = (r, t)
            if fit is None:
                reg = register(v0, v) or register(v0, v, sample=2000, iters=60)
                if reg:
                    fit = reg[:2]
            if fit is None:
                bad = i
                break
            ms.append(to_m(*fit))
        if bad is None:
            motions[name] = ms
        else:
            a0, a1 = _dedup(v0), _dedup(pose_parts[bad][name])
            # 向きに関係しない大きさ（主軸方向の幅）が同じなら、形は同じで向きだけ違う
            if len(a0) == len(a1) and np.allclose(_pca_extent(a0), _pca_extent(a1), atol=0.05):
                deforms.append(Deform(name, "unaligned", f"「{pose_names[0]}」と「{pose_names[bad]}」で形は同じですが、重ね合わせられませんでした（対称に近い形など）。関節の推定から外しています"))
                continue
            e0, e1 = _extent(a0), _extent(a1)
            diffs = [f"{'XYZ'[k]} {e0[k]:.1f}→{e1[k]:.1f} mm" for k in range(3) if abs(e0[k] - e1[k]) > 0.05]
            deforms.append(Deform(name, "stretched", f"「{pose_names[0]}」と「{pose_names[bad]}」で形が違います"
                                  + (f"（外形 {', '.join(diffs)}）" if diffs else "（外形は同じで中身が違う）")
                                  + "。実物の部品は伸び縮みしないので、ここには伸びる仕組み（入れ子の段・ねじ・ベルトなど）が別に要ります"))
    return motions, deforms


def group_bodies(motions: dict[str, list[np.ndarray]]) -> list[Body]:
    bodies: list[Body] = []
    for name, ms in motions.items():
        for b in bodies:
            if all(same(a, c) for a, c in zip(b.poses, ms)):
                b.parts.append(name)
                break
        else:
            bodies.append(Body(id=len(bodies), parts=[name], poses=ms))
    for b in bodies:
        b.fixed = all(same(m, np.eye(4)) for m in b.poses)
    bodies.sort(key=lambda b: (not b.fixed, -len(b.parts)))
    for i, b in enumerate(bodies):
        b.id = i
    return bodies


def relative(parent: Body, child: Body):
    """親に乗って見た、子の基準姿勢からの動き。"""
    return [np.linalg.inv(p) @ c for p, c in zip(parent.poses, child.poses)]


def fit_joint(rel: list[np.ndarray]):
    """相対運動の列を、回転・直進・回転＋同軸の直進のどれかで説明する。
    戻り値 dict(kind, axis, point, values, slide, residual)。"""
    aa = [axis_angle(m[:3, :3]) for m in rel]
    ts = np.array([m[:3, 3] for m in rel])
    if max(a for _, a in aa) < 0.05:
        if np.max(np.linalg.norm(ts, axis=1)) < 0.01:
            return dict(kind="rigid", axis=[0, 0, 0], point=[0, 0, 0], values=[0.0] * len(rel), slide=[], residual=0.0)
        _, _, vt = np.linalg.svd(ts, full_matrices=False)
        d = vt[0] if vt[0][np.argmax(np.abs(vt[0]))] > 0 else -vt[0]
        vals = ts @ d
        resid = float(np.max(np.linalg.norm(ts - np.outer(vals, d), axis=1)))
        return dict(kind="prismatic", axis=d.tolist(), point=[0, 0, 0], values=[round(float(v), 2) for v in vals], slide=[], residual=resid)
    k = int(np.argmax([a for _, a in aa]))
    ax = aa[k][0]
    if ax[np.argmax(np.abs(ax))] < 0:
        ax = -ax
    # すべての姿勢について、軸 ax まわりの符号つき角度
    vals = []
    for (a2, ang) in aa:
        vals.append(round(ang * (1.0 if a2 @ ax >= 0 else -1.0), 2) if ang > 0.05 else 0.0)
    # 軸の上の点 p と同軸の直進 s を最小二乗で: t_i = (I - R_i) p + s_i ax
    rows, rhs = [], []
    n = len(rel)
    for i, m in enumerate(rel):
        r = rodrigues(ax, vals[i])
        row = np.zeros((3, 3 + n))
        row[:, :3] = np.eye(3) - r
        row[:, 3 + i] = ax
        rows.append(row)
        rhs.append(m[:3, 3])
    rows.append(np.hstack([ax[None, :], np.zeros((1, n))]))   # p は軸に垂直な成分だけ
    rhs.append(np.zeros(1))
    sol = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
    p, s = sol[:3], sol[3:]
    resid = 0.0
    for i, m in enumerate(rel):
        r = rodrigues(ax, vals[i])
        tt = (np.eye(3) - r) @ p + s[i] * ax
        resid = max(resid, float(np.linalg.norm(tt - m[:3, 3])), float(np.abs(r - m[:3, :3]).max()) * 200)
    kind = "cylindrical" if np.max(np.abs(s)) > 0.5 else "revolute"
    return dict(kind=kind, axis=ax.tolist(), point=p.tolist(), values=vals,
                slide=[round(float(x), 2) for x in s] if kind == "cylindrical" else [], residual=resid)


def build_tree(bodies: list[Body], centers: dict[int, np.ndarray]) -> list[Joint]:
    """固定から順に、関節で説明できて、一番近いボディを親にする。"""
    placed = [b for b in bodies if b.fixed] or [bodies[0]]
    rest = [b for b in bodies if b not in placed]
    joints: list[Joint] = []
    rank = {"revolute": 0, "prismatic": 0, "cylindrical": 1}
    while rest:
        best = None
        for c in rest:
            for p in placed:
                f = fit_joint(relative(p, c))
                ok = f["kind"] in rank and f["residual"] <= JOINT_TOL
                dist = float(np.linalg.norm(centers[c.id] - centers[p.id]))
                score = (rank[f["kind"]] if ok else 9, dist)
                if best is None or score < best[0]:
                    best = (score, c, p, f, ok)
        _, c, p, f, ok = best
        joints.append(Joint(child=c.id, parent=p.id, kind=f["kind"] if ok else "complex",
                            axis=[round(x, 4) for x in f["axis"]], point=[round(x, 2) for x in f["point"]],
                            values=f["values"], slide=f["slide"], residual=round(f["residual"], 3),
                            note="" if ok else "1 本の軸の回転・直進では説明できない動き（間の部品が比べられない、または複数の関節が同時に動いた）"))
        placed.append(c)
        rest.remove(c)
    return joints


def analyze(pose_names: list[str], pose_parts: list[dict[str, np.ndarray]]) -> Kinematics:
    motions, deforms = part_motions(pose_names, pose_parts)
    bodies = group_bodies(motions)
    centers = {b.id: np.mean([pose_parts[0][n].mean(axis=0) for n in b.parts], axis=0) for b in bodies}
    joints = build_tree(bodies, centers)
    part_body = {n: b.id for b in bodies for n in b.parts}
    return Kinematics(pose_names=pose_names, bodies=bodies, joints=joints, part_body=part_body, deforms=deforms)
