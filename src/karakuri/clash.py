"""部品どうしのめり込み（干渉）を測る。

外形の箱が重なる組だけを、OpenCASCADE のブーリアン（共通部分）で体積まで測る。
「めり込み」= 共通部分の体積が min_volume を超える組。深さの目安として、共通部分の外形の一番短い辺も出す。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.Bnd import Bnd_Box
from OCP.GProp import GProp_GProps


@dataclass
class Clash:
    a: str
    b: str
    volume: float          # mm^3
    depth: float           # 共通部分の外形の一番短い辺（mm）＝めり込みの深さの目安
    center: tuple          # 共通部分の重心
    bbox: tuple
    shape: object = None   # 共通部分（表示用）


def _box(shape, gap=0.0):
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    if gap:
        b.Enlarge(gap)
    return b


def _bounds(b: Bnd_Box):
    lo, hi = b.CornerMin(), b.CornerMax()
    return (lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z())


def find_clashes(parts, min_volume=1.0, skip=lambda a, b: False, verbose=False, fuzzy=1e-3):
    """parts: [(name, shape)]。戻り値: Clash のリスト（体積の大きい順）。"""
    boxes = [(n, s, _box(s)) for n, s in parts]
    pairs = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if skip(boxes[i][0], boxes[j][0]):
                continue
            if not boxes[i][2].IsOut(boxes[j][2]):
                pairs.append((i, j))
    if verbose:
        print(f"  外形が重なる組 {len(pairs)}")
    out = []
    t0 = time.time()
    for i, j in pairs:
        na, sa, _ = boxes[i]
        nb, sb, _ = boxes[j]
        op = BRepAlgoAPI_Common(sa, sb)
        if fuzzy:
            op.SetFuzzyValue(fuzzy)
        op.Build()
        if not op.IsDone():
            continue
        res = op.Shape()
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(res, props)
        vol = props.Mass()
        if vol < min_volume:
            continue
        c = props.CentreOfMass()
        bb = _bounds(_box(res))
        depth = min(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2])
        out.append(Clash(na, nb, vol, depth, (c.X(), c.Y(), c.Z()), bb, res))
    if verbose:
        print(f"  ブーリアン {len(pairs)} 組 {time.time() - t0:.1f} 秒、めり込み {len(out)} 組")
    out.sort(key=lambda c: -c.volume)
    return out
