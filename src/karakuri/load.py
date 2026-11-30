"""STEP（アセンブリ）を読み、名前つきの部品の一覧にする。

部品 = STEP の PRODUCT（名前）ごとの形。色があれば一緒に読む。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.Bnd import Bnd_Box
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Shape
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool


@dataclass
class Part:
    name: str
    shape: TopoDS_Shape
    color: tuple[float, float, float] | None = None
    bbox: tuple[float, float, float, float, float, float] = (0, 0, 0, 0, 0, 0)
    volume: float = 0.0
    centroid: tuple[float, float, float] = (0, 0, 0)
    n_solids: int = 0
    extra: dict = field(default_factory=dict)


def _name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def _color(ctool, label: TDF_Label, shape: TopoDS_Shape):
    # この版の OCP はラベル版の GetColor を公開していないので、形（と最初のソリッド・面）で探す
    c = Quantity_Color()
    cands = [shape]
    for kind in (TopAbs_SOLID, TopAbs_FACE):
        exp = TopExp_Explorer(shape, kind)
        if exp.More():
            cands.append(exp.Current())
    for s in cands:
        for ct in (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen):
            if ctool.GetColor(s, ct, c):
                return (c.Red(), c.Green(), c.Blue())
    return None


def measure(shape: TopoDS_Shape):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    lo, hi = box.CornerMin(), box.CornerMax()
    xmin, ymin, zmin, xmax, ymax, zmax = lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    c = props.CentreOfMass()
    n = 0
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        n += 1
        exp.Next()
    return (xmin, ymin, zmin, xmax, ymax, zmax), props.Mass(), (c.X(), c.Y(), c.Z()), n


def read_step(path: str, verbose: bool = False) -> list[Part]:
    t0 = time.time()
    doc = TDocStd_Document(TCollection_ExtendedString("karakuri"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    if reader.ReadFile(path) != IFSelect_RetDone:
        raise RuntimeError(f"STEP を読めません: {path}")
    reader.Transfer(doc)
    stool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ctool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    if verbose:
        print(f"  読み込み {time.time() - t0:.1f} 秒")

    parts: list[Part] = []
    free = TDF_LabelSequence()
    stool.GetFreeShapes(free)

    def walk(label: TDF_Label, loc: TopLoc_Location, inherited: str):
        if stool.IsAssembly_s(label):
            comps = TDF_LabelSequence()
            stool.GetComponents_s(label, comps)
            for i in range(1, comps.Length() + 1):
                comp = comps.Value(i)
                ref = TDF_Label()
                stool.GetReferredShape_s(comp, ref)
                cloc = loc.Multiplied(stool.GetLocation_s(comp))
                walk(ref, cloc, _name(comp) or _name(ref) or inherited)
            return
        shape = stool.GetShape_s(label)
        if shape.IsNull():
            return
        name = _name(label) or inherited or f"part_{len(parts) + 1}"
        placed = shape.Moved(loc)
        parts.append(Part(name=name, shape=placed, color=_color(ctool, label, shape)))

    for i in range(1, free.Length() + 1):
        lab = free.Value(i)
        walk(lab, TopLoc_Location(), _name(lab))

    # 1 つの形の中に複数のソリッドがある場合（名前のない単一形状）は、そのまま 1 部品として扱う
    for p in parts:
        p.bbox, p.volume, p.centroid, p.n_solids = measure(p.shape)
    if verbose:
        print(f"  部品 {len(parts)} 個、合計 {time.time() - t0:.1f} 秒")
    return parts
