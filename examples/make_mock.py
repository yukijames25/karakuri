"""公開用のモックデータ：架空の「小さな台車アーム」を 3 つの姿勢で STEP にする。

正しい機構とわざと入れた不具合が混ざっていて、karakuri の見本とテストに使う（実在の設計とは無関係）。

正しいところ
  - 台車: 2 本のレールの上を X 方向に動く。台車のモーター → ピニオン → 固定ラック で送る
  - 肩: モーターが関節の軸の上にある（直結）
わざと入れた不具合
  - リフト: 柱（案内）とモーターはあるが、ねじ・ラック・ベルトがない（何が持ち上げるか分からない）
  - 蛇腹カバー: 姿勢によって長さが変わる（実物は伸びない）
  - ひじ: 関節の軸の上にモーターも歯車もない（モーターがずれた所にある）
  - 下のモーターが底板に 5 mm めり込む（固定どうし）
  - M4 の棒が底板を通るが穴がない（穴のない貫通）
  - 台車のブラケットが台車の板に 2 mm 重なる（同じまとまり）
  - ケーブルの柱が、姿勢「しまう」で前腕に、「運ぶ」で台車とそのモーターに当たる（動く部品どうし）
  - 台車のブラケットが右のレールに 2 mm かかったまま動く（動く部品どうし）

使い方: python examples/make_mock.py  → examples/mock/{しまう,運ぶ,伸ばす}.step
"""
from __future__ import annotations

import math
import os

from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool

GRAY, DARK, BLUE, YELLOW, ORANGE, GREEN, RED = (.7, .72, .75), (.3, .32, .36), (.35, .6, .9), (.95, .78, .2), (.95, .55, .2), (.4, .75, .45), (.85, .3, .3)


def box(x0, y0, z0, x1, y1, z1):
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()


def cyl_y(cx, cz, r, y0, y1):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(cx, y0, cz), gp_Dir(0, 1, 0)), r, y1 - y0).Shape()


def cyl_z(cx, cy, r, z0, z1):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(cx, cy, z0), gp_Dir(0, 0, 1)), r, z1 - z0).Shape()


def moved(shape, dx=0, dy=0, dz=0):
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(dx, dy, dz))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def rotated_y(shape, px, pz, deg):
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(px, 0, pz), gp_Dir(0, 1, 0)), math.radians(deg))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


POSES = {
    # 台車の X、リフトの Z、肩の角度、ひじの角度
    "しまう": dict(car=0, lift=0, sh=0, el=0),
    "運ぶ": dict(car=60, lift=30, sh=-30, el=30),
    "伸ばす": dict(car=-50, lift=60, sh=20, el=70),
}


def parts_for(p):
    car, lift, sh, el = p["car"], p["lift"], p["sh"], p["el"]
    out = []
    add = lambda n, s, c: out.append((n, s, c))
    # 固定
    add("PLATE_BASE", box(-150, -100, 0, 150, 100, 10), GRAY)
    add("SLIDE_RAIL_L", box(-140, 60, 10, 140, 70, 40), DARK)
    add("SLIDE_RAIL_R", box(-140, -70, 10, 140, -60, 40), DARK)
    add("SLIDE_FIXED_RACK", box(-140, 20, 10, 140, 30, 18), YELLOW)
    add("BASE_MOTOR_under_plate", box(60, -40, -30, 100, 0, 5), BLUE)          # 底板に 5 mm めり込む
    add("ROD_M4_corner", cyl_z(-130, -90, 2, -5, 30), GRAY)                     # 穴なしで底板を通る
    add("CABLE_GUIDE_POST", box(95, 32, 10, 105, 45, 230), DARK)               # しまうで前腕、運ぶで台車が当たる
    # 台車（X に car 動く）
    car_parts = [
        ("SLIDE_CARRIAGE", box(-40, -75, 40, 40, 75, 50), ORANGE),
        ("CARRIAGE_PINION_GEAR", cyl_y(0, 28, 10, 20, 30), YELLOW),
        ("CARRIAGE_MOTOR", box(10, 15, 20, 40, 45, 40), BLUE),
        ("CARRIAGE_BRACKET", box(-40, -75, 38, -30, -65, 60), ORANGE),         # 台車の板に 2 mm 重なる
        ("LIFT_COLUMN_FIXED", box(-35, -5, 50, -25, 5, 150), DARK),
        ("LIFT_MOTOR", box(-60, -15, 50, -35, 15, 80), BLUE),                    # ねじ・ラックがない
    ]
    for n, s, c in car_parts:
        add(n, moved(s, car), c)
    # リフト（さらに Z に lift）
    stage = [
        ("LIFT_COLUMN_STAGE", box(-25, -4, 60, -17, 4, 160), GREEN),
        ("ARM_SHOULDER_MOTOR", box(-30, -20, 160, 0, 20, 190), BLUE),
    ]
    for n, s, c in stage:
        add(n, moved(s, car, 0, lift), c)
    add("LIFT_BELLOWS_cover", moved(box(-55, -8, 80, -45, 8, 110 + lift), car), RED)  # 長さが変わる
    # 肩（Y 軸、点 (-15, 175) まわり）→ 上腕
    ax_x, ax_z = -15 + car, 175 + lift
    upper = [
        ("ARM_UPPER_LINK", box(-15, 22, 170, 105, 30, 180), ORANGE),
        ("ARM_ELBOW_MOTOR_offset", box(40, 22, 180, 70, 30, 195), BLUE),        # ひじの軸（x=100）に乗っていない
    ]
    fore = [("ARM_FORE_LINK", box(100, 32, 170, 180, 40, 180), ORANGE)]
    for n, s, c in upper:
        s = moved(s, car, 0, lift)
        add(n, rotated_y(s, ax_x, ax_z, sh), c)
    for n, s, c in fore:
        s = moved(s, car, 0, lift)
        s = rotated_y(s, 100 + car, 175 + lift, el)
        add(n, rotated_y(s, ax_x, ax_z, sh), c)
    return out


def write_step(parts, path):
    doc = TDocStd_Document(TCollection_ExtendedString("mock"))
    stool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ctool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    for name, shape, col in parts:
        lab = stool.AddShape(shape, False)
        TDataStd_Name.Set_s(lab, TCollection_ExtendedString(name))
        ctool.SetColor(lab, Quantity_Color(col[0], col[1], col[2], Quantity_TOC_RGB), XCAFDoc_ColorType.XCAFDoc_ColorSurf)
    w = STEPCAFControl_Writer()
    w.SetNameMode(True)
    w.SetColorMode(True)
    w.Transfer(doc, STEPControl_AsIs)
    w.Write(path)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mock")
    os.makedirs(out, exist_ok=True)
    for pose, p in POSES.items():
        write_step(parts_for(p), os.path.join(out, f"{pose}.step"))
        print("wrote", pose)
