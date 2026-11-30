"""python tests/run.py — モック（examples/make_mock.py）に入れた正解と不具合を、karakuri が見つけるか。

期待値は make_mock.py の設計（どこを正しく作り、どこにわざと不具合を入れたか）から決めてある。
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))

from karakuri.kinematics import axis_angle, kabsch, register, rodrigues  # noqa: E402
from karakuri.mech import gap, line_hits_box, role  # noqa: E402
from karakuri.report import classify, run  # noqa: E402
from types import SimpleNamespace  # noqa: E402

passed = failed = 0


def t(name, got, want):
    global passed, failed
    ok = got == want
    passed += ok
    failed += not ok
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"\n     got  {got!r}\n     want {want!r}"))


# --- 小さな部品 ---
t("01 役割: MOTOR / GEAR / RACK / RAIL / 構造", [role("LIFT_MOTOR"), role("CARRIAGE_PINION_GEAR"), role("SLIDE_FIXED_RACK"), role("SLIDE_RAIL_L"), role("SLIDE_CARRIAGE")],
  ["motor", "gear", "rack", "rail", "structure"])
t("02 BRACKET の中の RACK はラックではない", role("ARM_BRACKET_1"), "structure")
t("03 外形のすき間", [gap((0, 0, 0, 1, 1, 1), (3, 0, 0, 4, 1, 1)), gap((0, 0, 0, 2, 2, 2), (1, 1, 1, 3, 3, 3))], [2, 0.0])
t("04 直線が箱を通る", [line_hits_box(np.array([5, -50, 5.0]), np.array([0, 1, 0.0]), (0, 0, 0, 10, 10, 10)),
                    line_hits_box(np.array([50, -50, 5.0]), np.array([0, 1, 0.0]), (0, 0, 0, 10, 10, 10))], [True, False])
rng = np.random.default_rng(1)
a = rng.normal(size=(30, 3)) * 20
r = rodrigues(np.array([0, 0, 1.0]), 37)
b = a @ r.T + np.array([5, -3, 2])
t("05 Kabsch で 37° の回転を戻せる", round(axis_angle(kabsch(a, b)[0])[1], 3), 37.0)
t("06 点の並びが違っても重ねられる（ICP）", register(a, b[::-1].copy()) is not None, True)
t("07 形が違えば重ならない", register(a, b * 1.1), None)

# 貫通かどうか：棒（4×4×60 mm）の断面がまるごと相手の中にあるときだけ「貫通」
_rod = {"ROD_M4_X": {"bbox": (0, 0, 0, 4, 4, 60)}, "BOARD_CASE": {"bbox": (0, 0, 0, 90, 60, 30)}}
_c = lambda bb: SimpleNamespace(a="BOARD_CASE", b="ROD_M4_X", bbox=bb, depth=min(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]))
t("07b 板を突き抜ける棒は貫通、側面にかすってめり込む棒は固定どうし",
  [classify(_c((0, 0, 10, 4, 4, 15)), {"BOARD_CASE": 0, "ROD_M4_X": 0}, _rod),
   classify(_c((0, 0, 10, 2, 4, 35)), {"BOARD_CASE": 0, "ROD_M4_X": 0}, _rod)],
  ["through", "fixed"])
_shaft = {"SHAFT_Z": {"bbox": (0, 0, 0, 8, 8, 60)}, "DISC": {"bbox": (-30, -30, 10, 38, 38, 13)}}
t("07c 棒より薄い板（φ8 の軸が 3 mm の円盤を貫く）も貫通",
  classify(SimpleNamespace(a="DISC", b="SHAFT_Z", bbox=(0, 0, 10, 8, 8, 13), depth=3.0), {"DISC": 0, "SHAFT_Z": 0}, _shaft), "through")

# --- モック一式 ---
mock = os.path.join(HERE, "..", "examples", "mock")
if not os.path.exists(os.path.join(mock, "伸ばす.step")):
    import make_mock
    os.makedirs(mock, exist_ok=True)
    for pose, p in make_mock.POSES.items():
        make_mock.write_step(make_mock.parts_for(p), os.path.join(mock, f"{pose}.step"))

with tempfile.TemporaryDirectory() as tmp:
    d, s = run([(n, os.path.join(mock, f"{n}.step")) for n in ("しまう", "運ぶ", "伸ばす")], os.path.join(tmp, "r.html"), os.path.join(tmp, "cache"), verbose=False)
    html = open(os.path.join(tmp, "r.html"), encoding="utf-8").read()

J = d["joints"]
t("08 関節は 4 つ", len(J), 4)
t("09 関節の種類（台車・リフト・肩・ひじ）", [j["kind"] for j in J], ["prismatic", "prismatic", "revolute", "revolute"])
t("10 台車は X に 0 / 60 / -50 mm", (J[0]["axis"], J[0]["values"]), ([1.0, 0.0, 0.0], [0.0, 60.0, -50.0]))
t("11 リフトは Z に 0 / 30 / 60 mm", (J[1]["axis"], J[1]["values"]), ([0.0, 0.0, 1.0], [0.0, 30.0, 60.0]))
t("12 肩は Y 軸まわり 0 / -30 / 20°", [round(v) for v in J[2]["values"]], [0, -30, 20])
t("13 ひじは Y 軸まわり 0 / 30 / 70°", [round(v) for v in J[3]["values"]], [0, 30, 70])
t("14 肩の軸の位置（x = -15、z = 175）", [round(J[2]["point"][0]), round(J[2]["point"][2])], [-15, 175])

R = {r["title"].split("（")[0]: r for r in d["reports"]}
lv = lambda key: [f["level"] for f in R[key]["findings"]]
t("15 台車: 案内も駆動も OK", lv("直進: SLIDE_CARRIAGE ほか 5 点"), ["ok", "ok"])
t("16 台車の駆動は モーター → ピニオン → 固定ラック", R["直進: SLIDE_CARRIAGE ほか 5 点"]["findings"][1]["parts"], ["CARRIAGE_MOTOR", "CARRIAGE_PINION_GEAR", "SLIDE_FIXED_RACK"])
t("17 リフト: 案内は OK、駆動がない", lv("直進: LIFT_COLUMN_STAGE ほか 1 点"), ["ok", "error"])
t("18 リフトの指摘で名前が出るのは LIFT_MOTOR", R["直進: LIFT_COLUMN_STAGE ほか 1 点"]["findings"][1]["parts"], ["LIFT_MOTOR"])
t("19 肩: モーター直結", lv("回転: ARM_UPPER_LINK ほか 1 点"), ["ok"])
t("20 ひじ: 軸の上にモーターも歯車もない", lv("回転: ARM_FORE_LINK"), ["error"])

C = {(c["category"], c["a"], c["b"]) for c in d["clashes"]}
t("21 固定どうし: 下のモーターが底板に", ("fixed", "BASE_MOTOR_under_plate", "PLATE_BASE") in C, True)
t("22 その体積は 40×40×5 = 8000 mm³", [c["volume"] for c in d["clashes"] if c["a"] == "BASE_MOTOR_under_plate"], [8000.0])
t("23 穴のない貫通: M4 の棒と底板", ("through", "PLATE_BASE", "ROD_M4_corner") in C, True)
t("24 同じまとまり: ブラケットと台車の板", ("same", "CARRIAGE_BRACKET", "SLIDE_CARRIAGE") in C, True)
t("25 動く部品どうし: 前腕とケーブルの柱", ("moving", "ARM_FORE_LINK", "CABLE_GUIDE_POST") in C, True)
t("26 ピニオンとラックは接しているだけ（めり込みではない）", any("PINION" in c["a"] + c["b"] for c in d["clashes"]), False)
t("27 並び順: 動く部品どうしが先頭", d["clashes"][0]["category"], "moving")
t("28 長さが変わる部品: 蛇腹カバー", [(x["part"], x["kind"]) for x in d["deforms"]], [("LIFT_BELLOWS_cover", "stretched")])
t("29 HTML にデータが入り、外部に送るのは three.js の読み込みだけ", ("/*__DATA__*/null" not in html, "LIFT_BELLOWS_cover" in html, "fetch(" in html), (True, True, False))

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
