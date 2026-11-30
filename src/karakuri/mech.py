"""関節ごとに「何が動かし、何が案内しているか」を、部品の名前と位置から推定して点検する。

役割は名前から決める（MOTOR・GEAR・RACK・RAIL など）。役割が分からない部品は「構造」とみなす。
つながり（接触）は、外形の箱のすき間が TOUCH 以下、または干渉していること。

回転の関節:
  - 直結: 関節の軸がモーターの外形を通る（モーターの出力軸が関節の軸に乗っている可能性）
  - 歯車: 関節の軸に乗った歯車と、モーターにつながる歯車がかみ合っている
直進の関節:
  - 案内: 動く向きに長いレール・柱が、動く側か受ける側にあり、動く範囲を受けられる長さか
  - 駆動: モーター →（歯車）→ ラック のつながりが、動く側に届いているか
  - 倍速: 動く側のラックと、さらに下（祖先）のラックの両方に、親の上の歯車がかみ合っている
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

TOUCH = 1.0   # mm
MIN_OVERLAP = 20.0   # mm: 直進の案内に最低これだけ掛かっていてほしい（目安）

ROLE_PATTERNS = [
    ("motor", r"MOTOR|SERVO|AX-?12|XL-?\d|STEPPER|ACTUATOR"),
    ("gear", r"GEAR|PINION|SPUR|WORM"),
    ("rack", r"(?<!B)RACK"),
    ("screw", r"LEAD_?SCREW|BALL_?SCREW|SCREW_SHAFT|SPINDLE"),
    ("belt", r"BELT|PULLEY|TIMING"),
    ("rail", r"RAIL|LINEAR_?GUIDE|GUIDE_?RAIL|SLIDE_?WAY|COLUMN|TRACK"),
    ("bearing", r"BEARING|BUSH|PILLOW|HINGE"),
    ("shaft", r"SHAFT|AXLE|(^|_)PIN(_|$)"),
]
DRIVE_ROLES = {"gear", "rack", "screw", "belt", "shaft"}


def role(name: str) -> str:
    n = name.upper()
    for r, pat in ROLE_PATTERNS:
        if re.search(pat, n):
            return r
    return "structure"


def gap(b1, b2) -> float:
    """外形の箱どうしのすき間（重なっていれば 0）。"""
    d = 0.0
    for k in range(3):
        lo = max(b1[k], b2[k])
        hi = min(b1[k + 3], b2[k + 3])
        if lo > hi:
            d = max(d, lo - hi)
    return d


def line_hits_box(p, a, box, margin=1.0) -> bool:
    """直線 p + s a が箱（余白つき）を通るか。"""
    lo = np.array(box[:3]) - margin
    hi = np.array(box[3:]) + margin
    tmin, tmax = -1e9, 1e9
    for k in range(3):
        if abs(a[k]) < 1e-9:
            if p[k] < lo[k] or p[k] > hi[k]:
                return False
        else:
            t1, t2 = (lo[k] - p[k]) / a[k], (hi[k] - p[k]) / a[k]
            tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    return tmin <= tmax


def along(box, axis) -> float:
    """箱の、axis 方向の長さ（軸がほぼ座標軸のときに正確）。"""
    e = np.array(box[3:]) - np.array(box[:3])
    return float(abs(e @ np.abs(np.array(axis))))


def runs_along(box, axis) -> bool:
    """箱が動く向きにも広がっているか（その向きの長さが最大の辺の半分以上）。"""
    e = np.array(box[3:]) - np.array(box[:3])
    return along(box, axis) >= 0.5 * float(e.max())


def long_along(box, axis, ratio=2.0) -> bool:
    e = np.array(box[3:]) - np.array(box[:3])
    a = np.abs(np.array(axis))
    k = int(np.argmax(a))
    others = [e[i] for i in range(3) if i != k]
    return e[k] >= ratio * max(others) if a[k] > 0.95 else False


@dataclass
class Finding:
    level: str          # "ok" | "warn" | "error"
    text: str
    parts: list[str] = field(default_factory=list)


@dataclass
class JointReport:
    joint_index: int
    title: str
    summary: str
    findings: list[Finding]
    highlight: list[str]       # 説明で光らせる部品


def _names(bodies, ids):
    out = []
    for i in ids:
        out += bodies[i].parts
    return out


def check(kin, info: dict, clashes_pose0: list, pose_infos=None) -> list[JointReport]:
    """kin: kinematics.Kinematics, info: 部品名→{bbox,...}（基準の姿勢）。
    pose_infos（姿勢ごとの info）を渡すと、接しているかを全部の姿勢で調べる。"""
    pb = [{n: v["bbox"] for n, v in pi.items()} for pi in pose_infos] if pose_infos else [{n: v["bbox"] for n, v in info.items()}]
    pnames = kin.pose_names if pose_infos else [kin.pose_names[0]]
    bodies = {b.id: b for b in kin.bodies}
    parent_of = {j.child: j.parent for j in kin.joints}

    def ancestors(bid):
        out = []
        while bid in parent_of:
            bid = parent_of[bid]
            out.append(bid)
        return out

    clash_pairs = {(c.a, c.b) for c in clashes_pose0} | {(c.b, c.a) for c in clashes_pose0}

    def touch_poses(a, b):
        """a と b が接している姿勢の名前の一覧。"""
        out = []
        for name, d in zip(pnames, pb):
            if a in d and b in d and gap(d[a], d[b]) <= TOUCH:
                out.append(name)
        return out

    def touch(a, b):
        return (a, b) in clash_pairs or bool(touch_poses(a, b))

    def mingap(a, b):
        return min(gap(d[a], d[b]) for d in pb if a in d and b in d)

    reports = []
    for idx, j in enumerate(kin.joints):
        P, C = bodies[j.parent], bodies[j.child]
        pc = P.parts + C.parts
        motors = [n for n in pc if role(n) == "motor"]
        f: list[Finding] = []
        hl: list[str] = []
        axis = np.array(j.axis)
        rng = (max(j.values) - min(j.values)) if j.values else 0.0
        kinds = []
        if j.kind in ("revolute", "cylindrical"):
            kinds.append("rot")
        if j.kind == "prismatic":
            kinds.append("lin")
        if j.kind == "cylindrical":
            kinds.append("lin_cyl")

        if "rot" in kinds:
            p = np.array(j.point)
            direct = [m for m in motors if line_hits_box(p, axis, info[m]["bbox"])]
            gears_on_axis = [n for n in pc if role(n) == "gear" and line_hits_box(p, axis, info[n]["bbox"], margin=0.5)]
            if direct:
                f.append(Finding("ok", f"回転: 関節の軸が {'・'.join(direct)} を通ります（モーター直結と考えられます）。モーターの出力軸が本当にこの軸に乗っているかは、モーターの向きで確かめてください", direct))
                hl += direct
            elif gears_on_axis:
                chain = []
                for g in gears_on_axis:
                    for g2 in [n for n in info if role(n) == "gear" and n != g and touch(g, n)]:
                        ms = [m for m in info if role(m) == "motor" and (line_hits_box(np.array(info[g2]["centroid"]), axis, info[m]["bbox"]) or touch(g2, m))]
                        if ms:
                            chain = [ms[0], g2, g]
                            break
                if chain:
                    f.append(Finding("ok", f"回転: {chain[0]} → {chain[1]} → {chain[2]}（関節の軸の歯車）で回します", chain))
                    hl += chain
                else:
                    f.append(Finding("error", f"回転: 関節の軸に歯車 {'・'.join(gears_on_axis)} はありますが、モーターにつながる相手の歯車が見つかりません", gears_on_axis))
                    hl += gears_on_axis
            else:
                f.append(Finding("error", f"回転: 関節の軸の上にモーターも歯車もありません。何がこの関節を回すのか、CAD からは分かりません（±{rng/2:.0f}° 動いています）"))
            sup = [n for n in pc if role(n) in ("bearing", "shaft") and line_hits_box(np.array(j.point), axis, info[n]["bbox"], margin=0.5)]
            if sup:
                f.append(Finding("ok", f"回転の支え: {'・'.join(sup)}", sup))
                hl += sup

        if "lin" in kinds or "lin_cyl" in kinds:
            lin_vals = j.slide if "lin_cyl" in kinds else j.values
            stroke = (max(lin_vals) - min(lin_vals)) if lin_vals else 0.0
            # 案内
            guides = [n for n in pc if role(n) == "rail" and long_along(info[n]["bbox"], axis, 1.5)]
            if guides:
                lens = {g: along(info[g]["bbox"], axis) for g in guides}
                movlen = max(along(info[n]["bbox"], axis) for n in C.parts if role(n) != "rail") if [n for n in C.parts if role(n) != "rail"] else 0
                # 動いた後も MIN_OVERLAP mm は案内に掛かっていてほしい（karakuri の決めた目安）
                short = [g for g, L in lens.items() if L < stroke + MIN_OVERLAP]
                f.append(Finding("warn" if short else "ok",
                                 f"案内: {'・'.join(guides)}（長さ {', '.join(f'{v:.0f}' for v in lens.values())} mm、動く範囲 {stroke:.0f} mm）"
                                 + (f"。動く範囲より案内が短い（または掛かりが {MIN_OVERLAP:.0f} mm 未満）ので、伸びきった所で抜けるか、ぐらつきます" if short else ""), guides))
                hl += guides
            else:
                f.append(Finding("error", f"案内: 動く向き（{_dir(axis)}）に沿ったレール・柱が見つかりません。{stroke:.0f} mm 動く部品を何が支えて、まっすぐ動かしているのか分かりません"))
            # 駆動
            racks_c = [n for n in C.parts if role(n) in ("rack", "screw", "belt") and runs_along(info[n]["bbox"], axis)]
            racks_p = [n for n in P.parts if role(n) in ("rack", "screw", "belt") and runs_along(info[n]["bbox"], axis)]
            gears_p = [n for n in P.parts if role(n) == "gear"]
            anc_racks = [n for a in ancestors(P.id) for n in bodies[a].parts if role(n) == "rack" and runs_along(info[n]["bbox"], axis)]
            # 倍速: 親の歯車が、祖先のラックとこの部品のラックの両方にかみ合う（はずの）形
            cands = [(g, rc, ra) for g in gears_p for rc in racks_c for ra in anc_racks if touch(g, ra)]
            if cands:
                g, rc, ra = cands[0]
                on = touch_poses(g, rc)
                if len(on) == len(pnames):
                    f.append(Finding("ok", f"駆動（倍速）: 親の上の歯車 {g} が、下の固定ラック {ra} と、この部品のラック {rc} の両方にかみ合っています。親が x 動くと、この部品は 2x 動きます", [g, rc, ra]))
                else:
                    off = [n for n in pnames if n not in on]
                    f.append(Finding("error", f"駆動（倍速のはず）: 歯車 {g} は固定ラック {ra} にかみ合っていますが、この部品のラック {rc} には"
                                     + (f"「{'・'.join(off)}」の姿勢で届いていません" if on else f"どの姿勢でも届いていません（一番近くて {mingap(g, rc):.1f} mm 離れています）")
                                     + "。歯車とラックが重なる長さ・高さにしないと、この部品は送られません", [g, rc, ra]))
                hl += [g, rc, ra]
            else:
                drive_parts = racks_c + racks_p
                if not drive_parts:
                    lm = likely_motors(motors, C.parts)
                    f.append(Finding("error", "駆動: ラック・ねじ・ベルトがありません。"
                                     + (f"{'・'.join(lm)} はありますが、" if lm else "")
                                     + "モーターの回転をこの直進に変える部品が CAD にありません", lm))
                    hl += lm
                else:
                    # モーター → 歯車 → ラック のつながりを、全部品から探す
                    found = None
                    for rk in drive_parts:
                        for g in [n for n in info if role(n) == "gear" and touch(n, rk)]:
                            for m in [n for n in motors if touch(n, g)]:
                                found = [m, g, rk]
                                break
                            if found:
                                break
                        if not found:
                            for m in [n for n in motors if touch(n, rk)]:
                                found = [m, rk]
                                break
                        if found:
                            break
                    if found and len(found) == 3:
                        f.append(Finding("ok", f"駆動: {found[0]} → 歯車 {found[1]} → {found[2]}", found))
                        hl += found
                    elif found:
                        f.append(Finding("warn", f"駆動: {found[0]} は {found[1]} に接していますが、間の歯車（ピニオン）がありません。モーターの回転がどうラックに伝わるのか分かりません", found))
                        hl += found
                    else:
                        ms = sorted((mingap(m, rk), m, rk) for m in motors for rk in drive_parts)
                        near = ms[0] if ms else None
                        f.append(Finding("error", f"駆動: {'・'.join(drive_parts)} はありますが、それを回す歯車・モーターにつながっていません"
                                         + (f"。一番近いモーターは {near[1]} で、{near[2]} から {near[0]:.1f} mm 離れています（間に板などがあるなら、それを通る軸と歯車が要ります）" if near else ""),
                                         drive_parts + ([near[1]] if near else [])))
                        hl += drive_parts + ([near[1]] if near else [])

        title = _title(j, P, C, info)
        summary = _summary(j, kin.pose_names)
        reports.append(JointReport(idx, title, summary, f, list(dict.fromkeys(hl))))
    return reports


GENERIC = {"MOTOR", "ON", "UNDER", "OF", "THE", "FIXED", "PLATE", "WITH", "L", "R", "LEFT", "RIGHT", "MOUNT", "BRACKET"}


def _tokens(name):
    return {t for t in re.split(r"[_\W\d]+", name.upper()) if len(t) > 1 and t not in GENERIC}


def likely_motors(motors, child_parts):
    """動く部品と名前の語を一番多く共有するモーター（例: LIFT_STAGE には LIFT_MOTOR）。"""
    names = [n for n in child_parts if role(n) != "motor"]
    ct = set().union(*[_tokens(n) for n in names]) if names else set()
    scored = sorted(((len(_tokens(m) & ct), m) for m in motors), reverse=True)
    if scored and scored[0][0] > 0:
        return [m for sc, m in scored if sc == scored[0][0]]
    return motors


def _dir(axis):
    a = np.abs(np.array(axis))
    k = int(np.argmax(a))
    return ("X", "Y", "Z")[k] + "方向" if a[k] > 0.95 else "斜め"


def _short(b, info=None):
    """まとまりの呼び名: モーター以外で一番大きい部品の名前（固定のまとまりは「車体（固定）」）。"""
    names = b.parts
    if getattr(b, "fixed", False):
        return f"固定の部品 {len(names)} 点"
    cand = [n for n in names if role(n) != "motor"] or names
    if info:
        cand.sort(key=lambda n: -float(info.get(n, {}).get("volume", 0) or 0))
    return cand[0] + (f" ほか {len(names) - 1} 点" if len(names) > 1 else "")


def _common_prefix(names):
    if not names:
        return ""
    s = min(names)
    e = max(names)
    i = 0
    while i < len(s) and i < len(e) and s[i] == e[i]:
        i += 1
    return s[:i]


def _title(j, P, C, info=None):
    kind = {"revolute": "回転", "prismatic": "直進", "cylindrical": "回転＋直進", "complex": "不明な動き"}[j.kind]
    return f"{kind}: {_short(C, info)}（親: {_short(P, info)}）"


def _summary(j, pose_names):
    if j.kind == "prismatic":
        vals = " / ".join(f"{n} {v:+.1f}" for n, v in zip(pose_names, j.values))
        return f"{_dir(j.axis)}にまっすぐ動きます（mm）: {vals}"
    if j.kind == "revolute":
        vals = " / ".join(f"{n} {v:+.1f}°" for n, v in zip(pose_names, j.values))
        return f"{_dir(j.axis)}の軸まわりに回ります: {vals}"
    if j.kind == "cylindrical":
        vals = " / ".join(f"{n} {v:+.1f}°・{s:+.1f} mm" for n, v, s in zip(pose_names, j.values, j.slide))
        return f"{_dir(j.axis)}の軸まわりに回り、同じ向きに上下します（関節 2 つ分）: {vals}"
    return j.note
