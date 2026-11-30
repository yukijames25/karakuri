"""姿勢違いの STEP 一式から、関節・めり込み・機構の点検をまとめ、1 枚の HTML（3D で回して見られる）を作る。"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict

import numpy as np

from .cache import load_vertices
from .clash import find_clashes
from .kinematics import analyze, register
from .load import read_step
from .mech import check, role
from .mesh import encode, tessellate

CATEGORY = {
    "moving": ("動く部品どうし", "関節で相対的に動く部品が重なっています。実物では組めないか、動かすとぶつかります"),
    "fixed": ("固定の部品どうし", "動かない部品どうしが重なっています。置き場所の間違いか、片方を削る・ずらす必要があります"),
    "same": ("同じまとまりの部品どうし", "一緒に動く部品どうしの重なりです。ねじ止め・はめ合いなど、組み立て方が CAD に描かれていません"),
    "through": ("穴のない貫通", "軸・ねじ・ピンが板や部品を通っていますが、穴がありません。実物では穴を開けます（CAD の省略）"),
}
ORDER = ["moving", "fixed", "same", "through"]


def slender(name, info):
    """名前が軸・ねじ・ピンの部品（形だけで決めると、細い柱やレールを誤って含めるため）。"""
    return role(name) == "shaft" or bool(re.search(r"(^|_)(ROD|PIN|SCREW|BOLT|SHAFT|AXLE|STUD)", name.upper()))


def classify(c, part_body, info):
    a, b = c.a, c.b
    ba, bb = part_body.get(a), part_body.get(b)
    if ba is None or bb is None or ba != bb:
        return "moving"           # 相対的に動く組は、軸でも「動く部品どうし」として扱う
    o = np.array(c.bbox[3:]) - np.array(c.bbox[:3])               # 共通部分の外形（x, y, z）
    for s in (a, b):
        if s in info and slender(s, info):
            r = np.array(info[s]["bbox"][3:]) - np.array(info[s]["bbox"][:3])
            e = np.sort(r)
            # 「貫通」は、棒の断面がまるごと相手の中にあるときだけ。
            # 断面の一部しか重ならない（棒が相手の側面にかすってめり込む）のは、置き場所のずれで、穴では直らない。
            # 断面は「棒の長い向き以外の 2 方向」で比べる（並べ替えて比べると、棒より薄い板の厚みを断面と取り違える）。
            cross = [i for i in range(3) if i != int(np.argmax(r))]
            whole_section = all(o[i] >= 0.8 * r[i] for i in cross)
            if whole_section and c.depth <= e[1] + 0.5:
                return "through"
    return "fixed" if ba == 0 else "same"


def _dedupe_meshes(names, verts):
    """同じ形の部品（同じモーターなど）を 1 つの形＋置き場所にまとめる。戻り値 name -> (代表名, 4x4)"""
    groups: dict = {}
    out = {}
    for n in names:
        v = verts[n]
        key = len(np.unique(np.round(v, 6), axis=0))
        hit = None
        for rep in groups.get(key, []):
            reg = register(verts[rep], v)
            if reg:
                m = np.eye(4)
                m[:3, :3], m[:3, 3] = reg[0], reg[1]
                hit = (rep, m)
                break
        if hit:
            out[n] = hit
        else:
            groups.setdefault(key, []).append(n)
            out[n] = (n, np.eye(4))
    return out


def run(steps: list[tuple[str, str]], out_html: str, cache_dir: str, min_volume=1.0, verbose=True, title="karakuri"):
    t0 = time.time()
    pose_names = [n for n, _ in steps]
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)

    # 1) 頂点（キャッシュ）→ 関節
    loaded = [load_vertices(p, cache_dir, verbose=verbose) for _, p in steps]
    pose_parts = [l[0] for l in loaded]
    infos = [l[1] for l in loaded]
    kin = analyze(pose_names, pose_parts)
    log(f"関節 {len(kin.joints)}、まとまり {len(kin.bodies)}、変形・付け替え {len(kin.deforms)}（{time.time() - t0:.0f} 秒）")
    deform_parts = {d.part for d in kin.deforms}

    # 2) 姿勢ごとに STEP を読み、めり込みと表示用の形
    meshes = {}            # 代表名 -> mesh
    instances = {}         # 部品名 -> {mesh, m}
    pose_only = []         # 変形・付け替えの部品: {pose, name, mesh}
    clash_by_pose = []
    body_parts = [n for n in pose_parts[0] if n in kin.part_body]
    dedup = _dedupe_meshes(body_parts, pose_parts[0])
    for pi, (pname, path) in enumerate(steps):
        parts = read_step(path, verbose=verbose)
        shapes = {p.name: p.shape for p in parts}
        if len(shapes) != len(parts):   # 同じ名前（キャッシュと同じ番号の付け方）
            seen = {}
            names = [p.name for p in parts]
            shapes = {}
            for p in parts:
                seen[p.name] = seen.get(p.name, 0) + 1
                shapes[f"{p.name}#{seen[p.name]}" if names.count(p.name) > 1 else p.name] = p.shape
        cl = find_clashes(list(shapes.items()), min_volume=min_volume, verbose=verbose)
        clash_by_pose.append(cl)
        if pi == 0:
            for n in body_parts:
                rep, m = dedup[n]
                if rep not in meshes:
                    meshes[rep] = encode(*tessellate(shapes[rep]))
                instances[n] = {"mesh": rep, "m": m.T.reshape(-1).round(5).tolist()}
        for n in deform_parts:
            if n in shapes:
                key = f"{n}@{pname}"
                meshes[key] = encode(*tessellate(shapes[n]))
                pose_only.append({"pose": pi, "name": n, "mesh": key})
        log(f"  {pname}: めり込み {len(cl)} 組（{time.time() - t0:.0f} 秒）")
        del parts, shapes

    # 3) めり込みをまとめる（同じ組は 1 行に、出た姿勢を並べる）
    info0 = infos[0]
    allinfo = {}
    for inf in infos:
        allinfo.update({k: v for k, v in inf.items() if k not in allinfo})
    merged = {}
    clash_meshes = []
    for pi, cl in enumerate(clash_by_pose):
        for c in cl:
            k = tuple(sorted((c.a, c.b)))
            e = merged.setdefault(k, {"a": k[0], "b": k[1], "poses": [], "volume": 0.0, "depth": 0.0,
                                      "category": classify(c, kin.part_body, allinfo), "center": c.center})
            e["poses"].append(pi)
            if c.volume > e["volume"]:
                e["volume"], e["depth"], e["center"] = round(c.volume, 1), round(c.depth, 2), [round(x, 1) for x in c.center]
            key = f"clash{len(clash_meshes)}"
            meshes[key] = encode(*tessellate(c.shape, deflection=0.2))
            clash_meshes.append({"pose": pi, "pair": list(k), "mesh": key})
    clashes = sorted(merged.values(), key=lambda e: (ORDER.index(e["category"]), -e["volume"]))

    # 4) 機構の点検
    reports = check(kin, info0, clash_by_pose[0], infos)

    data = {
        "title": title,
        "poses": pose_names,
        "parts": {n: {"color": (allinfo[n].get("color") or [0.7, 0.7, 0.7]), "role": role(n), "body": kin.part_body.get(n)} for n in allinfo},
        "instances": instances,
        "poseOnly": pose_only,
        "meshes": meshes,
        "bodies": [{"id": b.id, "parts": b.parts, "fixed": b.fixed} for b in kin.bodies],
        "joints": [asdict(j) for j in kin.joints],
        "deforms": [asdict(d) for d in kin.deforms],
        "reports": [{"joint": r.joint_index, "title": r.title, "summary": r.summary, "highlight": r.highlight,
                     "findings": [asdict(f) for f in r.findings]} for r in reports],
        "clashes": clashes,
        "clashMeshes": clash_meshes,
        "categories": {k: {"label": v[0], "desc": v[1]} for k, v in CATEGORY.items()},
        "order": ORDER,
    }
    tpl = open(os.path.join(os.path.dirname(__file__), "viewer.html"), encoding="utf-8").read()
    html = tpl.replace("__TITLE__", title).replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    open(out_html, "w", encoding="utf-8").write(html)
    summary = {
        "joints": len(kin.joints),
        "errors": sum(1 for r in reports for f in r.findings if f.level == "error"),
        "warns": sum(1 for r in reports for f in r.findings if f.level == "warn"),
        "clashes": {k: sum(1 for c in clashes if c["category"] == k) for k in ORDER},
        "deforms": len(kin.deforms),
        "seconds": round(time.time() - t0),
        "html_mb": round(os.path.getsize(out_html) / 1e6, 1),
    }
    log(json.dumps(summary, ensure_ascii=False))
    return data, summary
