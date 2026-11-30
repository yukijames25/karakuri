"""STEP の読み込みは遅い（100 MB 級で 1 本 40 秒以上）ので、部品の頂点を npz にためる。"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from .kinematics import vertices
from .load import read_step


VERSION = 3   # 頂点の取り方を変えたら上げる


def _key(path: str) -> str:
    st = os.stat(path)
    return hashlib.sha1(f"v{VERSION}|{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}".encode()).hexdigest()[:16]


def load_vertices(path: str, cache_dir: str, verbose=False):
    """{部品名: 頂点配列}, {部品名: 情報} を返す。キャッシュがあれば STEP を読まない。"""
    os.makedirs(cache_dir, exist_ok=True)
    k = _key(path)
    npz, meta = os.path.join(cache_dir, k + ".npz"), os.path.join(cache_dir, k + ".json")
    if os.path.exists(npz) and os.path.exists(meta):
        d = np.load(npz)
        info = json.load(open(meta, encoding="utf-8"))
        return {n: d[f"v{i}"] for i, n in enumerate(info["names"])}, info["parts"]
    parts = read_step(path, verbose=verbose)
    names = [p.name for p in parts]
    if len(set(names)) != len(names):  # 同じ名前の部品には番号を付ける
        seen = {}
        for p in parts:
            seen[p.name] = seen.get(p.name, 0) + 1
            if names.count(p.name) > 1:
                p.name = f"{p.name}#{seen[p.name]}"
        names = [p.name for p in parts]
    arrs = {f"v{i}": vertices(p.shape) for i, p in enumerate(parts)}
    np.savez_compressed(npz, **arrs)
    info = {"names": names, "parts": {p.name: {"color": p.color, "bbox": p.bbox, "volume": p.volume, "centroid": p.centroid, "n_solids": p.n_solids} for p in parts}}
    json.dump(info, open(meta, "w", encoding="utf-8"), ensure_ascii=False)
    return {n: arrs[f"v{i}"] for i, n in enumerate(names)}, info["parts"]
