"""使い方:
  python -m karakuri 姿勢1=a.step 姿勢2=b.step ... -o report.html [--cache DIR] [--title 名前] [--min-volume 1.0]

同じ部品（同じ名前）で姿勢だけ違う STEP を 2 つ以上渡すと、関節・駆動・めり込みを調べた 1 枚の HTML を作る。
STEP が 1 つだけなら、めり込みだけを調べる（関節は推定できない）。
"""
from __future__ import annotations

import argparse
import os

from .report import run


def main(argv=None):
    ap = argparse.ArgumentParser(prog="karakuri", description="AI が作った STEP の機構とめり込みを、人が見て分かる形にする")
    ap.add_argument("steps", nargs="+", help="姿勢名=STEPファイル（姿勢名を省くとファイル名）")
    ap.add_argument("-o", "--out", default="karakuri_report.html")
    ap.add_argument("--cache", default=None, help="頂点のキャッシュ置き場（既定: 出力の隣の .karakuri_cache）")
    ap.add_argument("--title", default=None)
    ap.add_argument("--min-volume", type=float, default=1.0, help="めり込みとみなす体積（mm³）")
    a = ap.parse_args(argv)
    steps = []
    for s in a.steps:
        name, _, path = s.partition("=") if "=" in s else (os.path.splitext(os.path.basename(s))[0], "", s)
        steps.append((name, path))
    cache = a.cache or os.path.join(os.path.dirname(os.path.abspath(a.out)), ".karakuri_cache")
    run(steps, a.out, cache, min_volume=a.min_volume, title=a.title or os.path.splitext(os.path.basename(a.out))[0])


if __name__ == "__main__":
    main()
