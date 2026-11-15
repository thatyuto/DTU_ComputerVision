#!/usr/bin/env python3
"""
把 runs/ 下所有实验的 metrics.json 汇总成一张表，方便对比和写 report。

  python summarize.py                 # 默认看 test
  python summarize.py --split val
  python summarize.py --runs-dir runs --split test train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

NAMES = ["dice", "iou", "accuracy", "sensitivity", "specificity"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--split", nargs="+", default=["test"])
    args = p.parse_args()

    runs = sorted(d for d in Path(args.runs_dir).iterdir() if d.is_dir())
    missing = [d.name for d in runs if not (d / "metrics.json").exists()]

    for split in args.split:
        print(f"\n== {split} ==")
        print(f"{'run':<28}{'best epoch':>11}" + "".join(f"{n:>13}" for n in NAMES))
        for d in runs:
            f = d / "metrics.json"
            if not f.exists():
                continue
            m = json.loads(f.read_text()).get(split)
            if m is None:
                continue
            # 哪个 epoch 被存成 best.pt: 从 history.json 里找 val dice 最高的那一轮
            epoch = "-"
            h = d / "history.json"
            if h.exists():
                hist = json.loads(h.read_text())
                if hist:
                    epoch = str(max(hist, key=lambda e: e["val"]["dice"])["epoch"])
            print(f"{d.name:<28}{epoch:>11}" + "".join(f"{m[n]:>13.4f}" for n in NAMES))

    if missing:
        print("\n还没有 metrics.json (没跑完，或要手动运行 eval.py):")
        for name in missing:
            print(f"  python eval.py --ckpt {args.runs_dir}/{name}/best.pt")


if __name__ == "__main__":
    main()
