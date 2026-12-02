#!/usr/bin/env python3
"""
任务 4.1-3: 在训练集上评估候选框，画 recall 曲线，决定每张图用多少个候选框 (N)。

  python eval_proposals.py --proposals runs/proposals/ss_fast_500
  python eval_proposals.py --proposals runs/proposals/ss_fast_500 runs/proposals/ss_quality_500   # 对比

Recall@N: 只取每张图的前 N 个候选框时，有多少坑洞至少被一个框覆盖 (IoU >= 阈值)
MABO@N:   每个坑洞取最重合的那个框的 IoU，再对所有坑洞求平均 (这里只有一个类别)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from boxes import box_iou
from data import DATA_ROOT, find_files, load_splits, parse_xml

N_VALUES = [10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 10000]


def best_iou_per_gt(prop_dir: Path, stems: list[str], files: dict, n_values: list[int]) -> np.ndarray:
    """返回 [坑洞总数, len(n_values)]: 每个坑洞在前 N 个候选框里能得到的最大 IoU。"""
    rows = []
    for s in stems:
        gt, _ = parse_xml(files[s]["xml"])
        if len(gt) == 0:
            continue
        props = np.load(prop_dir / f"{s}.npy")
        if len(props) == 0:
            rows.append(np.zeros((len(gt), len(n_values))))
            continue
        iou = box_iou(gt, props)                          # [坑洞, 候选框]
        running = np.maximum.accumulate(iou, axis=1)      # 第 k 列 = 前 k+1 个框里的最大 IoU
        rows.append(running[:, [min(n, len(props)) - 1 for n in n_values]])
    return np.concatenate(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--proposals", type=Path, nargs="+", required=True)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--frac", type=float, default=0.95, help="建议的 N: recall 第一次达到最高值的这个比例")
    p.add_argument("--out-dir", type=Path, default=Path("runs/eval_proposals"))
    args = p.parse_args()

    files = find_files(args.data_root)
    stems = load_splits(args.data_root)["train"]  # 选 N 只看 train，不看 test
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_r, ax_m) = plt.subplots(1, 2, figsize=(10, 3.8))
    results = {}
    for d in args.proposals:
        best = best_iou_per_gt(d, stems, files, N_VALUES)
        recall, mabo = (best >= args.iou).mean(0), best.mean(0)
        avg = np.mean([len(np.load(d / f"{s}.npy", mmap_mode="r")) for s in stems])
        suggested = N_VALUES[int(np.argmax(recall >= args.frac * recall[-1]))]

        print(f"\n== {d.name}: {len(stems)} 张 train 图, {len(best)} 个坑洞, 平均每张 {avg:.0f} 个候选框")
        print(f"{'N':>6} {'recall@' + str(args.iou):>11} {'MABO':>7}")
        for n, r, m in zip(N_VALUES, recall, mabo):
            print(f"{n:6d} {r:11.3f} {m:7.3f}")
        print(f"最高 recall {recall[-1]:.3f}；达到它的 {args.frac:.0%} 需要 N = {suggested} (建议值，最后结合曲线自己决定)")

        results[d.name] = {"n": N_VALUES, "recall": recall.tolist(), "mabo": mabo.tolist(),
                           "iou": args.iou, "avg_proposals": float(avg), "suggested_n": suggested}
        ax_r.plot(N_VALUES, recall, marker="o", ms=3, label=d.name)
        ax_m.plot(N_VALUES, mabo, marker="o", ms=3, label=d.name)

    for ax, ylabel in ((ax_r, f"Recall @ IoU {args.iou}"), (ax_m, "MABO")):
        ax.set(xscale="log", xlabel="Proposals per image (N)", ylabel=ylabel, ylim=(0, 1))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out_dir / "recall_curve.png", dpi=200)
    (args.out_dir / "recall.json").write_text(json.dumps(results, indent=2))
    print("\n已保存", args.out_dir / "recall_curve.png", "和 recall.json")


if __name__ == "__main__":
    main()
