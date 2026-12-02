#!/usr/bin/env python3
"""
任务 4.1-4: 给 train/val 的候选框贴标签，供 4.2 训练用。

  python label.py --proposals runs/proposals/ss_fast_500 --n 2000

每个候选框看它和所有真实框的最大 IoU:
  IoU >= 0.5        -> 1  坑洞
  IoU <  0.3        -> 0  背景
  0.3 <= IoU < 0.5  -> -1 模棱两可，训练时不用
train 里额外把真实框本身也加进去当正样本 (正样本很少)；val 不加，保持和实际检测时一样。
test 不贴标签: 4.3 才用它，而且是用 AP 评估。

输出 runs/labels/{train,val}.npz:
  stems [图片数], image_idx [M] (属于第几张图), boxes [M,4], labels [M], ious [M],
  gt_boxes [M,4] (最重合的真实框，没有真实框时为 0；以后想做 box regression 可以用)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from boxes import box_iou
from data import DATA_ROOT, find_files, load_splits, parse_xml


def assign_labels(boxes: np.ndarray, gt: np.ndarray, pos_iou: float, neg_iou: float):
    """返回 (labels [M], 最大 IoU [M], 最重合的真实框 [M,4])。"""
    if len(gt) == 0:  # 图里没有坑洞 -> 所有候选框都是背景
        return np.zeros(len(boxes), np.int64), np.zeros(len(boxes), np.float32), np.zeros_like(boxes)
    iou = box_iou(boxes, gt)          # [候选框, 坑洞]
    best = iou.max(axis=1)
    labels = np.full(len(boxes), -1, np.int64)
    labels[best >= pos_iou] = 1
    labels[best < neg_iou] = 0
    return labels, best, gt[iou.argmax(axis=1)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--proposals", type=Path, required=True)
    p.add_argument("--n", type=int, required=True, help="每张图用前 N 个候选框 (由 eval_proposals.py 决定)")
    p.add_argument("--pos-iou", type=float, default=0.5)
    p.add_argument("--neg-iou", type=float, default=0.3)
    p.add_argument("--out-dir", type=Path, default=Path("runs/labels"))
    args = p.parse_args()
    assert args.neg_iou <= args.pos_iou

    files = find_files(args.data_root)
    splits = load_splits(args.data_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        out = {k: [] for k in ("image_idx", "boxes", "labels", "ious", "gt_boxes")}
        for i, s in enumerate(splits[split]):
            gt, _ = parse_xml(files[s]["xml"])
            boxes = np.load(args.proposals / f"{s}.npy")[:args.n]
            if split == "train":
                boxes = np.concatenate([boxes, gt])
            labels, ious, gt_boxes = assign_labels(boxes, gt, args.pos_iou, args.neg_iou)
            for k, v in zip(out, (np.full(len(boxes), i), boxes, labels, ious, gt_boxes)):
                out[k].append(v)
        out = {k: np.concatenate(v) for k, v in out.items()}
        np.savez_compressed(args.out_dir / f"{split}.npz", stems=np.array(splits[split]), **out)

        n_pos, n_neg, n_ign = ((out["labels"] == v).sum() for v in (1, 0, -1))
        print(f"{split:5}: {len(splits[split])} 张图, 坑洞 {n_pos}, 背景 {n_neg}, 忽略 {n_ign}, "
              f"背景:坑洞 = {n_neg / max(n_pos, 1):.0f}:1")
    print("已保存到", args.out_dir)


if __name__ == "__main__":
    main()
