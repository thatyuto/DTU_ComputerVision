#!/usr/bin/env python3
"""
任务 4.1-2: 用 Selective Search 给所有图片 (train/val/test) 提取候选框，每张图存一个 .npy。

需要 opencv-contrib-python (普通的 opencv-python 没有 ximgproc)。只用 CPU，很慢，所以:
  - 先把图缩小 (长边 = --size)，框再换算回原图坐标
  - 多进程并行 (--workers)
  - 已经算过的图会跳过，中断后重新运行就能接着算

  python proposals.py --limit 4 --workers 1            # 先试 4 张，看速度
  python proposals.py --mode fast --workers 8          # 正式跑 -> runs/proposals/ss_fast_500/
"""

from __future__ import annotations

import argparse
import os
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from data import DATA_ROOT, find_files, load_splits


def selective_search(image: np.ndarray, size: int, mode: str) -> np.ndarray:
    """image: BGR [H,W,3] -> 候选框 [M,4] (x1,y1,x2,y2)，原图坐标，保持 Selective Search 给出的顺序。"""
    h, w = image.shape[:2]
    scale = min(1.0, size / max(h, w))  # 只缩小，不放大
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(small)
    if mode == "fast":
        ss.switchToSelectiveSearchFast()
    else:
        ss.switchToSelectiveSearchQuality()  # 框更多、recall 更高，但慢很多
    rects = np.asarray(ss.process(), dtype=np.float32).reshape(-1, 4)  # (x, y, w, h)

    boxes = rects.copy()
    boxes[:, 2:] += boxes[:, :2]                           # (x,y,w,h) -> (x1,y1,x2,y2)
    boxes[:, [0, 2]] *= w / small.shape[1]                 # 换算回原图坐标
    boxes[:, [1, 3]] *= h / small.shape[0]
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[keep]


def process_one(job: tuple[str, Path], out_dir: Path, size: int, mode: str) -> int:
    stem, image_path = job
    cv2.setNumThreads(1)  # 已经开了多进程，每个进程只用 1 个线程，避免互相抢 CPU
    # IGNORE_ORIENTATION: 和 PIL 一样不按 EXIF 旋转图片，保证候选框和真实框在同一个坐标系
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"读不了图片: {image_path}")
    boxes = selective_search(image, size, mode)
    tmp = out_dir / f"{stem}.tmp.npy"      # 先写临时文件再改名，任务被杀掉时不会留下半个文件
    np.save(tmp, boxes)
    os.replace(tmp, out_dir / f"{stem}.npy")
    return len(boxes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--mode", choices=["fast", "quality"], default="fast")
    p.add_argument("--size", type=int, default=500, help="运行前把图片长边缩小到多少像素")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="debug: 只处理前几张")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    if not hasattr(cv2, "ximgproc"):
        raise SystemExit("这个 OpenCV 没有 ximgproc，需要安装 opencv-contrib-python")
    out_dir = args.out_dir or Path(f"runs/proposals/ss_{args.mode}_{args.size}")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = find_files(args.data_root)
    stems = [s for split in load_splits(args.data_root).values() for s in split][:args.limit]
    jobs = [(s, files[s]["image"]) for s in stems if not (out_dir / f"{s}.npy").exists()]
    print(f"共 {len(stems)} 张，已完成 {len(stems) - len(jobs)} 张，还要处理 {len(jobs)} 张 -> {out_dir}", flush=True)

    tic, counts = time.time(), []
    with Pool(args.workers) as pool:
        work = partial(process_one, out_dir=out_dir, size=args.size, mode=args.mode)
        for n in pool.imap_unordered(work, jobs):
            counts.append(n)
            if len(counts) % 20 == 0 or len(counts) == len(jobs):
                print(f"{len(counts)}/{len(jobs)}  平均每张 {np.mean(counts):.0f} 个框, "
                      f"{(time.time() - tic) / len(counts):.2f} 秒/张", flush=True)


if __name__ == "__main__":
    main()
