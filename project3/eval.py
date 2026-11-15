#!/usr/bin/env python3
"""
加载 best.pt，在 train/val/test 三个 split 上报告五个指标 (任务 3 要求三个都报)，
并保存几张 "原图 | 真实 mask | 预测 mask" 对比图给 report 用。

  python eval.py --ckpt runs/drive_unet_bce/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets import build_dataset
from losses import build_loss
from models import build_model
from train import run_epoch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--n-vis", type=int, default=4, help="保存几张对比图")
    return p.parse_args()


def save_predictions(model, dataset, device, out_path: Path, n: int):
    """matplotlib 画 n 行: image | ground truth | prediction。"""
    # TODO
    raise NotImplementedError


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)

    # ① 读取 checkpoint: {"model": 参数, "args": 训练时的设置, "epoch": ..., "val": ...}
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    print(f"checkpoint: epoch {ckpt['epoch']}, 训练时 val dice {ckpt['val']['dice']:.4f}")

    # ② 重建模型，装回参数
    model = build_model(ckpt["args"]["model"])
    model.load_state_dict(ckpt["model"])
    model = model.to(device)

    # 评估时统一用普通 BCE 算 loss，不同实验的 loss 才能直接比较
    criterion = torch.nn.BCEWithLogitsLoss()

    # ③ 每个 split 跑一次评估
    results = {}
    for split in args.splits:
        ds = build_dataset(ckpt["args"]["dataset"], split, augment=False)   # 评估时都不要翻转
        loader = DataLoader(ds, batch_size=4, shuffle=False)
        results[split] = run_epoch(model, loader, criterion, device, None, None)  # 不传 optimizer = 评估模式

    # ④ 打印表格 + 存 json
    names = ["dice", "iou", "accuracy", "sensitivity", "specificity"]
    print(f"{'split':<6}" + "".join(f"{n:>13}" for n in names))
    for split, m in results.items():
        print(f"{split:<6}" + "".join(f"{m[n]:>13.4f}" for n in names))

    out_json = ckpt_path.parent / "metrics.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"已保存 {out_json}")

    # ⑤ 对比图（第 2 部分写完后再打开这两行）
    # test_ds = build_dataset(ckpt["args"]["dataset"], "test", augment=False)
    # save_predictions(model, test_ds, device, ckpt_path.parent / "predictions.png", args.n_vis)


if __name__ == "__main__":
    main()
