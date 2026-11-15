#!/usr/bin/env python3
"""
训练一个分割模型，按验证集 Dice 保存 best.pt。

Debug (少量 batch):
  python train.py --dataset ph2 --model unet --epochs 1 --max-batches 2 --out-dir /tmp/smoke
Full run:
  python train.py --dataset drive --model unet --loss focal --epochs 50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets import build_dataset
from losses import build_loss, compute_pos_weight
from metrics import confusion, dice, iou, accuracy, sensitivity, specificity
from models import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["ph2", "drive"], required=True)
    p.add_argument("--model", choices=["encdec", "unet"], default="unet")
    p.add_argument("--loss", choices=["bce", "focal", "weighted_bce"], default="bce")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4)  # DRIVE 大图时要调小
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-batches", type=int, default=None, help="debug 用")
    p.add_argument("--out-dir", type=str, default=None)
    return p.parse_args()


def run_epoch(model, loader, criterion, device, optimizer=None, max_batches=None) -> dict:
    """
    optimizer 为 None -> 评估模式 (no_grad)。
    返回 {"loss": ..., "dice": ..., ...}。
    提示: 指标要在整个 split 上累加 TP/FP/FN/TN 再算，不要对每个 batch 的 Dice 取平均。
    DRIVE 的 batch 是 (image, mask, fov)，PH2 是 (image, mask)。
    """
    # TODO
    train = optimizer is not None
    model.train(train)

    total_loss, n_batches = 0.0, 0
    tp = fp = fn = tn = 0.0

    with torch.set_grad_enabled(train):
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:  # 当达到最大batch数时，停止训练
                break

            # (a) 拆开 batch，搬到 device。DRIVE 有 3 个，PH2 有 2 个
            images, masks = batch[0].to(device), batch[1].to(device)
            fov = batch[2].to(device) if len(batch) > 2 else None

            # (b) 前向 -> loss
            logits = model(images)
            # criterion is the loss function, which is built based on the specified loss type (bce, focal, or weighted_bce)
            loss = criterion(logits, masks)

            if train:
                # (c) 训练时才需：清空梯度 → 反向传播 → 更新参数
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # (d) 累加 loss 和混淆矩阵
            total_loss += loss.item()
            n_batches += 1
            pred = (torch.sigmoid(logits) > 0.5).float()  # [B,1,H,W]，0/1
            c = confusion(pred, masks, fov)  # dict: dice/iou
            tp += c[0].item()
            fp += c[1].item()
            fn += c[2].item()
            tn += c[3].item()

    # (e) 用整个split的总数算指标
    result = {"loss": total_loss / max(n_batches,1)}

    result.update({
        "dice": dice(tp, fp, fn, tn),
        "iou": iou(tp, fp, fn, tn),
        "accuracy": accuracy(tp, fp, fn, tn),
        "sensitivity": sensitivity(tp, fp, fn, tn),
        "specificity": specificity(tp, fp, fn, tn),
    })
    return result
            

def main():
    args = parse_args()
    out_dir = Path(args.out_dir or f"runs/{args.dataset}_{args.model}_{args.loss}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    # ① 数据集和 DataLoader
    train_ds = build_dataset(args.dataset, "train")
    val_ds = build_dataset(args.dataset, "val")
    train_loader = DataLoader(train_ds, batch_size = args.batch_size, shuffle = True)
    val_loader = DataLoader(val_ds, batch_size = args.batch_size, shuffle = False)

    # ② 模型
    model = build_model(args.model).to(device)

    # ③ 损失函数
    pos_weight = compute_pos_weight(train_ds) if args.loss == "weighted_bce" else None
    criterion = build_loss(args.loss, pos_weight).to(device)

    # ④ 优化器
    # weight_decay: 轻微惩罚过大的权重，减少过拟合
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # 学习率按余弦曲线从 args.lr 慢慢降到 0: 前期步子大学得快，后期步子小更稳，val dice 不再来回跳
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []      # 记录每个epoch的指标，最后写成json
    best_dice = -1.0  # 目前最好的val dice
    for epoch in range(1, args.epochs + 1):
        train_m = run_epoch(model, train_loader, criterion, device, optimizer, args.max_batches)
        val_m  = run_epoch(model, val_loader, criterion, device, None, args.max_batches)
        lr = optimizer.param_groups[0]["lr"]  # 这个 epoch 用的学习率
        scheduler.step()                       # 每个 epoch 结束后，把学习率调小一点

        # 记录
        history.append({"epoch": epoch, "lr": lr, "train":train_m, "val":val_m})
        print(f"epoch {epoch:3d} | train loss {train_m['loss']:.4f} dice {train_m['dice']:.4f} "
              f"| val loss {val_m['loss']:.4f} dice {val_m['dice']:.4f}", flush=True)

    # val dice 最好时保存模型
        if val_m["dice"] > best_dice:
            best_dice = val_m["dice"]
            torch.save(
                {"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val": val_m},
                out_dir / "best.pt",
            )

    # 每个epoch都写一次history(任务中途被杀掉也不会全丢)
        (out_dir  / "history.json").write_bytes(json.dumps(history, indent=2).encode("utf-8"))
    print(f"最好的 val dice = {best_dice:.4f}，模型存在 {out_dir / 'best.pt'}")
    

if __name__ == "__main__":
    main()
