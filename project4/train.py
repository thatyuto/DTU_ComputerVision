#!/usr/bin/env python3
"""
任务 4.2-1/3/4: 微调预训练CNN, 判断候选框是坑洞还是背景, 并在val上评估classification效果。
(分类评估 != 检测评估: AP 在 4.3 才算)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from data import DATA_ROOT
from dataset import make_loaders

NUM_CLASSES = 2  # N + 1: 坑洞 (N=1) + 背景


def build_model(pretrained: bool = True) -> nn.Module:
    """ImageNet 预训练的 ResNet-18，最后一层从 1000 类换成 NUM_CLASSES 类。"""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    
    # TODO ①:
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def compute_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    """由整个 split 累加的四个数算指标。坑洞是正类 (1)。分母用 max(..., 1) 防止除以 0。"""
    # TODO ②
    accuracy = (tp + tn) / max((tp + fn + fp + tn), 1)            # 猜对的 / 全部
    precision = tp / max((tp + fp),1)          # 说是坑洞的里面，多少真的是
    recall = tp / max((tp + fn), 1)             # 真坑洞里面，找到了多少 (= sensitivity)
    specificity = tn / max((tn + fp), 1)        # 真背景里面，判对了多少

    f1 = 2 * tp / max(2 * tp + fp + fn, 1)               # 和 Dice 是同一个公式
    balanced = (recall + specificity) / 2                # 两类各占一半，不受背景数量影响
    return {"accuracy": accuracy, "balanced_accuracy": balanced, "precision": precision, "recall": recall, "f1": f1}


def run_epoch(model, loader, criterion, device, optimizer=None, max_batches=None) -> dict[str, float]:
    """和 Project 3 一样: 传 optimizer = 训练，不传 = 评估。"""
    train = optimizer is not None
    model.train(train)
    total_loss, n = 0.0, 0
    tp = fp = fn = tn = 0

    with torch.set_grad_enabled(train):
        for i, (images, labels) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            images, labels = images.to(device), labels.to(device)

            # TODO ③: 前向 + loss。logits的形状是[B, 2]: 每张小图有"背景分"和"坑洞分"
            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                # TODO ④: 训练的三步 (清空梯度、反向传播、更新参数)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # TODO ⑤: 预测的类别 = 两个分数里较大的那个的编号 (0 或 1)，pred 的形状是 [B]
            pred = logits.argmax(dim=1)



            total_loss += loss.item() * len(labels)
            n += len(labels)
            tp += ((pred == 1) & (labels == 1)).sum().item()
            fp += ((pred == 1) & (labels == 0)).sum().item()
            fn += ((pred == 0) & (labels == 1)).sum().item()
            tn += ((pred == 0) & (labels == 0)).sum().item()

    return {"loss": total_loss / max(n, 1), **compute_metrics(tp, fp, fn, tn)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--labels-dir", type=Path, default=Path("runs/labels"))
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4, help="微调用小学习率，避免冲掉预训练学到的特征")
    p.add_argument("--pos-frac", type=float, default=0.25, help="训练时坑洞在 batch 里的比例")
    p.add_argument("--samples-per-epoch", type=int, default=20000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--max-batches", type=int, default=None, help="debug 用")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--self-check", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.self_check:
        return self_check()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir or Path(f"runs/resnet18_pos{args.pos_frac}")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = make_loaders(args.labels_dir, args.data_root, args.batch_size, args.pos_frac,
                                            args.samples_per_epoch, args.workers)
    val_pos = (val_loader.dataset.labels == 1).mean()
    print(f"device {device}, train {len(train_loader.dataset)} 个候选框, val {len(val_loader.dataset)} 个, "
          f"val 全猜背景的 accuracy = {1 - val_pos:.4f}", flush=True)

    model = build_model(not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    saved_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        tic = time.time()
        train_m = run_epoch(model, train_loader, criterion, device, optimizer, args.max_batches)
        val_m = run_epoch(model, val_loader, criterion, device, None, args.max_batches)
        scheduler.step()
        history.append({"epoch": epoch, "train": train_m, "val": val_m})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"epoch {epoch:2d} | train loss {train_m['loss']:.4f} f1 {train_m['f1']:.3f} | val loss {val_m['loss']:.4f} "
              f"acc {val_m['accuracy']:.4f} bal {val_m['balanced_accuracy']:.4f} prec {val_m['precision']:.3f} "
              f"rec {val_m['recall']:.3f} f1 {val_m['f1']:.3f} | {time.time() - tic:.0f}s", flush=True)
        if val_m["f1"] > best:  # 不用 accuracy 挑: 背景太多，全猜背景也很高
            best = val_m["f1"]
            torch.save({"model": model.state_dict(), "args": saved_args, "epoch": epoch, "val": val_m}, out_dir / "best.pt")
    print(f"最好的 val F1 = {best:.4f}，模型存在 {out_dir / 'best.pt'}")


"""
codes below are for self-check, you can ignore them 
"""
# def self_check():
#     from torch.utils.data import DataLoader, TensorDataset

#     def check(name, ok):
#         print("✅" if ok else "❌", name)

#     torch.manual_seed(0)
#     check("① 输出形状 [4, 2]", tuple(build_model(pretrained=False)(torch.randn(4, 3, 64, 64)).shape) == (4, 2))

#     m = compute_metrics(tp=8, fp=2, fn=4, tn=86)
#     want = {"accuracy": 0.94, "precision": 0.8, "recall": 8 / 12, "balanced_accuracy": (8 / 12 + 86 / 88) / 2}
#     check("② 指标正确", all(abs(m[k] - v) < 1e-6 for k, v in want.items()))
#     check("② 全猜背景时不报错", compute_metrics(0, 0, 5, 95)["precision"] == 0)

#     # 简单任务: 亮的小图 = 坑洞。一个很小的模型几轮就该学会
#     y = torch.tensor([0, 1] * 32)
#     x = torch.rand(64, 3, 8, 8) + y[:, None, None, None]
#     loader = DataLoader(TensorDataset(x, y), batch_size=16)
#     model = nn.Sequential(nn.Flatten(), nn.Linear(192, 2))
#     crit, opt = nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=1e-2)

#     before = model[1].weight.clone()
#     first = run_epoch(model, loader, crit, "cpu")
#     check("③ ⑤ 评估能跑，而且不改变模型", torch.equal(before, model[1].weight) and first["loss"] > 0)
#     for _ in range(30):
#         run_epoch(model, loader, crit, "cpu", opt)
#     last = run_epoch(model, loader, crit, "cpu")
#     check(f"④ 训练有效: loss {first['loss']:.2f} -> {last['loss']:.2f}, F1 {last['f1']:.2f}",
#           last["loss"] < first["loss"] / 2 and last["f1"] > 0.95)


# if __name__ == "__main__":
#     main()
