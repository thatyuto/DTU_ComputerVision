#!/usr/bin/env python3
"""
task1: 候选框分类的Dataset和DataLoader, handle inbanlancing problem。

输入: 4.1 的 runs/labels/{train,val}.npz (格式见 label.py) 和原图
输出: 一个 batch = (images [B,3,224,224], labels [B]), labels: 0 背景, 1 坑洞

"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from data import DATA_ROOT, find_files

# 预训练模型是用这组平均值/标准差训练的，微调时输入要做同样的标准化
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def int_box(box, w: int, h: int) -> tuple[int, int, int, int]:
    """小数坐标 -> 整数坐标，限制在图片内，并保证宽高至少 1 像素，否则 resize 会报错"""
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    x1, y1 = min(max(x1, 0), w - 1), min(max(y1, 0), h - 1)
    return x1, y1, min(max(x2, x1 + 1), w), min(max(y2, y1 + 1), h)


class ProposalDataset(Dataset):
    """每个样本 = 一个候选框裁出来的小图 + 它的标签。"""

    def __init__(self, labels_file: Path, train: bool, data_root: Path = DATA_ROOT, size: int = 224):
        z = np.load(labels_file)

        # TODO 1: 去掉标签是 -1(模棱两可)的候选框
        # keep 是一个 True/False 数组，长度 = 候选框总数

        keep = (z["labels"] != -1)

        self.boxes = z["boxes"][keep]
        self.labels = z["labels"][keep]
        self.image_idx = z["image_idx"][keep]
        self.train = train
        self.size = size

        # 图片只有几百张而且很小，全部先读进内存; 否则每个候选框都要重新读一次原图，非常慢
        files = find_files(data_root)
        self.images = [Image.open(files[str(s)]["image"]).convert("RGB") for s in z["stems"]]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        image = self.images[self.image_idx[i]]
        box = int_box(self.boxes[i], *image.size)  # PIL 的 image.size 是 (宽, 高)

        # TODO 2: 从 image里裁出box，再缩放成size x size(PIL图片)
        crop = image.crop(box)
        crop = crop.resize((self.size, self.size), Image.BILINEAR)

        # TODO 3: 只在训练时，以0.5的概率水平翻转 crop
        #         随机数用 torch.rand(1).item()

        if self.train and torch.rand(1).item() < 0.5:
            crop = TF.hflip(crop)

        x = TF.normalize(TF.to_tensor(crop), IMAGENET_MEAN, IMAGENET_STD)
        return x, int(self.labels[i])


def sample_weights(labels: np.ndarray, pos_frac: float) -> torch.Tensor:
    """
    给每个样本一个被抽中的权重，使抽到坑洞的概率约为 pos_frac
    例: labels = [1, 0, 0, 0], pos_frac = 0.25 -> 坑洞 0.25, 每个背景 0.75 / 3 = 0.25
    """
    # TODO ④
    n_pos = (labels==1).sum()
    n_neg = (labels==0).sum()
    weights = np.where(labels == 1, pos_frac/n_pos, (1.0 - pos_frac)/n_neg)
    return torch.as_tensor(weights)
    

def make_loaders(labels_dir: Path, data_root: Path = DATA_ROOT, batch_size: int = 64, pos_frac: float = 0.25,
                 samples_per_epoch: int = 20000, workers: int = 4) -> tuple[DataLoader, DataLoader]:
    """train: 按 pos_frac 抽样。val: 不抽样，全部看一遍，保持真实比例。"""
    train_ds = ProposalDataset(Path(labels_dir) / "train.npz", train=True, data_root=data_root)
    val_ds = ProposalDataset(Path(labels_dir) / "val.npz", train=False, data_root=data_root)

    weights = sample_weights(train_ds.labels, pos_frac)
    sampler = WeightedRandomSampler(weights, num_samples=samples_per_epoch, replacement=True)

    # TODO ⑤: 创建两个 DataLoader (都传 num_workers=workers)
    train_loader = DataLoader(train_ds, batch_size = batch_size, sampler = sampler, num_workers = workers)
    val_loader = DataLoader(val_ds, batch_size = batch_size, shuffle = False, num_workers = workers)
    return train_loader, val_loader


"""
codes below are for self-check, you can ignore them 
"""

# def self_check():
#     """假数据: 灰色图片上有一个"左红右蓝"的方块，候选框正好框住它 -> 裁剪对不对一看颜色就知道。"""
#     import tempfile

#     with tempfile.TemporaryDirectory() as d:
#         d = Path(d)
#         im = np.full((100, 160, 3), 128, np.uint8)
#         im[20:60, 40:80], im[20:60, 80:120] = (255, 0, 0), (0, 0, 255)
#         Image.fromarray(im).save(d / "a.png")
#         boxes = np.array([[40, 20, 120, 60]] * 30 + [[0, 70, 30, 95]] * 600 + [[30, 10, 90, 50]] * 20, np.float32)
#         labels = np.array([1] * 30 + [0] * 600 + [-1] * 20)
#         for s in ("train", "val"):
#             np.savez(d / f"{s}.npz", stems=np.array(["a"]), image_idx=np.zeros(650, int), boxes=boxes, labels=labels)

#         def check(name, ok):
#             print("✅" if ok else "❌", name)

#         ds = ProposalDataset(d / "val.npz", train=False, data_root=d)
#         check("① 去掉了-1，剩 630 个", len(ds) == 630 and set(ds.labels.tolist()) == {0, 1})

#         def left_is_red(x):
#             return bool(x[0, 112, 40] > x[2, 112, 40] and x[2, 112, 180] > x[0, 112, 180])

#         x, y = ds[0]
#         check("② 形状 [3,224,224]，裁剪位置正确", tuple(x.shape) == (3, 224, 224) and left_is_red(x) and y == 1)
#         tr = ProposalDataset(d / "train.npz", train=True, data_root=d)
#         reds = [left_is_red(tr[0][0]) for _ in range(60)]
#         check("③ 训练时有时翻转，val 从不翻转", 10 < sum(reds) < 50 and all(left_is_red(ds[0][0]) for _ in range(10)))
#         w = sample_weights(np.array([1, 0, 0, 0, 0]), 0.5)
#         check("④ 权重正确", np.allclose(np.asarray(w) / float(w.sum()), [0.5, 0.125, 0.125, 0.125, 0.125]))
#         train_loader, val_loader = make_loaders(d, d, batch_size=50, pos_frac=0.25, samples_per_epoch=2000, workers=0)
#         ty = torch.cat([y for _, y in train_loader])
#         vy = torch.cat([y for _, y in val_loader])
#         check(f"⑤ train 抽样后坑洞占 {ty.float().mean():.2f} (目标 0.25)", len(ty) == 2000 and 0.2 < ty.float().mean() < 0.3)
#         check("⑤ val 每个样本恰好一次，顺序不变", vy.tolist() == ds.labels.tolist())


# if __name__ == "__main__":
#     self_check()
