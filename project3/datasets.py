"""
任务 1: PH2 和 DRIVE 的 Dataset 和 train/val/test 划分。

两个数据集都在集群的 /dtu/datasets1/02516 下，本地没有。
先在集群上 ls 看清目录结构，再把下面的路径和文件名规则填进去。
以课上 segmentation exercise 的 data loader 为起点。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode

DATA_ROOT = Path("/dtu/datasets1/02516")
PH2_ROOT = DATA_ROOT / "PH2_Dataset_images"   # TODO: 在集群上确认真实文件夹名
DRIVE_ROOT = DATA_ROOT / "DRIVE"              # TODO: 在集群上确认真实文件夹名

IMAGE_SIZE = 256  # TODO: 任务 3 要求选好 resize 尺寸。DRIVE 血管很细，可能要更大
import random

def split_ids(ids: list[str], val_frac: float, test_frac: float, seed: int = 0):
    """把样本 id 随机打乱后切成 (train, val, test) 三份。固定 seed 保证每次划分一样。
    so i will set the seed to 0 that it wouldn't change every time i run the code, and it will be the same for everyone
    NB: the ids is a list that store the name of the sample
    """
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)

    n = len(ids)
    n_val = int(n * val_frac)
    n_test = int(n * test_frac)
    val = ids[:n_val]
    test = ids[n_val:n_val + n_test]
    train = ids[n_val + n_test:]
    return train, val, test


# ---------- 两个数据集共用的读图工具 ----------

def load_resized(image_path: Path, mask_paths: list[Path], size: int):
    """
    读一张图像和若干张 mask，resize 到 size x size，转成 tensor。
    返回 (image [3,H,W] 0~1, [mask [1,H,W] 只有 0/1, ...])
    """
    image = Image.open(image_path).convert("RGB")            # 统一成 3 通道
    image = TF.resize(image, [size, size], interpolation=InterpolationMode.BILINEAR)  # 图像: 平滑插值
    image = TF.to_tensor(image)                               # [3,H,W]，像素 0~255 -> 0~1

    masks = []
    for p in mask_paths:
        m = Image.open(p).convert("L")                        # 统一成 1 通道灰度
        # mask 必须用 nearest: bilinear 会在边缘插出 0.3、0.7 这种值，就不是 0/1 了
        m = TF.resize(m, [size, size], interpolation=InterpolationMode.NEAREST)
        m = (TF.to_tensor(m) > 0.5).float()                   # 二值化: 原文件里是 0/255 -> 0/1
        masks.append(m)
    return image, masks


def random_flip(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """
    数据增强: 随机水平/垂直翻转 + 随机旋转 0/90/180/270 度 + 图像亮度随机变化。
    约定: tensors[0] 是 image，后面的都是 mask。

    同一个样本的 image 和所有 mask 一起翻转/旋转 (抛一次硬币，对所有 tensor 用同一个结果)，
    否则 image 翻了 mask 没翻，答案就对不上了。
    亮度只改 image: mask 是答案，不能变。
    """
    if random.random() < 0.5:
        tensors = [TF.hflip(t) for t in tensors]
    if random.random() < 0.5:
        tensors = [TF.vflip(t) for t in tensors]

    # 旋转 k 次 90 度。图已经 resize 成正方形，所以旋转后形状不变
    k = random.randint(0, 3)
    tensors = [torch.rot90(t, k, dims=(-2, -1)) for t in tensors]

    # 亮度乘 0.9~1.1 之间的一个随机数，clamp 保证还在 0~1 范围内
    image = (tensors[0] * random.uniform(0.9, 1.1)).clamp(0, 1)
    return [image, *tensors[1:]]


class PH2Dataset(Dataset):
    """皮肤病变分割。返回 (image [3,H,W] float, mask [1,H,W] 取值 0/1)。"""

    def __init__(self, split: str, size: int = 256, augment: bool | None = None, seed: int = 0):
        # 列出所有病例 -> split_ids -> 只保留本 split 的样本
        # PH2_ROOT 下每个文件夹 (IMD002, IMD003, ...) 就是一个病例编号；is_dir() 过滤掉 .DS_Store 这类杂文件
        all_ids = [p.name for p in PH2_ROOT.iterdir() if p.is_dir()]

        train, val, test = split_ids(all_ids, val_frac=0.15, test_frac=0.15, seed=seed)

        # split 是 "train" / "val" / "test"，用字典选出对应的那份编号
        self.ids = {"train": train, "val": val, "test": test}[split]  
        self.size = size  # PH2 病变是一大块，256 足够
        # 只在训练集上做增强；val/test 要保持原样，评估结果才稳定可比
        self.augment = (split == "train") if augment is None else augment

    def __len__(self) -> int:
        return len(self.ids)


# __getitem__ 的作用是： 获取数据集的第 idx 个样本
    def __getitem__(self, idx: int):
        # ① 用编号拼出路径，例如 IMD002/IMD002_Dermoscopic_Image/IMD002.bmp
        id_ = self.ids[idx]
        case = PH2_ROOT / id_
        image_path = case / f"{id_}_Dermoscopic_Image" / f"{id_}.bmp"
        mask_path = case / f"{id_}_lesion" / f"{id_}_lesion.bmp"

        # resize、转 tensor、mask 二值化
        image, (mask,) = load_resized(image_path, [mask_path], self.size)

        # 训练集随机翻转(image 和 mask 同步)
        if self.augment:
            image, mask = random_flip([image, mask])
        return image, mask



class DRIVEDataset(Dataset):
    """
    视网膜血管分割。返回 (image, vessel_mask, fov_mask)。

    NB: label 要用血管 mask (DRIVE 原版里是 1st_manual/*.gif)，不是 FOV mask
    (mask/*.gif，一个白色实心圆)。FOV mask 只用来在视野内计算指标。
    已在集群上确认: DRIVE/test 只有 images 和 mask，没有 1st_manual (官方不公开 test 的血管标注)。
    所以只用 DRIVE/training 里有标注的 20 张 (编号 21~40)，自己切 train/val/test = 14/3/3。

    training/ 下三个文件夹的文件名都以编号开头:
        images/21_*.tif        输入图像
        1st_manual/21_manual1.gif   血管 mask (target)
        mask/21_*.gif          FOV mask
    """

    def __init__(self, split: str, size: int = 512, augment: bool | None = None, seed: int = 0):
        self.root = DRIVE_ROOT / "training"
        # 编号从血管标注的文件名里取: "21_manual1.gif" -> "21"
        # (以 1st_manual 为准，保证每个编号都一定有血管标注)
        all_ids = [p.name.split("_")[0] for p in (self.root / "1st_manual").glob("*.gif")]

        train, val, test = split_ids(all_ids, val_frac=0.15, test_frac=0.15, seed=seed)
        self.ids = {"train": train, "val": val, "test": test}[split]
        self.size = size  # 血管只有几个像素宽，用比 PH2 大的 512，避免细血管在 resize 时消失
        self.augment = (split == "train") if augment is None else augment

    def __len__(self) -> int:
        return len(self.ids)

    def _find(self, folder: str, pattern: str) -> Path:
        """在 training/<folder> 里找唯一一个匹配 pattern 的文件，找不到或找到多个就直接报错。"""
        hits = sorted((self.root / folder).glob(pattern))
        if len(hits) != 1:
            raise FileNotFoundError(f"{self.root / folder}/{pattern} 匹配到 {len(hits)} 个文件，应为 1 个")
        return hits[0]

    def __getitem__(self, idx: int):
        # ① 用编号找到三个文件。只靠编号前缀匹配，不依赖完整文件名
        id_ = self.ids[idx]
        image_path = self._find("images", f"{id_}_*.tif")
        vessel_path = self._find("1st_manual", f"{id_}_*.gif")
        fov_path = self._find("mask", f"{id_}_*.gif")

        # ② ~ ⑤ 读图、resize、转 tensor、两个 mask 都二值化 (插值: image bilinear，mask nearest)
        image, (vessel, fov) = load_resized(image_path, [vessel_path, fov_path], self.size)

        # ⑥ 训练集随机翻转: image、血管、FOV 三个一起翻
        if self.augment:
            image, vessel, fov = random_flip([image, vessel, fov])
        return image, vessel, fov


def build_dataset(name: str, split: str, **kwargs) -> Dataset:
    """name: 'ph2' | 'drive'"""
    if name == "ph2":
        return PH2Dataset(split, **kwargs)
    if name == "drive":
        return DRIVEDataset(split, **kwargs)
    raise ValueError(f"unknown dataset: {name}")


if __name__ == "__main__":
    # 自检: 打印每个 split 的大小和一个样本的 shape / mask 取值
    for name in ["ph2", "drive"]:
        for split in ["train", "val", "test"]:
            ds = build_dataset(name, split)
            sample = ds[0]
            print(name, split, len(ds), [t.shape for t in sample], torch.unique(sample[1]))
