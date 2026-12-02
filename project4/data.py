#!/usr/bin/env python3
"""
框的格式统一为numpy[M,4]: (x1, y1, x2, y2)，单位是原图的像素。
"""

from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

DATA_ROOT = Path("/dtu/datasets1/02516/potholes")
LOCAL_SPLITS = Path(__file__).resolve().parent / "splits.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def find_files(root: Path) -> dict[str, dict[str, Path]]:
    """{"img-1": {"image": 路径, "xml": 路径}, ...}。按文件名 (不含扩展名) 配对，不依赖子文件夹叫什么。"""
    files: dict[str, dict[str, Path]] = {}
    for p in sorted(Path(root).rglob("*")):
        ext = p.suffix.lower()
        kind = "image" if ext in IMAGE_EXTS else "xml" if ext == ".xml" else None
        if kind is None:
            continue
        entry = files.setdefault(p.stem, {})
        if kind in entry:  # 同名文件出现两次，不知道该用哪个 -> 直接报错，不要悄悄读错
            raise ValueError(f"重复的 {kind}: {entry[kind]} 和 {p}")
        entry[kind] = p
    return files


def train_test_splits(root: Path) -> dict[str, list[str]]:
    """
    返回 {"train": [...], "test": [...]} (文件名，不含扩展名)
    """
    for f in (Path(root) / "splits.json", LOCAL_SPLITS):
        if f.exists():
            raw = json.loads(f.read_text())
            for split in ("train", "val", "test"):
                if split not in raw:          # splits.json 里可能没有 "val"
                    continue
                stems = []
                for name in raw[split]:
                    stems.append(Path(name).stem)   # "img-1.xml" -> "img-1"
                splits[split] = sorted(stems)
            return splits

    stems = sorted(s for s, f in find_files(root).items() if {"image", "xml"} <= f.keys())
    random.Random(0).shuffle(stems)
    n_test = round(len(stems) * 0.2)
    splits = {"train": sorted(stems[n_test:]), "test": sorted(stems[:n_test])}
    LOCAL_SPLITS.write_text(json.dumps(splits, indent=1))
    print(f"没有 splits.json，已自己切分并保存到 {LOCAL_SPLITS}")
    return splits


def load_splits(root: Path = DATA_ROOT, val_frac: float = 0.2, seed: int = 0) -> dict[str, list[str]]:
    """
    返回 {"train": [...], "val": [...], "test": [...]}，元素是文件名 不含扩展名。
    splits.json里已经有"val"就直接用(例如组里共用的划分), 没有就从train里切。
    val 按"图片"切(不能按候选框切，否则同一张图的框会泄漏到两边)。
    """
    splits = train_test_splits(root)
    train, test = splits["train"], splits["test"]
    val = splits.get("val")
    if val is not None:
        assert len(set(train) | set(val) | set(test)) == len(train) + len(val) + len(test), "三份划分有重叠的图片"
        return {"train": train, "val": val, "test": test}
    assert not set(train) & set(test), "train 和 test 有重叠的图片"
    random.Random(seed).shuffle(train)
    n_val = round(len(train) * val_frac)
    return {"train": sorted(train[n_val:]), "val": sorted(train[:n_val]), "test": test}


def parse_xml(path: Path) -> tuple[np.ndarray, list[str]]:
    """读一个 VOC XML，返回 (boxes [M,4], 类别名列表)。没有坑洞时 boxes 的形状是 [0,4]。"""
    boxes, names = [], []
    for obj in ET.parse(path).getroot().iter("object"):
        b = obj.find("bndbox")
        boxes.append([float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
        names.append(obj.find("name").text)
    return np.array(boxes, dtype=np.float32).reshape(-1, 4), names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/gt_examples.png"))
    p.add_argument("--n", type=int, default=6, help="画几张图")
    args = p.parse_args()

    files = find_files(args.data_root)
    splits = load_splits(args.data_root)
    classes = set()
    for split, stems in splits.items():
        counts, sides = [], []
        for s in stems:
            boxes, names = parse_xml(files[s]["xml"])
            w, h = Image.open(files[s]["image"]).size
            if len(boxes) and (boxes[:, 2].max() > w + 1 or boxes[:, 3].max() > h + 1):
                print(f"警告: {s} 的框超出图片 ({w}x{h})")
            classes |= set(names)
            counts.append(len(boxes))
            sides.append((w, h))
        sides = np.array(sides)
        print(f"{split:5}: {len(stems):4} 张图, {sum(counts):5} 个坑洞, 每张 {np.mean(counts):.1f} 个 "
              f"(最多 {max(counts)}), 图片宽 {sides[:, 0].min()}~{sides[:, 0].max()}, "
              f"高 {sides[:, 1].min()}~{sides[:, 1].max()}")
    print("类别:", sorted(classes))

    import matplotlib
    matplotlib.use("Agg")  # HPC 没有显示器，只存文件
    import matplotlib.pyplot as plt

    stems = splits["train"][:args.n]
    cols = min(3, len(stems))
    rows = -(-len(stems) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, s in zip(axes.flat, stems):
        ax.imshow(Image.open(files[s]["image"]).convert("RGB"))
        for x1, y1, x2, y2 in parse_xml(files[s]["xml"])[0]:
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", lw=1.5))
        ax.set_title(s, fontsize=9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("已保存", args.out)


if __name__ == "__main__":
    main()
