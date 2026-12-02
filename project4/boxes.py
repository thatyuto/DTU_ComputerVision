"""框的基本运算。框的格式: numpy [M,4] (x1, y1, x2, y2)。NMS 等写 4.3 时再加。"""

from __future__ import annotations

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a [A,4], b [B,4] -> IoU 矩阵 [A,B]，第 i 行第 j 列是 a[i] 和 b[j] 的 IoU。"""
    # 交集的左上角取较大值，右下角取较小值。a[:, None] 把形状变成 [A,1,2]，就能和每个 b 两两比较
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)  # 不相交时宽或高是负数 -> 0
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-7)


if __name__ == "__main__":
    # 自检: 和自己 = 1; 右移一半 = 50/150 = 0.333; 不相交 = 0
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=np.float32)
    print(box_iou(a, b).round(3))
