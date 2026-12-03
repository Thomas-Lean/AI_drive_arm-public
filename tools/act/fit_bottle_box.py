#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fit_bottle_box — 标定「关节角 → 瓶子在侧相机画面里的框」，递交时用它判断人有没有挡住瓶子。

    python tools/act/fit_bottle_box.py <数据集目录>      # 需要桌面环境（弹窗）

从数据集里取若干条示范的最后一帧（臂夹着竖直的瓶子停住），逐张弹出侧相机画面：
点瓶子的左上角，再点右下角。标完写出 side_bottle_box.json。侧相机挪过位置就重跑一次。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent / "recorder"), str(HERE.parents[1] / "sdk")):
    if p not in sys.path:
        sys.path.insert(0, p)

import handover as ho  # noqa: E402


def fit(features, boxes) -> tuple[np.ndarray, np.ndarray]:
    """最小二乘求矩阵；第二项是逐张留一误差（四条边里最大的那条，像素）。"""
    x, y = np.asarray(features, float), np.asarray(boxes, float)
    err = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        m, *_ = np.linalg.lstsq(x[keep], y[keep], rcond=None)
        err.append(np.abs(x[i] @ m - y[i]).max())
    proj, *_ = np.linalg.lstsq(x, y, rcond=None)
    return proj, np.array(err)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="录制器写出的数据集目录")
    ap.add_argument("--count", type=int, default=20, help="标多少张（默认 %(default)s，至少 8）")
    ap.add_argument("--out", type=Path, default=ho.SIDE_BOTTLE_FILE, help="输出文件（默认 %(default)s）")
    args = ap.parse_args()

    from lerobot_writer import STATE_KEY, image_key, load_dataset
    import matplotlib.pyplot as plt

    ds = load_dataset(args.dataset)
    ends = [int(v) - 1 for v in ds.meta.episodes["dataset_to_index"]]
    picks = [ends[i] for i in np.unique(np.linspace(0, len(ends) - 1, min(args.count, len(ends))).astype(int))]
    if len(picks) < 8:
        ap.error("示范少于 8 条，标不准")
    features, boxes = [], []
    for k, idx in enumerate(picks, 1):
        item = ds[idx]
        plt.clf()
        plt.imshow(item[image_key("side")].permute(1, 2, 0).numpy())
        plt.title(f"{k}/{len(picks)}  click: top-left, bottom-right")
        pts = plt.ginput(2, timeout=0)
        if len(pts) != 2:
            print("中途关窗，没有保存")
            return 1
        (x1, y1), (x2, y2) = pts
        boxes.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
        features.append(ho.bottle_feature(item[STATE_KEY][:6].tolist()))
    proj, err = fit(features, boxes)
    args.out.write_text(json.dumps({"proj": proj.round(3).tolist()}, indent=1), encoding="utf-8")
    print(f"已写 {args.out}；误差中位 {np.median(err):.1f} px，最大 {err.max():.1f} px")
    return 0


if __name__ == "__main__":
    sys.exit(main())
