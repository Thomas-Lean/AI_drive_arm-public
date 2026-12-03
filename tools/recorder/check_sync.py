#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_sync — 验收命令 2：逐帧核对每一路图像时间戳与关节时间戳的配对差（数据定义 #11）。

    python tools/recorder/check_sync.py <数据集目录> [--max-ms 25]

口径：配对差 = timestamp_cam_<相机>_ns − timestamp_arm_ns，即同一台机器的单调时钟下，这一路图像帧与
关节帧各自的收帧时刻之差。图像时刻是「录制器上位机上收到这一帧」的时刻：腕部是收到 TeleRobot 发来的
JPEG 的时刻，第二路是 OpenCV read() 返回的时刻。
通过 = 训练集里每一条、每一帧、每一路的 |配对差| ≤ --max-ms，且没有关节帧断档、没有配不到图像的帧。
只看训练集（不含 rejected/）。时间戳直接从 parquet 读，不解码视频。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ARM_PERIOD_MS = 50.0            # 控制器 20 Hz
GAP_MS = 1.5 * ARM_PERIOD_MS    # 关节帧间隔超过它算断档（中间漏了帧）
BASE_COLUMNS = ["episode_index", "frame_index", "timestamp_arm_ns"]
CAM_PREFIX, CAM_SUFFIX = "timestamp_cam_", "_ns"

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lerobot_writer import check_dataset_dir  # noqa: E402


def load_episodes(root: Path):
    """→ (相机名列表, [(条号, 帧号[], t_arm[], {相机: t_cam[]}])])，按条号排序。
    不是录制器写的数据集就报错退出。"""
    import pyarrow.parquet as pq
    try:
        check_dataset_dir(root)                 # 不是数据集目录 / 训练集里一条都没有：一句话
    except (FileNotFoundError, RuntimeError) as e:
        raise SystemExit(str(e)) from None
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise SystemExit(f"{root} 下没有 data/chunk-*/file-*.parquet：数据集没写完？")
    names = pq.read_schema(files[0]).names
    missing = [c for c in BASE_COLUMNS if c not in names]
    cameras = sorted(n[len(CAM_PREFIX):-len(CAM_SUFFIX)] for n in names
                     if n.startswith(CAM_PREFIX) and n.endswith(CAM_SUFFIX))
    if missing or not cameras:
        have = "、".join(cameras) or "没有"
        raise SystemExit(f"数据里缺 {missing or '图像时间戳列'}（图像列现有：{have}）："
                         "这个数据集不是 tools/recorder/record.py 录的")
    cols = BASE_COLUMNS + [CAM_PREFIX + c + CAM_SUFFIX for c in cameras]
    tables = [pq.read_table(f, columns=cols) for f in files]

    def col(name):
        return np.concatenate([np.asarray(t.column(name).to_numpy()).reshape(-1) for t in tables])

    ep, fi = col("episode_index"), col("frame_index")
    ta = col("timestamp_arm_ns").astype(np.int64)
    tc = {c: col(CAM_PREFIX + c + CAM_SUFFIX).astype(np.int64) for c in cameras}
    out = []
    for e in np.unique(ep):
        sel = ep == e
        order = np.argsort(fi[sel], kind="stable")
        out.append((int(e), fi[sel][order], ta[sel][order], {c: tc[c][sel][order] for c in cameras}))
    return cameras, out


def stats(t_arm: np.ndarray, t_cam: np.ndarray) -> dict:
    diff = (t_cam - t_arm) / 1e6
    gaps = np.diff(t_arm) / 1e6
    return {
        "d_min": float(diff.min()), "d_max": float(diff.max()),
        "d_absmax": float(np.abs(diff).max()), "d_mean": float(diff.mean()), "d_std": float(diff.std()),
        "n_nocam": int((t_cam == 0).sum()),
        "g_min": float(gaps.min()) if len(gaps) else float("nan"),
        "g_max": float(gaps.max()) if len(gaps) else float("nan"),
        "n_gaps": int((gaps > GAP_MS).sum()),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="数据集目录")
    ap.add_argument("--max-ms", type=float, default=25.0, help="每一路配对差绝对值的上限（默认 25 = 半个控制周期）")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    cameras, episodes = load_episodes(root)
    if not episodes:
        print(f"{root} 里没有条目")
        return 1

    print(f"数据集 {root}")
    print(f"相机 {len(cameras)} 路：{'、'.join(cameras)}")
    print("条   帧数   时长s   相机     配对差 ms：最小     最大    |最大|      均值±标准差  没配到"
          "   关节帧间隔 ms：最小    最大   断档")
    worst = {c: (0.0, -1) for c in cameras}
    n_gaps = n_nocam = 0
    contiguous = True
    abs_diff = {c: [] for c in cameras}
    for index, fi, ta, tc in episodes:
        arm = stats(ta, tc[cameras[0]])
        ok_index = bool(np.array_equal(fi, np.arange(len(fi))))
        contiguous &= ok_index and arm["n_gaps"] == 0
        n_gaps += arm["n_gaps"]
        duration = (ta[-1] - ta[0]) / 1e9 if len(ta) > 1 else 0.0
        for row, c in enumerate(cameras):
            s = stats(ta, tc[c])
            n_nocam += s["n_nocam"]
            abs_diff[c].append(np.abs((tc[c] - ta) / 1e6))
            if s["d_absmax"] > worst[c][0]:
                worst[c] = (s["d_absmax"], index)
            arm_text = "" if row else (                 # 关节帧的几个数每条只打一行
                f"      {arm['g_min']:6.1f} {arm['g_max']:6.1f}  {arm['n_gaps']:4d}"
                + ("" if ok_index else "   帧号不连续"))
            print(f"{index:3d}  {len(ta):5d}  {duration:7.2f}   {c:<8} "
                  f"{s['d_min']:8.1f} {s['d_max']:8.1f} {s['d_absmax']:8.1f}    "
                  f"{s['d_mean']:7.2f} ± {s['d_std']:5.2f}  {s['n_nocam']:5d}{arm_text}")
    n_frames = sum(len(ta) for _, _, ta, _ in episodes)
    print(f"\n合计 {len(episodes)} 条 {n_frames} 帧；每一路全部帧 |配对差| 的 50% / 95% / 99% 分位：")
    ok = contiguous and n_nocam == 0
    for c in cameras:
        d = np.concatenate(abs_diff[c])
        p50, p95, p99 = np.percentile(d, [50, 95, 99])
        this_ok = worst[c][0] <= args.max_ms
        ok &= this_ok
        print(f"  {c:<8} {p50:5.1f} / {p95:5.1f} / {p99:5.1f} ms   最大 {worst[c][0]:.1f} ms（第 {worst[c][1]} 条）"
              f"  上限 {args.max_ms:g} ms：{'通过' if this_ok else '不通过'}")
    print(f"关节帧断档（间隔 > {GAP_MS:g} ms）{n_gaps} 次；没配到图像的帧 {n_nocam} 个"
          + ("" if contiguous else "；帧号不连续"))
    print(f"结论：{'通过' if ok else '不通过'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
