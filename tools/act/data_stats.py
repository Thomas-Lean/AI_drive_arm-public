#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""data_stats — 数据集 action 列的取值范围和逐拍变化，给 run_policy.py 的两道闸定阈值。

    python tools/act/data_stats.py <数据集目录> [--column action|q_target]

run_policy.py 有两道闸：单拍跳变闸（任一关节一拍命令变化超过 --max-step-deg 就停）和软限位闸
（命令超出示范范围 ± --soft-margin 就停）。阈值不该凭感觉定：这个脚本从数据集里把
  - 每个关节命令角的取值范围（软限位的基准）；
  - 相邻两拍命令角之差（逐拍变化）的最大值和分位数（跳变闸的基准，按条算，不跨条）
算出来打成表。换数据集（比如 操作者录完 48 条之后）就重跑一遍，按输出改阈值。

只读数据集的表格列（parquet），不解码视频、不连臂。大约几秒。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(HERE.parent / "recorder"), str(REPO_ROOT / "sdk")):
    if p not in sys.path:
        sys.path.insert(0, p)

from lerobot_writer import ACTION_KEY, Q_TARGET_KEY, load_dataset  # noqa: E402  （先导入它：设离线模式）

JOINTS = [f"J{i}" for i in range(7)]
PERIOD_S = 0.05                                   # 20 Hz 一拍


def load_column(root: Path, column: str):
    """→ (commands [N,7] 度, episode_index [N])。两条现成的列都在 parquet 里，不解码视频。"""
    try:
        ds = load_dataset(root)
    except (FileNotFoundError, RuntimeError) as e:
        raise SystemExit(str(e)) from None
    hf = ds.hf_dataset
    cmd = np.asarray(hf[column], np.float64)
    if cmd.ndim != 2 or cmd.shape[1] != 7:
        raise SystemExit(f"{root} 的 {column} 列不是 (N, 7)：{cmd.shape}")
    if not np.isfinite(cmd).all():
        raise SystemExit(f"{root} 的 {column} 列里有 NaN，先查是哪一条（check_dataset.py）")
    return cmd, np.asarray(hf["episode_index"], np.int64), ds.num_episodes


def per_beat_steps(cmd: np.ndarray, episode: np.ndarray) -> np.ndarray:
    """相邻两拍命令角之差 [M,7]（度）。只在同一条示范内部相减，不跨条。"""
    steps = [np.diff(cmd[sel], axis=0) for sel in (np.flatnonzero(episode == e) for e in np.unique(episode))]
    return np.concatenate(steps, axis=0) if steps else np.zeros((0, 7))


def summarize(cmd: np.ndarray, episode: np.ndarray, n_episodes: int) -> dict:
    """→ {"frames", "episodes", "lo", "hi", "step_abs", "step_max", "step_p999", "n_over"}。
    step_* 都是逐拍变化绝对值的统计（每个关节一个数）；n_over[k] = 整个数据集里逐拍变化超过 k 度的拍数（7 轴合计）。"""
    steps = np.abs(per_beat_steps(cmd, episode))
    step_max = steps.max(axis=0) if len(steps) else np.zeros(7)
    p999 = np.percentile(steps, 99.9, axis=0) if len(steps) else np.zeros(7)
    n_over = {k: int((steps > k).sum()) for k in (3, 5, 10, 20)}
    return {"frames": len(cmd), "episodes": n_episodes, "lo": cmd.min(axis=0), "hi": cmd.max(axis=0),
            "step_abs": steps, "step_max": step_max, "step_p999": p999, "n_over": n_over}


def suggested(step_max: np.ndarray) -> dict:
    """按数据给的建议阈值：跳变闸 = 全数据集最大的逐拍变化向上取整到整数度（至少 1°）；
    软限位 = 示范范围各外扩 10°（真正的数由 run_policy.py 从 checkpoint 的统计量里读，这里只是核对用）。"""
    return {"max_step_deg": max(1.0, float(np.ceil(step_max.max()))), "soft_margin_deg": 10.0}


def print_report(root: Path, column: str, s: dict) -> None:
    print(f"数据集 {root}  列 {column}：{s['episodes']} 条，{s['frames']} 帧（{s['frames'] * PERIOD_S:.1f} s），"
          f"相邻两拍 {len(s['step_abs'])} 个")
    print("关节     最小      最大    | 逐拍变化：最大    99.9% 分位")
    for j, name in enumerate(JOINTS):
        print(f"{name:<6} {s['lo'][j]:8.2f} {s['hi'][j]:8.2f}   | {s['step_max'][j]:12.2f} {s['step_p999'][j]:12.2f}")
    over = "  ".join(f">{k}°: {n}" for k, n in s["n_over"].items())
    print(f"逐拍变化超线的拍数（7 轴合计）：{over}")
    sug = suggested(s["step_max"])
    print(f"按这份数据：跳变闸建议 --max-step-deg {sug['max_step_deg']:g}（= 最大逐拍变化 {s['step_max'].max():.2f}° "
          f"出现在 {JOINTS[int(s['step_max'].argmax())]}，向上取整）；软限位基准 = 上面的最小 / 最大 ± "
          f"{sug['soft_margin_deg']:g}°")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="数据集目录")
    ap.add_argument("--column", choices=(ACTION_KEY, Q_TARGET_KEY), default=ACTION_KEY,
                    help="看哪一列（默认 action；两列只差两帧配时，逐拍变化几乎一样）")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cmd, episode, n_episodes = load_column(args.root.resolve(), args.column)
    s = summarize(cmd, episode, n_episodes)
    print_report(args.root, args.column, s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
