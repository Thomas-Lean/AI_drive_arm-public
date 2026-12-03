#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compare_replay — 回放日志和数据集逐帧对照：回放时臂的实测轨迹是不是录下的那一条。

    python tools/recorder/compare_replay.py <数据集目录> <replay 的 jsonl> [--episode 0] [--column action]

replay.py 每拍记一行当时的实测角。数据集的 action 列已经配成「看到第 j 帧之后发出的命令」，所以按它回放时
每个命令生效的拍数和录制时一样：回放第 k 拍的实测应当等于数据集第 k 帧的 observation.state。
为了对照，再把回放轨迹前后平移 1 帧、2 帧各比一遍——那是不对齐时会差多少（晚 2 帧 = action 列不错两帧配
时的量级）。

判据：回放拍数不少，且同帧最大差 ≤ --tol-deg（默认 0.5°）。仿真里同一段命令走出的就是同一段轨迹
（实测同帧最大差 0.1°，是仿真的量化分辨率）。真臂有重力、间隙和迟滞，同帧差会有几度，没有通过线；
想看量级就给个大的 --tol-deg，或者只看打印的数。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lerobot_writer import ACTION_KEY, Q_TARGET_KEY, STATE_KEY, load_dataset  # noqa: E402
from recorder import ACTION_LEAD  # noqa: E402

SKIP = 5        # 前 5 拍不算：起步后头几拍受起始位置的小偏差影响
SHIFTS = (1, 2)  # 对照：回放轨迹比录制晚 / 早几帧


def compare(meas: np.ndarray, state: np.ndarray, skip: int = SKIP) -> dict:
    """meas：回放每拍的实测角 [拍数, 7]；state：录下的实测角 [帧数, 7]。
    → {"n": 对照的拍数, "same": (中位, p95, 最大), "late1": 回放晚一帧时的同样三个数, "early1": 早一帧,
       "late2" / "early2": 晚 / 早两帧}，单位度；去掉前 skip 拍后没得比的，三个数都是 nan。"""
    n = min(len(meas), len(state))

    def stats(a, b):
        d = np.abs(a - b)[skip:]
        if not d.size:
            return float("nan"), float("nan"), float("nan")
        return float(np.median(d)), float(np.percentile(d, 95)), float(np.max(d))

    out = {"n": n, "same": stats(meas[:n], state[:n])}
    for k in SHIFTS:
        m = max(n - k, 0)
        out[f"late{k}"] = stats(meas[k:n], state[:m])     # 回放比录制晚 k 帧：拿回放第 k+j 拍对录制第 j 帧
        out[f"early{k}"] = stats(meas[:m], state[k:n])    # 回放比录制早 k 帧
    return out


def fmt(stats) -> str:
    return f"中位 {stats[0]:.3f}°  95% 分位 {stats[1]:.3f}°  最大 {stats[2]:.3f}°"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="数据集目录")
    ap.add_argument("replay_log", type=Path, help="replay.py 的逐帧 jsonl")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--column", choices=(ACTION_KEY, Q_TARGET_KEY), default=ACTION_KEY,
                    help="replay.py 当时按哪一列回放（q_target 列比数据集少 2 拍：最后两帧没有后续命令）")
    ap.add_argument("--tol-deg", type=float, default=0.5, help="同帧最大差的上限（度）；只对仿真有意义")
    ap.add_argument("--min-move-deg", type=float, default=0.0,
                    help="要求这一条里命令角至少动过这么多度（0 = 不查）。Mock 自测用它确认臂真的被带动了")
    ap.add_argument("--report-only", action="store_true",
                    help="同帧差不设通过线，只打印数（真臂回放用）；拍数不对、臂没动仍然算不通过")
    args = ap.parse_args(argv)

    try:
        ds = load_dataset(args.root)
    except (FileNotFoundError, RuntimeError) as e:      # 不是数据集 / 训练集里没有条目
        print(e, file=sys.stderr)
        return 2
    sel = np.flatnonzero(np.asarray(ds.hf_dataset["episode_index"]) == args.episode)
    if not len(sel):
        print(f"{args.root} 里没有第 {args.episode} 条（共 {ds.num_episodes} 条）", file=sys.stderr)
        return 2
    state = np.asarray(ds.hf_dataset[STATE_KEY], np.float64)[sel]
    span = np.asarray(ds.hf_dataset[Q_TARGET_KEY], np.float64)[sel]
    rows = [json.loads(line) for line in args.replay_log.read_text().splitlines() if line.strip()]
    if not rows:
        print(f"{args.replay_log} 是空的", file=sys.stderr)
        return 2
    expected = len(state) - (ACTION_LEAD if args.column == Q_TARGET_KEY else 0)
    res = compare(np.array([row["meas"] for row in rows], np.float64), state)
    move = float((span.max(axis=0) - span.min(axis=0)).max())
    print(f"数据集第 {args.episode} 条 {len(state)} 帧；回放日志 {len(rows)} 拍（按 {args.column} 列应为 {expected}）；"
          f"前 {SKIP} 拍不算，对照 {max(res['n'] - SKIP, 0)} 拍 × 7 轴的 |差|：")
    print(f"  同一帧（对齐）：    {fmt(res['same'])}")
    for k in SHIFTS:
        print(f"  对照·回放晚 {k} 帧：  {fmt(res[f'late{k}'])}")
        print(f"  对照·回放早 {k} 帧：  {fmt(res[f'early{k}'])}")
    print("  （对照行 = 把回放轨迹平移几帧再比。晚 2 帧 = action 列不错两帧配、直接拿第 j 帧的 q_target 当动作时的量级）")
    print(f"这一条里命令角各关节的变化范围（度）：", [round(float(v), 2) for v in span.max(axis=0) - span.min(axis=0)])
    moved = move >= args.min_move_deg
    problems = []
    if len(rows) != expected:
        problems.append(f"回放拍数应为 {expected}，实际 {len(rows)}")
    if not moved:
        problems.append(f"臂没被带动（命令角最大变化 {move:.2f}° < {args.min_move_deg:g}°）")
    if res["same"][2] > args.tol_deg and not args.report_only:
        problems.append(f"同帧最大差 {res['same'][2]:.3f}° 超过 {args.tol_deg:g}°")
    if problems:
        print("RESULT: FAIL " + "；".join(problems))
        return 1
    if args.report_only:                              # 真臂：同帧差本来就有几度，只看上面打印的数
        print("RESULT: 拍数对、臂被带动；同帧差见上，不下通过与否的结论")
    else:
        print("RESULT:", f"PASS 回放轨迹和录下的实测逐帧对上（同帧最大差 ≤ {args.tol_deg:g}°）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
