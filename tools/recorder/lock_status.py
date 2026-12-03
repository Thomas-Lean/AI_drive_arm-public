#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lock_status — 第二路相机读回的锁定值，和数据定义要求锁的几项逐项比。

    python tools/recorder/lock_status.py <数据集目录> [--episode N]

录制器每存一条，都把第二路相机开流、锁定之后读回的全部控制项记在 <数据集目录>/episodes.jsonl 里
（cameras.side.controls）。这里把它们取出来逐项核对：电源频率 50 Hz、不随曝光降帧、手动曝光 1250、
自动白平衡关、白平衡 5000 K、自动对焦关、对焦 0——数值就是 record.py 的默认值（SIDE_DEFAULTS）。
菜单类控制项（电源频率、自动曝光）记的是这张卡（三星 4K SlimFit Cam）的菜单序号。
只读文件，不碰相机。退出码 0 = 看的每一条里要锁的项都读回了设定的值；有一项不对就 1。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WANT = [  # (控制项, 要锁成的值, 说明)
    ("power_line_frequency", 1, "电源频率 50 Hz"),
    ("exposure_dynamic_framerate", 0, "不随曝光降帧"),
    ("auto_exposure", 1, "手动曝光"),
    ("exposure_time_absolute", 1250, "曝光 1250（单位 100 µs）"),
    ("white_balance_automatic", 0, "自动白平衡关"),
    ("white_balance_temperature", 5000, "白平衡 5000 K"),
    ("focus_automatic_continuous", 0, "自动对焦关"),
    ("focus_absolute", 0, "对焦 0"),
]
CAMERA = "side"


def check_episode(record: dict) -> list:
    """一条的日志 → 锁不住的项 [(控制项, 读回的值, 要的值, 说明), …]；空表 = 都锁住了。"""
    controls = (record.get("cameras") or {}).get(CAMERA) or {}
    if "controls" not in controls:
        return [(CAMERA, None, None, "这条的日志里没有读回的控制项（没录第二路，或用的是假相机）")]
    return [(name, controls["controls"].get(name, "<没有这一项>"), value, text)
            for name, value, text in WANT if controls["controls"].get(name) != value]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="数据集目录（录制器的 --root）")
    ap.add_argument("--episode", type=int, default=None, help="只看这一条（默认全部，含作废的）")
    args = ap.parse_args(argv)
    path = args.root / "episodes.jsonl"
    if not path.is_file():
        print(f"{path} 不存在：这不是录制器写的目录", file=sys.stderr)
        return 2
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.episode is not None:
        records = [r for r in records if r.get("episode_index") == args.episode]
    if not records:
        print("episodes.jsonl 里没有要看的条目", file=sys.stderr)
        return 2

    bad_total = 0
    for rec in records:
        print(f"第 {rec.get('episode_index')} 条 → {rec.get('where')}（{rec.get('reason')}）：{rec.get('frames')} 帧 "
              f"{rec.get('duration_s')} s；配对最大差 {rec.get('max_pair_ms')} ms；写盘 {rec.get('save_s')} s")
        print(f"录制期间相机断档 {rec.get('cam_gaps')}，取帧线程丢弃旧帧 {rec.get('cam_dropped')}")
        camera = (rec.get("cameras") or {}).get(CAMERA) or {}
        print(f"第二路相机：{camera.get('device', '（没有这一路）')}；开流后读回的控制项共 "
              f"{len(camera.get('controls') or {})} 项。要锁的 {len(WANT)} 项：")
        bad = check_episode(rec)
        for name, got, value, text in bad:
            print(f"  {name:<30} 读回 {got!s:<14} {text}   ← 不一致" if value is not None else f"  {text}")
        bad_total += len(bad)
        if not bad:
            for name, value, text in WANT:
                print(f"  {name:<30} 读回 {value!s:<14} {text}")
            print("  都锁住了")
    print("结论：" + ("要锁的项都读回了设定的值" if not bad_total else f"{bad_total} 项没锁住"))
    return 1 if bad_total else 0


if __name__ == "__main__":
    sys.exit(main())
