#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""拉瓶信号采集：只读 ArmState，不发任何命令。每按一次回车录 3 秒，录完选标签，输 q 退出。"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]

LABELS = ("不碰", "轻握", "往外拿", "往下拽", "碰一下", "左右拧", "左右晃")
ROLE_MAP = {"ctrl": 0, "sdk": 3, "record": 5, "viz": 6}


def resolve_role_index(role: str) -> int:
    key = str(role).strip()
    if key in ROLE_MAP:
        idx = ROLE_MAP[key]
    elif key.isdigit():
        idx = int(key)
    else:
        raise ValueError(f"角色只能是 sdk|record|viz 或非负整数，收到 {role!r}")
    if idx == 0:
        raise ValueError("角色不能是 ctrl / 0（那是控制器自己的 ParticipantIndex）")
    return idx


def apply_role_to_env(role: str) -> int:
    """在创建 DDS Participant 之前，把 CYCLONEDDS_URI 里的 ParticipantIndex 改成目标角色。"""
    idx = resolve_role_index(role)
    uri = os.environ.get("CYCLONEDDS_URI", "")
    if not uri:
        raise RuntimeError("未检测到 CYCLONEDDS_URI：请先 source deploy/env.sh real <网卡>（或 sim）")
    new_uri, n = re.subn(r"<ParticipantIndex>\d+</ParticipantIndex>", f"<ParticipantIndex>{idx}</ParticipantIndex>", uri)
    if n == 0:
        raise RuntimeError("CYCLONEDDS_URI 里没有 <ParticipantIndex> 字段，无法切换角色")
    os.environ["CYCLONEDDS_URI"] = new_uri
    return idx


def csv_header() -> list[str]:
    cols = ["idx", "t_s", "seq", "stamp_ms", "label"]
    for j in range(7):
        cols.extend([f"j{j}_current_ma", f"j{j}_meas_deg", f"j{j}_cmd_deg", f"j{j}_err_deg"])
    return cols


def record_window(arm, duration_s: float) -> list[dict]:
    """按 ArmState 帧只读采样 duration_s 秒，不发任何命令。"""
    rows: list[dict] = []
    t0: float | None = None
    while True:
        arm.wait_frame(1.0)
        st = arm.state()
        now = time.monotonic()
        if t0 is None:
            t0 = now
        elapsed = now - t0
        cur = st.get("current_ma") or [0] * 7
        meas = st["meas_deg"]
        cmd = st["cmd_deg"]
        err = [(float(m) - float(c)) if (math.isfinite(m) and math.isfinite(c)) else float("nan")
               for m, c in zip(meas, cmd)]
        rows.append({
            "idx": len(rows),
            "t_s": round(elapsed, 4),
            "seq": int(st["seq"]),
            "stamp_ms": int(st["stamp_ms"]),
            "current_ma": [int(v) for v in cur],
            "meas_deg": [round(float(v), 4) for v in meas],
            "cmd_deg": [round(float(v), 4) if math.isfinite(v) else float("nan") for v in cmd],
            "err_deg": [round(float(v), 4) if math.isfinite(v) else float("nan") for v in err],
        })
        if elapsed >= duration_s - 1e-6:
            break
    return rows


def write_window_csv(path: Path, rows: list[dict], label: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(csv_header())
        for r in rows:
            line = [r["idx"], r["t_s"], r["seq"], r["stamp_ms"], label]
            for j in range(7):
                line.extend([r["current_ma"][j], r["meas_deg"][j], r["cmd_deg"][j], r["err_deg"][j]])
            w.writerow(line)
    return path


def summarize_window(rows: list[dict]) -> str:
    if not rows:
        return "0 帧"
    j6_ma = [r["current_ma"][6] for r in rows]
    j6_err = [r["err_deg"][6] for r in rows if math.isfinite(r["err_deg"][6])]
    ma_span = max(j6_ma) - min(j6_ma)
    err_str = f"[{min(j6_err):.2f}, {max(j6_err):.2f}]° (极差 {max(j6_err) - min(j6_err):.2f}°)" if j6_err else "NaN"
    return f"{len(rows)} 帧（{rows[-1]['t_s']:.2f} s）| J6 电流 [{min(j6_ma)}, {max(j6_ma)}] mA (极差 {ma_span}) | J6 meas-cmd {err_str}"


def prompt_label() -> str | None:
    menu = " / ".join(f"{i + 1}:{name}" for i, name in enumerate(LABELS))
    while True:
        ans = input(f"标签（{menu}；输名称或编号，输 d 丢弃本条）：").strip().lower()
        if ans == "d":
            return None
        if ans in LABELS:
            return ans
        if ans.isdigit() and 1 <= int(ans) <= len(LABELS):
            return LABELS[int(ans) - 1]
        print(f"请输入 {LABELS} 之一或 1–{len(LABELS)}（或 d 丢弃）")


def parse_args(argv=None):
    default_dir = HERE.parent / "data" / "pull-new"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", default="7", help="DDS 角色 / ParticipantIndex（默认 %(default)s，遥操作开着时防撞端口）")
    ap.add_argument("--duration", type=float, default=3.0, help="每次采集时长秒（默认 %(default)s）")
    ap.add_argument("--out-dir", type=Path, default=default_dir, help="CSV 输出目录（默认 %(default)s）")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.duration > 0:
        print("--duration 须大于 0", file=sys.stderr)
        return 2
    try:
        idx = apply_role_to_env(args.role)
    except (ValueError, RuntimeError) as e:
        print(str(e), file=sys.stderr)
        return 2

    sdk_dir = str(REPO_ROOT / "sdk")
    if sdk_dir not in sys.path:
        sys.path.insert(0, sdk_dir)
    from d1t_sdk import D1Arm, D1ArmError

    print(f"拉力信号采集（只读，不发任何命令）| DDS ParticipantIndex={idx} | 窗口 {args.duration:g} s | 目录 {args.out_dir}",
          flush=True)
    arm = None
    saved = 0
    try:
        arm = D1Arm()
        st = arm.state()
        print(f"已连上 ArmState：seq={st['seq']}  J6 meas={st['meas_deg'][6]:.2f}°  cmd={st['cmd_deg'][6]:.2f}°  "
              f"current={st['current_ma'][6]} mA", flush=True)
        while True:
            cmd = input(f"\n[已存 {saved} 条] 按回车开始采集 {args.duration:g} s（输入 q 退出）：").strip().lower()
            if cmd == "q":
                break
            print(f"采集中（{args.duration:g} s）…", flush=True)
            rows = record_window(arm, args.duration)
            print("采集完成：" + summarize_window(rows), flush=True)
            label = prompt_label()
            if label is None:
                print("已丢弃本条。", flush=True)
                continue
            fname = f"pull-{time.strftime('%H%M%S')}-{saved + 1:02d}-{label}.csv"
            out_path = write_window_csv(args.out_dir / fname, rows, label)
            saved += 1
            print(f"已写入 → {out_path}", flush=True)
    except KeyboardInterrupt:
        print("\nCtrl-C 退出。", flush=True)
    except (D1ArmError, RuntimeError, OSError) as e:
        print(f"停止：{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 1
    finally:
        if arm is not None:
            arm.close()
    print(f"共保存 {saved} 条 CSV 到 {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
