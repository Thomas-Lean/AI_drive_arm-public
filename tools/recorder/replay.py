#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""replay — 把数据集里的一条示范按录下的命令回放给控制器（验收命令 3）。

    python tools/recorder/replay.py <数据集目录> --episode 0 [--vel-scale 1.0]

顺序：先慢速走到录制开始时在执行的目标（q_target[0]：J0–J5 用 move_joints，J6 ≤20°/s）→
stream_start → 补发 q_target[1]（录制第 1 拍生效的那条命令，两列里都没有它）→ 逐帧发命令，跟 ArmState 帧走
（20 Hz）→ 走完 stream_stop（HOLD 在最后一个目标）。Ctrl-C 也走 stream_stop。

--column action（默认）：第 k 帧发 action[k]。数据集的 action[j] = q_target[j+2]（看到第 j 帧之后发出的命令），
    而第 k 帧发出的命令要到第 k+2 拍才生效，所以每个命令生效的拍数和录制时一模一样。
--column q_target：第 k 帧发 q_target[k+2]，让 q_target[j] 正好在第 j 拍生效。用来逐帧复现录下的轨迹：
    回放的实测应当逐帧等于数据集里的 observation.state。

每帧记一行 jsonl（第几拍、发了哪个、命令角、当时实测角），结束时从日志全量核对「是不是每个都按序发出」。

安全：这是本目录唯一会给臂发命令的程序。
  - 仿真：D1T_ENV 以 sim 开头，且本机要有带 --sim 的 d1t_arm_ctrl 在跑，否则拒绝；
  - 实机：要加 --real-ok，并在终端里按回车确认（操作者在场，物理急停在手边）。

--vel-scale：回放速度相对录制的倍数（≤ 1 才有意义；0.5 = 每个命令发两帧）。放慢之后每个命令会连发几拍，
    轨迹和录下的不再逐帧对应，这种日志不要拿去 compare_replay.py 对照。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(HERE), str(REPO_ROOT / "sdk")):
    if p not in sys.path:
        sys.path.insert(0, p)

from d1t_sdk import D1Arm, D1ArmError  # noqa: E402
from d1t_sdk._common import CTRL_ESTOP, CTRL_FAULT  # noqa: E402
from lerobot_writer import ACTION_KEY, Q_TARGET_KEY, STATE_KEY, load_dataset  # noqa: E402
from recorder import ACTION_LEAD  # noqa: E402

J6_RAMP_DPS = 20.0          # 起步时 J6 的速度（同 gripper() 的上限）；每帧步长 = 20 × 0.05 = 1°
COLUMNS = (ACTION_KEY, Q_TARGET_KEY)


def fmt7(v) -> str:
    return "[" + " ".join(f"{x:6.2f}" for x in v) + "]"


def load_episode(root: Path, episode: int) -> dict:
    """→ {"action": [N,7], "q_target": [N,7], "state": [N,7]}，单位度，布局同 SDK 的 cmd_deg / meas_deg。"""
    try:
        ds = load_dataset(root)
    except (FileNotFoundError, RuntimeError) as e:      # 不是数据集 / 训练集里没有条目
        raise SystemExit(str(e)) from None
    hf = ds.hf_dataset
    sel = np.flatnonzero(np.asarray(hf["episode_index"]) == episode)
    if not len(sel):
        raise SystemExit(f"{root} 里没有第 {episode} 条（共 {ds.num_episodes} 条）")
    out = {key: np.asarray(hf[key], np.float64)[sel] for key in (ACTION_KEY, Q_TARGET_KEY, STATE_KEY)}
    if not np.isfinite(out[ACTION_KEY]).all() or not np.isfinite(out[Q_TARGET_KEY]).all():
        raise SystemExit(f"第 {episode} 条的命令角里有 NaN，不能回放")
    return out


def sim_controller_running() -> bool:
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            cmd = (pid_dir / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if cmd and cmd[0].endswith(b"d1t_arm_ctrl") and b"--sim" in cmd:
            return True
    return False


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="数据集目录")
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--column", choices=COLUMNS, default=ACTION_KEY,
                    help="按哪一列回放（默认 action；q_target = 逐帧复现录下的轨迹）")
    ap.add_argument("--vel-scale", type=float, default=1.0, help="相对录制速度的倍数，(0, 1]")
    ap.add_argument("--goto-vel", type=float, default=20.0, help="起步走到起始目标的关节速度 °/s")
    ap.add_argument("--real-ok", action="store_true", help="确认允许对非 sim 环境发命令（实机用）")
    ap.add_argument("--log", type=Path, default=None, help="逐帧 jsonl；默认 <root>/replay/ep<N>-<列>-<时分秒>.jsonl")
    return ap.parse_args(argv)


def verify_log(rows, n: int, lead: int, vel_scale: float) -> dict:
    """从逐帧日志全量核对「是不是每个命令都按序发出」。rows 是本程序写的逐帧记录。
    → {"missing": 没发到的命令下标, "in_order": 是否按序, "max_repeat": 同一个命令最多连发了几拍}。

    按序 = 不递减，且同一个命令连发的拍数不超过 ceil(1 / vel_scale)。--vel-scale 0.5 时每个命令发两拍，
    相邻两拍相同是正常的；原速时上限是 1 拍，等于要求严格递增。
    """
    sent = [r["sent"] for r in rows if r["sent"] is not None]
    missing = sorted(set(range(lead, n)) - set(sent))
    allowed = math.ceil(round(1.0 / vel_scale, 6))
    run = max_repeat = 1 if sent else 0
    for a, b in zip(sent, sent[1:]):
        run = run + 1 if b == a else 1                 # 连发：和前一拍是同一个命令
        max_repeat = max(max_repeat, run)
    in_order = all(b >= a for a, b in zip(sent, sent[1:])) and max_repeat <= allowed
    return {"missing": missing, "in_order": in_order, "max_repeat": max_repeat}


def main(argv=None) -> int:
    args = parse_args(argv)
    if not 0 < args.vel_scale <= 1.0:
        print("--vel-scale 要在 (0, 1] 内（比录得快没有意义）", file=sys.stderr)
        return 2
    env = os.environ.get("D1T_ENV", "")
    if not env:
        print("未检测到 D1T_ENV：先 source deploy/env.sh（仿真 source deploy/env.sh sim）", file=sys.stderr)
        return 2
    sim = env.startswith("sim")
    if sim and not sim_controller_running():
        print("当前是 sim 环境，但本机没有带 --sim 的 d1t_arm_ctrl 在跑：先 bash deploy/sim_start.sh", file=sys.stderr)
        return 2
    if not sim and not args.real_ok:
        print(f"当前环境 D1T_ENV='{env}' 不是 sim：加 --real-ok 才允许对真控制器回放", file=sys.stderr)
        return 2

    data = load_episode(args.root.resolve(), args.episode)
    column = data[args.column]
    q0, q1 = data[Q_TARGET_KEY][0], data[Q_TARGET_KEY][1]
    n = len(column)
    # action 列：第 k 帧发 action[k]；q_target 列：第 k 帧发 q_target[k + 2]，让 q_target[j] 在第 j 拍生效
    lead = 0 if args.column == ACTION_KEY else ACTION_LEAD
    beats = math.ceil((n - 1 - lead) / args.vel_scale) + 1
    print(f"环境 D1T_ENV='{env}'  第 {args.episode} 条：{n} 个命令，按 {args.column} 列回放，"
          f"速度 ×{args.vel_scale:g}，共 {beats} 帧", flush=True)

    arm = None
    log_f = None
    streaming = False
    exit_code = 0
    rows = []
    try:
        arm = D1Arm()
        st = arm.state()
        j6_now = st["cmd_deg"][6]
        if not math.isfinite(j6_now):
            j6_now = st["meas_deg"][6]
        print(f"当前：实测 {fmt7(st['meas_deg'])}  命令 {fmt7(st['cmd_deg'])}（J6 用 {j6_now:.2f}° 起步）", flush=True)
        print(f"起始目标 q_target[0]：{fmt7(q0)}", flush=True)

        if not sim:
            if not sys.stdin.isatty():
                print("实机回放要在终端里跑：需要按回车确认", file=sys.stderr)
                return 2
            answer = input("确认臂周围无人无物、物理急停在手边。按回车开始回放，输入 n 取消：").strip().lower()
            if answer.startswith("n"):
                print("已取消，没有发任何命令。", flush=True)
                return 0

        log_path = args.log if args.log is not None else (
            args.root / "replay" / f"ep{args.episode}-{args.column}-{time.strftime('%H%M%S')}.jsonl")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_f = log_path.open("w", encoding="utf-8")

        # ---- 起步：慢速走到录制开始时在执行的目标 q_target[0] ----
        if np.abs(np.asarray(st["meas_deg"][:6]) - q0[:6]).max() > 0.5:
            r = arm.move_joints([float(v) for v in q0[:6]], vel_dps=args.goto_vel)
            print(f"起步：J0–J5 走到起始目标，{r['duration_s']:.1f} s", flush=True)
        arm.stream_start()                            # HOLD 在当前命令角，即 q_target[0]（J6 除外）
        streaming = True
        j6, steps = float(j6_now), 0
        while abs(q0[6] - j6) > 1e-6:
            j6 += max(-J6_RAMP_DPS * 0.05, min(J6_RAMP_DPS * 0.05, q0[6] - j6))
            arm.stream_joints([float(v) for v in q0[:6]], j6_deg=j6)
            arm.wait_frame()
            steps += 1
        if steps:
            print(f"起步：J6 走到 {q0[6]:.2f}°，{steps} 帧", flush=True)

        # ---- 逐帧回放 ----
        t0 = time.monotonic()
        report_at = 0.0

        def send(target) -> None:
            arm.stream_joints([float(v) for v in target[:6]], j6_deg=float(target[6]))

        if n > 1:                                     # 录制第 1 拍生效的命令：下一帧发出，第 1 拍生效
            arm.wait_frame()
            send(q1)
        for beat in range(beats):
            index = min(int(beat * args.vel_scale) + lead, n - 1)
            arm.wait_frame()
            meas = arm.state()["meas_deg"]
            # 每拍都发：放慢时同一个命令会连发几拍，流也不断（控制器约 0.3 s 收不到流式命令会停臂）。
            # 末尾不加「没有新命令就不重复发」的特判——按 beat*vel 和 n-1 比着判的话，速度除不尽的时候
            # （0.9、0.7、0.3…）最后一拍 beat*vel 超过了 n-1、下标却正是 n-1，最后一个命令就永远发不出去
            send(column[index])
            rows.append({"k": beat, "sent": index, "t": round(time.monotonic() - t0, 4),
                         "meas": [round(float(v), 4) for v in meas]})
            log_f.write(json.dumps(rows[-1]) + "\n")
            if time.monotonic() >= report_at:
                print(f"[{time.strftime('%H:%M:%S')}] 回放 {index + 1:4d}/{n}  第 {beat:4d} 拍  "
                      f"{beat * 0.05:5.1f} s", flush=True)
                report_at = time.monotonic() + 1.0
        if args.column == ACTION_KEY:                 # 最后两个命令在第 n、n+1 拍才生效
            for _ in range(ACTION_LEAD):
                arm.wait_frame()
        arm.stream_stop()
        streaming = False
        for _ in range(5):                            # 等舵机走到最后的目标
            arm.wait_frame()
        final = arm.state()["meas_deg"]
    except KeyboardInterrupt:
        print("\nCtrl-C：停下并保持…", flush=True)
        exit_code = 130
    except (D1ArmError, RuntimeError, ValueError, OSError) as e:
        print(f"停止：{e}", file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        if arm is not None:
            try:
                if streaming and arm.state()["ctrl_state"] not in (CTRL_ESTOP, CTRL_FAULT):
                    arm.stream_stop()
                    print("已 stream_stop（臂 HOLD 在当前姿态）", flush=True)
            except D1ArmError as e:
                print(f"收尾 stream_stop 失败（看门狗约 0.3 s 也会停臂）：{e}", file=sys.stderr, flush=True)
            arm.close()
        if log_f is not None:
            log_f.close()

    if exit_code != 0 or log_f is None:
        return exit_code
    # ---- 从日志全量核对 ----
    with log_path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    checked = verify_log(rows, n, lead, args.vel_scale)
    order = "正确" if checked["in_order"] else "错乱"
    if checked["in_order"] and args.vel_scale < 1:
        order += f"（速度 ×{args.vel_scale:g}：同一个命令连发，最多 {checked['max_repeat']} 拍）"
    tail = f"；最后 {ACTION_LEAD} 个命令录制时还没生效，这里也发出去了" if args.column == ACTION_KEY else ""
    print(f"\n回放第 {args.episode} 条（{args.column} 列）：日志 {len(rows)} 帧，用时 {rows[-1]['t']:.1f} s；"
          f"{lead}–{n - 1} 里没发到的 {len(checked['missing'])} 个，顺序{order}{tail}")
    err = float(np.abs(np.asarray(final) - column[-1]).max())
    print(f"终态：命令 {fmt7(column[-1])}")
    print(f"      实测 {fmt7(final)}  最大偏差 {err:.2f}°")
    print(f"逐帧日志 → {log_path}")
    return 0 if not checked["missing"] and checked["in_order"] else 1


if __name__ == "__main__":
    sys.exit(main())
