#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""record — 示范录制器主程序。

PICO 遥操作时另开一个进程跑它：同步录下两路相机画面、7 维实测角、7 维命令角，存成 LeRobot 0.7.0
数据集。只读臂状态，不给臂发任何命令。

    TeleRobot（腕部 D435i，JPEG）─▶ TeleimagerCamera ─┐
    三星 4K SlimFit Cam（UVC）────▶ V4L2Camera ───────┼─▶ Recorder（20 Hz，跟 ArmState 帧走）
    D1Arm ────────────────────────▶ ArmSource ───────┤        ▲                        │
    TeleRobot ZMQ 55556 ──────────▶ ButtonSource ────┘  左手柄 X = 开始 / 结束，Y = 作废  ▼
                                                                             LeRobotWriter
                                                          ├─▶ <root>/（训练集）
                                                          └─▶ <root>/rejected/（作废的）

用法（上位机，录制器自己的 Python 3.12 环境；DDS 角色用 record，和遥操作的 sdk 错开）：
    source ~/.venvs/lerobot-0.7.0/bin/activate && cd ~/AI_drive_arm-public
    source deploy/env.sh real enp5s0 '' record      # 仿真：source deploy/env.sh sim '' '' record
    python tools/recorder/record.py --root ~/datasets/bottle-001
腕部画面来自 TeleRobot（bash deploy/teleop_up.sh 起的那个，不带 --no-image）。第二路相机每次打开都会锁成
手动并读回校验（拔插后相机会丢设置）：默认曝光 1250、白平衡 5000 K、对焦 0、电源频率 50 Hz，
用 --side-exposure / --side-wb / --side-focus / --side-power-line 改；--list-cameras 看它能调什么。
两路画面都是 848×480：腕部以 TeleRobot 发来的第一帧为准；第二路按 --side-width /
--side-height（默认 848×480）向相机要，相机给不出这一档就报错、不将就着录。数据集的特征按各路实际的尺寸建。
没有相机、手柄时跑通链路：加 --fake-camera --keyboard（空格 = 开始 / 结束，d = 作废）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(HERE), str(REPO_ROOT / "sdk")):
    if p not in sys.path:
        sys.path.insert(0, p)

from buttons import DEFAULT_ENDPOINT, KeyboardButtons, XrButtons  # noqa: E402
from d1t_sdk import D1Arm, D1ArmError  # noqa: E402
from lerobot_writer import CAMERAS, DEFAULT_VCODEC, CODECS, TASK, LeRobotWriter  # noqa: E402
from recorder import IDLE, RECORDING, Recorder  # noqa: E402
from sources import (HEIGHT, SIDE_DEVICE_NAME, SIDE_EXPOSURE_STEPS, TELEIMAGER_ENDPOINT, WIDTH, ArmSource,  # noqa: E402
                     FakeCamera, TeleimagerCamera, V4L2Camera, device_users, find_v4l2_device,
                     list_v4l2_devices, parse_modes, v4l2_controls, v4l2_set)

REJECTED_DIR = "rejected"
# 第二路相机的锁定值。曝光 1250（单位 100 µs）是按三星的最终机位定的：锁 625 时画面里腕部
# 暗区（灰度 ≤15）占 16.6%，1250 时只占 0.2%，工作区都不过曝，848×480 下仍是 30 fps。
SIDE_DEFAULTS = {"exposure": 1250, "wb": 5000, "focus": 0, "power_line_hz": 50}
REASON_TEXT = {
    "discard": "按了 Y", "too_long": "超过单条时长上限", "too_short": "太短，多半是误碰",
    "sync": "图像 / 关节配对超差或没配上图像", "nan": "命令角出现 NaN",
    "gap": "关节帧断档（中间漏了帧）", "interrupted": "录制被打断",
}


def fmt7(v) -> str:
    return "[" + " ".join("  nan " if v is None or not np.isfinite(v) else f"{v:6.2f}" for v in v) + "]"


def parse_ctrls(items):
    out = {}
    for item in items or ():
        name, sep, value = item.partition("=")
        if not sep or not value.lstrip("-").isdigit():
            raise ValueError(f"--side-ctrl 要写成 名字=整数，收到 {item!r}")
        out[name.strip()] = int(value)
    return out


def parse_args(argv=None):
    steps = " / ".join(map(str, SIDE_EXPOSURE_STEPS))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, nargs="?", default=None, help="数据集目录（已存在就接着往里追加）")
    ap.add_argument("--cameras", default="wrist,side",
                    help=f"录哪几路，逗号分隔，可选 {CAMERAS}（默认全录）")
    ap.add_argument("--fake-camera", action="store_true", help="不用相机，所选的每一路都出纯色帧")
    ap.add_argument("--wrist-endpoint", default=TELEIMAGER_ENDPOINT, help="TeleRobot 画面的 ZMQ 端点")
    ap.add_argument("--side-device", default=None, help="第二路相机的 /dev/videoN；不给就按 --side-name 找")
    ap.add_argument("--side-name", default=SIDE_DEVICE_NAME, help="第二路相机的名字（v4l2-ctl --list-devices 里的）")
    ap.add_argument("--side-fps", type=int, default=30, help="第二路画面的帧率（默认 %(default)s）")
    side = ap.add_argument_group("第二路相机（每次打开都重设分辨率和曝光等，并读回校验）")
    side.add_argument("--side-width", type=int, default=WIDTH,
                      help="第二路画面的宽，像素；相机给不出这一档就报错（默认 %(default)s）")
    side.add_argument("--side-height", type=int, default=HEIGHT, help="第二路画面的高，像素（默认 %(default)s）")
    side.add_argument("--side-exposure", type=int, default=SIDE_DEFAULTS["exposure"],
                      help=f"手动曝光 exposure_time_absolute（单位 100 µs）；三星 SlimFit 只认这些档位：{steps}（默认 %(default)s）")
    side.add_argument("--side-wb", type=int, default=SIDE_DEFAULTS["wb"],
                      help="白平衡色温 white_balance_temperature，K（默认 %(default)s）")
    side.add_argument("--side-focus", type=int, default=SIDE_DEFAULTS["focus"],
                      help="手动对焦 focus_absolute，0–255（默认 %(default)s）")
    side.add_argument("--side-power-line", type=int, default=SIDE_DEFAULTS["power_line_hz"],
                      help="电源频率 Hz：50 或 60（默认 %(default)s）")
    side.add_argument("--side-auto", action="store_true",
                      help="以上四项都不动，交给相机自己的自动模式（只在拿别的相机做替身测试时用）")
    side.add_argument("--side-ctrl", action="append", default=[], metavar="名字=值",
                      help="其它 v4l2 控制项，可重复；--list-cameras 查有哪些")
    ap.add_argument("--list-cameras", action="store_true", help="列出视频设备和第二路相机可调的项，然后退出")
    ap.add_argument("--keyboard", action="store_true",
                    help="不用手柄，用终端按键：空格 = 开始 / 结束，d = 作废")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="TeleRobot 的 ZMQ 遥测端点")
    ap.add_argument("--vcodec", choices=CODECS, default=DEFAULT_VCODEC,
                    help="视频编码（默认 libsvtav1；h264 文件约一半大、解码快一倍多，见 README）。同一个数据集只能一种")
    ap.add_argument("--writer-threads", type=int, default=4,
                    help="写盘时并行写临时图像的线程数（默认 4；实测比 0 快一倍）")
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--max-episode-s", type=float, default=45.0,
                    help="超过就作废（定义 #9：+X 朝向约 18 s、−X 约 30 s，上限 45 s；默认 %(default)s）")
    ap.add_argument("--min-episode-s", type=float, default=2.0, help="短于就作废，挡误碰")
    ap.add_argument("--max-pair-ms", type=float, default=25.0,
                    help="每一路的图像 / 关节时间差上限，有一帧超了整条作废（定义 #11）；0 = 不因此作废")
    ap.add_argument("--duration", type=float, default=0.0, help="跑 N 秒自动退出（0 = 一直到 Ctrl-C）")
    return ap.parse_args(argv)


def list_cameras(args) -> int:
    for card, devs in list_v4l2_devices():
        print(f"{card}  →  {' '.join(devs) or '（没有视频节点）'}")
    if args.side_device is None:
        try:
            card, device = find_v4l2_device(args.side_name)
        except RuntimeError as e:
            print(f"\n第二路相机：{e}", file=sys.stderr)
            return 1
    else:
        card, device = "(按 --side-device 指定)", args.side_device
    print(f"\n第二路相机：{card} → {device}（节点号拔插后会变；录制器每次启动都按名字重新找）")
    users = device_users(device)
    if users:
        print(f"注意：它正被这些进程开着：{users}")
    print(f"\n可调的控制项（v4l2-ctl -d {device} --list-ctrls-menus）：")
    r = subprocess.run(["v4l2-ctl", "-d", device, "--list-ctrls-menus"], capture_output=True, text=True)
    print((r.stdout or r.stderr).rstrip())
    r = subprocess.run(["v4l2-ctl", "-d", device, "--list-formats-ext"], capture_output=True, text=True)
    modes = parse_modes(r.stdout)
    table = {}                                     # (格式, 分辨率) → 帧率列表；同一档可能分成几行列出，归并
    for fmt, size, rates in modes:
        row = table.setdefault((fmt, size), [])
        row += [r for r in rates if r not in row]
    want_size, want_fps = f"{args.side_width}x{args.side_height}", f"{args.side_fps:.3f}"
    print("\n支持的格式和分辨率（每档后面是帧率，fps）：")
    for (fmt, size), rates in table.items():
        hit = fmt == "YUYV" and size == want_size
        print(f"  {fmt:<5} {size:<10} {' / '.join(rates) or '（没列帧率）'}"
              + ("   ← 录制器要的（--side-width / --side-height / --side-fps）" if hit and want_fps in rates else ""))
    yuyv = [rates for (fmt, size), rates in table.items() if fmt == "YUYV" and size == want_size]
    if not yuyv:
        print(f"\n注意：表里没有 YUYV {args.side_width}×{args.side_height}，而录制器向它要的正是这一档——按现在"
              f"的参数起录制器会在开流时报错，不会将就着录别的尺寸。用 --side-width / --side-height 改成它有的。",
              file=sys.stderr)
        return 1
    if want_fps not in yuyv[0]:
        print(f"\n注意：有 YUYV {want_size}，但帧率表里没有正好 {want_fps}（它列的是 {' / '.join(yuyv[0]) or '没有帧率'}）；"
              f"录制器仍会要 {args.side_fps:g} fps，开流后看「相机 side」那一行括号里的实际帧率。")
    return 0


def build_cameras(args) -> dict:
    names = [c.strip() for c in args.cameras.split(",") if c.strip()]
    unknown = [n for n in names if n not in CAMERAS]
    if unknown or not names:
        raise ValueError(f"--cameras 只能从 {CAMERAS} 里选，收到 {args.cameras!r}")
    off = {key: None for key in SIDE_DEFAULTS}
    side = off if args.side_auto else {
        "exposure": args.side_exposure, "wb": args.side_wb,
        "focus": args.side_focus, "power_line_hz": args.side_power_line}
    cams = {}
    for name in dict.fromkeys(names):
        if args.fake_camera:
            cams[name] = FakeCamera(name)
        elif name == "wrist":
            cams[name] = TeleimagerCamera("wrist", args.wrist_endpoint)
        elif name == "side":
            cams[name] = V4L2Camera("side", device=args.side_device, device_name=args.side_name,
                                    fps=args.side_fps, width=args.side_width, height=args.side_height,
                                    ctrls=parse_ctrls(args.side_ctrl), **side)
    return cams


def lock_side_camera(camera: V4L2Camera) -> None:
    """开流之后读一遍控制项：相机如果在开流时把它们改回去了，再设一次。
    把相机当下全部控制项的值记到 camera.controls（每条示范的日志里带一份）。"""
    want = camera.want
    for attempt in (1, 2):
        have = v4l2_controls(camera.device)
        if all(have.get(k, {}).get("value") == v for k, v in want.items()):
            break
        if attempt == 1:
            v4l2_set(camera.device, want)
    drift = [k for k, v in want.items() if have.get(k, {}).get("value") != v]
    if drift:
        raise RuntimeError(f"{camera.device} 上这些控制项设不住：{drift}"
                           f"（要的是 {want}，读到 {camera.all_controls()}）")
    camera.controls = camera.all_controls()


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list_cameras:
        return list_cameras(args)
    if args.root is None:
        print("要给 --root <数据集目录>（或用 --list-cameras 看设备）", file=sys.stderr)
        return 2
    if not 0 < args.min_episode_s < args.max_episode_s:
        print(f"--min-episode-s 要在 (0, {args.max_episode_s:g}) 内，收到 {args.min_episode_s:g}", file=sys.stderr)
        return 2
    if args.side_width <= 0 or args.side_height <= 0:
        print(f"--side-width / --side-height 要是正整数，收到 {args.side_width}×{args.side_height}", file=sys.stderr)
        return 2
    env = os.environ.get("D1T_ENV", "")
    if not env:
        print("未检测到 D1T_ENV：先 source deploy/env.sh（仿真 source deploy/env.sh sim '' '' record；"
              "实机 source deploy/env.sh real <网卡> '' record）", file=sys.stderr)
        return 2
    role = env.split()[-1] if env.split() else ""
    if role.startswith("sdk"):
        print(f"录制器不要用 sdk 角色（D1T_ENV='{env}'）：那是遥操作程序的，同一台机器上 DDS 端口会撞。"
              "改成第 4 个参数 record：source deploy/env.sh <sim|real …> '' record", file=sys.stderr)
        return 2

    print(f"环境 D1T_ENV='{env}'  数据集 {args.root}  编码 {args.vcodec}  task「{args.task}」", flush=True)
    print("本程序只读臂状态，不给臂发任何命令。", flush=True)

    arm = buttons = recorder = None
    cameras = {}
    exit_code = 0

    def log_line(rec: dict) -> None:
        with (args.root / "episodes.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    try:
        cameras = build_cameras(args)
        arm = D1Arm()
        st = arm.state()
        print(f"臂：mode {st['mode']}  实测 {fmt7(st['meas_deg'])}  命令 {fmt7(st['cmd_deg'])}", flush=True)
        arm_source = ArmSource(arm)

        for cam in cameras.values():
            if isinstance(cam, V4L2Camera):
                cam.prepare()
            cam.start()
        for cam in cameras.values():                 # 等每一路出第一帧
            deadline = time.monotonic() + 5.0
            while not cam.started and cam.error is None and time.monotonic() < deadline:
                time.sleep(0.02)
            if cam.error is not None:
                raise cam.error
            if not cam.started:
                hint = ("TeleRobot 带画面起了吗？（bash deploy/teleop_up.sh，不要加 --no-image）"
                        if isinstance(cam, TeleimagerCamera) else "相机插好了吗？被别的程序占着？（pgrep -af cam_view）")
                raise RuntimeError(f"{cam.name} 这一路 5 s 内没收到画面。{hint}")
            if isinstance(cam, V4L2Camera):
                lock_side_camera(cam)
            print(f"相机 {cam.describe()}", flush=True)
        if "side" in cameras and not args.fake_camera:
            status = cameras["side"].lock_status()
            print("第二路相机：" + "；".join(
                f"{name} {'手动' if locked else '自动'}{'' if value is None else f' {value}'}"
                for name, (locked, value) in status.items()), flush=True)
            on_auto = [name for name, (locked, _) in status.items() if not locked]
            if on_auto:
                print(f"提醒：第二路相机的{'、'.join(on_auto)}还是自动的。定义要求采集与评测期间它们不变；"
                      "不锁的话画面会随光线、距离自己变。", flush=True)

        buttons = KeyboardButtons() if args.keyboard else XrButtons(args.endpoint)
        buttons.start()

        shapes = {name: cam.size for name, cam in cameras.items()}   # 各路按自己第一帧的实际尺寸
        print("画面尺寸：" + "，".join(f"{name} {w}×{h}" for name, (h, w) in shapes.items())
              + "（宽×高）；数据集的特征按这个建，之后的帧必须一致", flush=True)
        kept = LeRobotWriter(args.root, args.vcodec, args.task, image_writer_threads=args.writer_threads)
        rejected = LeRobotWriter(args.root / REJECTED_DIR, args.vcodec, args.task,
                                 image_writer_threads=args.writer_threads)
        recorder = Recorder(arm_source, cameras, buttons, args.max_episode_s, args.min_episode_s,
                            args.max_pair_ms)
        key_help = ("终端键盘：空格 = 开始 / 结束，d = 作废" if args.keyboard
                    else "左手柄：X = 开始 / 结束，Y = 作废")
        kept.warmup(shapes)
        print(f"起止按键 {key_help}", flush=True)
        print(f"已有：训练集 {kept.n_episodes} 条，作废区 {rejected.n_episodes} 条。"
              f"单条上限 {args.max_episode_s:g} s，每路配对差上限 {args.max_pair_ms:g} ms。", flush=True)

        def pair_text(episode) -> str:
            return " / ".join(f"{c} {episode.max_pair_ms(c):5.1f}" for c in cameras) + " ms"

        def handle(result) -> None:
            nonlocal gaps_at_start
            kind, episode, reason = result
            baseline = gaps_at_start or {c: cam.gaps for c, cam in cameras.items()}
            gaps_at_start = None
            if len(episode) == 0:
                print(f"作废（{REASON_TEXT[reason]}）：一帧都没录到，不存", flush=True)
                return
            # 只算这一条录制期间的：必须在写盘之前取数（写盘的几秒钟里取帧线程会丢旧帧，不算在头上）
            cam_gaps = {c: cameras[c].gaps - baseline[c] for c in cameras}
            dropped0 = recorder.dropped_at_start or {}
            cam_dropped = {c: getattr(cameras[c], "n_dropped", 0) - dropped0.get(c, 0) for c in cameras}
            lost = {c: n for c, n in cam_gaps.items() if n}
            note = f"，相机丢帧 {lost}" if lost else ""
            stale = {c: n for c, n in cam_dropped.items() if n}
            if stale:                                   # 取帧线程没跟上、自己丢掉的旧帧（按路）
                note += f"，取帧线程丢弃旧帧 {stale}"
            estimate = 2 + len(episode) * len(cameras) * 0.015
            print(f"[{time.strftime('%H:%M:%S')}] 写盘中（{len(episode)} 帧 × {len(cameras)} 路，"
                  f"约 {estimate:.0f} s；这期间不响应按键）…", flush=True)
            info = (kept if kind == "save" else rejected).save_episode(episode)
            where = "训练集" if kind == "save" else f"{REJECTED_DIR}/"
            text = (f"已保存 第 {info['episode_index']} 条：{info['frames']} 帧 {info['duration_s']:.1f} s，"
                    f"配对最大差 {pair_text(episode)}，写盘 {info['save_s']:.1f} s{note} → {where}"
                    if kind == "save" else
                    f"作废（{REASON_TEXT[reason]}）：{info['frames']} 帧 {info['duration_s']:.1f} s，"
                    f"配对最大差 {pair_text(episode)}{note} → 存入 {where}第 {info['episode_index']} 条")
            print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)
            log_line({"wall": time.strftime("%Y-%m-%d %H:%M:%S"), "where": where,
                      "episode_index": info["episode_index"], "reason": reason,
                      "frames": info["frames"], "duration_s": round(info["duration_s"], 3),
                      "max_pair_ms": {c: round(episode.max_pair_ms(c), 3) for c in cameras},
                      "save_s": round(info["save_s"], 3), "bytes": info["bytes"],
                      "cam_gaps": cam_gaps, "vcodec": args.vcodec, "env": env,
                      "cam_dropped": cam_dropped,
                      "cameras": {c: ({"fake": True} if isinstance(cameras[c], FakeCamera) else
                                      {"endpoint": getattr(cameras[c], "endpoint", None),
                                       "device": getattr(cameras[c], "device", None),
                                       "controls": getattr(cameras[c], "controls", None)})
                                  for c in cameras},
                      "buttons": "keyboard" if args.keyboard else "xr"})

        t0 = time.monotonic()
        report_at = 0.0
        gaps_at_start = None                     # 本条开录时各路相机的累计丢帧数
        while args.duration <= 0 or time.monotonic() - t0 < args.duration:
            try:
                arm_source.wait_frame(1.0)
            except D1ArmError as e:
                result = recorder.interrupt()
                if result is not None:
                    handle(result)
                raise RuntimeError(f"臂状态帧断了：{e}") from e
            if recorder.state == RECORDING and gaps_at_start is None:
                gaps_at_start = {c: cam.gaps for c, cam in cameras.items()}
                recorder.dropped_at_start = {c: getattr(cam, "n_dropped", 0) for c, cam in cameras.items()}
            result = recorder.step()
            if result is not None:
                handle(result)
                continue
            if recorder.last_error:
                print(f"[{time.strftime('%H:%M:%S')}] 不开录：{recorder.last_error}", flush=True)
                recorder.last_error = ""
            now = time.monotonic()
            if now >= report_at:
                if recorder.state == RECORDING and len(recorder.episode):
                    ep = recorder.episode
                    head = f"录制中 {ep.duration_s:6.1f} s / {len(ep):4d} 帧  配对最大差 {pair_text(ep)}"
                else:
                    key = "空格" if args.keyboard else "左手柄 X"
                    head = (f"待机：按 {key} 开始   已保存 {recorder.n_kept} 条，"
                            f"作废 {recorder.n_rejected} 条")
                src = "键盘" if args.keyboard else ("手柄 LIVE " if buttons.live else "手柄 STALE")
                fps = "  ".join(f"{c} {cam.fps:4.1f} fps" for c, cam in cameras.items())
                print(f"[{time.strftime('%H:%M:%S')}] {head}  |  {fps}  |  {src}", flush=True)
                report_at = now + 1.0
    except KeyboardInterrupt:
        print("\nCtrl-C：退出中…", flush=True)
    except (D1ArmError, RuntimeError, ValueError, OSError) as e:
        print(f"停止：{e}", file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        if recorder is not None:
            if recorder.state == RECORDING:
                result = recorder.interrupt()
                if result is not None and len(result[1]):
                    try:
                        handle(result)
                    except Exception as e:  # 收尾失败不掩盖真正的退出原因
                        print(f"收尾：被打断的那条没能存进 {REJECTED_DIR}/：{e}", file=sys.stderr, flush=True)
            dropped = {c: getattr(cam, "n_dropped", 0) for c, cam in cameras.items() if getattr(cam, "n_dropped", 0)}
            print(f"已停止：保存 {recorder.n_kept} 条，作废 {recorder.n_rejected} 条。"
                  + (f"取帧线程丢弃旧帧 {dropped}（线程没跟上才会发生）" if dropped else ""), flush=True)
        for obj in (buttons, *cameras.values()):
            if obj is not None:
                obj.stop()
        if arm is not None:
            arm.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
