#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_dataset — 验收命令 1：用 LeRobot 0.7.0 加载数据集，打印帧数、时长，画 7 维 state 与 action 的关节曲线。

    python tools/recorder/check_dataset.py <数据集目录> [--no-frames]

做四件事：
  1. 加载：LeRobotDataset 读回，打印格式版本、fps、条数、帧数、时长、特征、编码、磁盘占用；
  2. 关节曲线 → <root>/check_dataset.png：左列 7 个关节的 observation.state（实测），右列同 7 个关节的
     action（命令），单位度；每条示范一条线，横轴是条内时间；
  3. 抽帧解码 → <root>/check_dataset_frames.png：每条、每路相机抽首 / 中 / 末三帧（最多前 5 条），核对形状
     和像素范围后拼成一张图；--no-frames 跳过；
  4. 数值体检：state / action / q_target 里有没有 NaN；逐帧核对 action[j] = q_target[j+2]（数据集的时间关系，
     见 README）；本拍在执行的命令角与实测角的最大差。
退出码 0 = 加载成功、有帧、抽到的帧都解得出来、没有 NaN、action 与 q_target 对得上。
"""
from __future__ import annotations

import argparse
import importlib.metadata
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lerobot_writer import (ACTION_KEY, IMAGE_PREFIX, Q_TARGET_KEY, STATE_KEY, T_ARM_KEY, image_key,  # noqa: E402
                            t_cam_key, load_dataset)
from recorder import ACTION_LEAD  # noqa: E402

STILL_TOL_DEG = 1.0             # 条首 / 条尾「静止」= 各关节命令离第一帧 / 最后一帧都不超过这么多
MIN_HEAD_S, MIN_TAIL_S = 0.0, 1.5   # 条尾静止不足 1.5 s 的列出来重录；条首不要求
SHOW_EPISODES = 5               # 抽帧图里最多画几条（每条每路抽首 / 中 / 末三帧）
CJK_FONTS = ("Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback", "WenQuanYi Zen Hei",
             "Microsoft YaHei", "PingFang SC", "Hiragino Sans GB")


def still_seconds(a: np.ndarray, fps: float, tol: float = STILL_TOL_DEG) -> tuple:
    """一条示范的命令（帧×7）→ (条首静止秒数, 条尾静止秒数)：从头 / 从尾数，各关节离第一帧 / 最后一帧都在 tol 以内的帧数。"""
    head = np.abs(a - a[0]).max(1) > tol
    tail = np.abs(a - a[-1]).max(1) > tol
    n_head = int(np.argmax(head)) if head.any() else len(a)
    n_tail = int(np.argmax(tail[::-1])) if tail.any() else len(a)
    return n_head / fps, n_tail / fps


def mb(n: float) -> str:
    return f"{n / 1e6:.2f} MB"


def dir_size(root: Path, glob: str) -> int:
    return sum(p.stat().st_size for p in root.glob(glob) if p.is_file())


def use_cjk_font(plt) -> str:
    """图里有中文。有中文字体就用它（上位机自带 Noto Sans CJK SC），没有就还是 matplotlib 的默认字体。"""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_FONTS:
        if name in have:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return ""


def to_uint8(img) -> np.ndarray:
    """LeRobot 给的是 torch 浮点 (3, H, W)、范围 [0, 1] → uint8 (H, W, 3)。"""
    return (img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="数据集目录")
    ap.add_argument("--no-frames", action="store_true", help="不解码抽帧（只加载、画曲线）")
    args = ap.parse_args(argv)
    root = args.root.resolve()

    t0 = time.perf_counter()
    try:
        ds = load_dataset(root)
    except (FileNotFoundError, RuntimeError) as e:      # 不是数据集 / 训练集里没有条目：一句话，不是一屏 traceback
        print(e, file=sys.stderr)
        return 1
    t_load = time.perf_counter() - t0
    t_dec = t0
    info = ds.meta.info                  # DatasetInfo：用属性访问，别当字典下标
    features = info.features
    hf = ds.hf_dataset
    n_frames, n_episodes, fps = len(ds), ds.num_episodes, ds.fps
    print(f"数据集 {root}")
    print(f"  LeRobot {importlib.metadata.version('lerobot')}  格式 {info.codebase_version}  fps {fps}"
          f"  robot_type {info.robot_type}  加载 {t_load:.2f} s")
    print(f"  条数 {n_episodes}  帧数 {n_frames}  时长 {n_frames / fps:.2f} s")
    print(f"  任务：{ds.meta.tasks.index.tolist()}")

    vbytes, dbytes = dir_size(root, "videos/**/*.mp4"), dir_size(root, "data/**/*.parquet")
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    secs = n_frames / fps
    cameras = sorted(key[len(IMAGE_PREFIX):] for key in features if key.startswith(IMAGE_PREFIX))
    print(f"  相机 {len(cameras)} 路：{'、'.join(cameras)}")
    print("  特征：")
    for key, ft in features.items():
        if key.startswith(IMAGE_PREFIX):
            vi = ft.get("info", {})
            print(f"    {key:<28} {ft['dtype']} {tuple(ft['shape'])}  编码 {vi.get('video.codec')}"
                  f"（crf {vi.get('video.crf')}，preset {vi.get('video.preset')}，"
                  f"{vi.get('video.pix_fmt')}，关键帧间隔 {vi.get('video.g')}）")
        elif key in (STATE_KEY, ACTION_KEY, Q_TARGET_KEY, T_ARM_KEY) or key.startswith("timestamp_cam_"):
            note = {ACTION_KEY: f"  看到第 j 帧之后发出的命令 = q_target[j+{ACTION_LEAD}]（训练用）",
                    Q_TARGET_KEY: "  控制器上报的原始命令角（审计、逐帧复现用；不是观测）",
                    STATE_KEY: "  J0–J5 实测 URDF 角 + J6 实测舵机角（度）"}.get(key, "")
            print(f"    {key:<28} {ft['dtype']} {tuple(ft['shape'])}{note}")
    print(f"  磁盘占用：视频 {mb(vbytes)}，数据 {mb(dbytes)}，合计 {mb(total)}"
          f"（每秒 {total / secs / 1e6 if secs else 0:.3f} MB）")

    ep = np.asarray(hf["episode_index"])
    fi = np.asarray(hf["frame_index"])
    state = np.asarray(hf[STATE_KEY], np.float64)
    action = np.asarray(hf[ACTION_KEY], np.float64)
    q_target = np.asarray(hf[Q_TARGET_KEY], np.float64)
    if n_frames == 0:
        print("没有帧")
        return 1
    lengths = [int((ep == e).sum()) for e in range(n_episodes)]
    print("  每条：" + "；".join(f"{e}: {n} 帧 {n / fps:.2f} s" for e, n in enumerate(lengths)))
    contiguous = all(np.array_equal(fi[ep == e], np.arange(lengths[e])) for e in range(n_episodes))

    # ---- 4. 数值体检 ----
    nan = {name: int(np.isnan(a).sum()) for name, a in (("state", state), ("action", action), ("q_target", q_target))}
    # 时间关系：每一条里 action[j] 应当等于 q_target[j + ACTION_LEAD]（最后 ACTION_LEAD 帧的 q_target 没有对应的 action）
    gaps = [np.abs(action[sel][:-ACTION_LEAD] - q_target[sel][ACTION_LEAD:]).max()
            for sel in (np.flatnonzero(ep == e) for e in range(n_episodes)) if int(sel.sum()) > ACTION_LEAD]
    paired = max(gaps) if gaps else float("nan")
    err = np.abs(q_target - state)
    worst = np.unravel_index(int(np.argmax(err)), err.shape)
    print(f"  NaN：" + "，".join(f"{k} {v} 个" for k, v in nan.items()))
    print(f"  action[j] = q_target[j+{ACTION_LEAD}] 逐帧核对：最大差 {paired:.2e}°"
          f"（{'一致' if gaps and paired < 1e-4 else '不一致'}）")
    print(f"  q_target（本拍在执行的命令）与实测角的最大差 {err.max():.2f}°（第 {int(ep[worst[0]])} 条 J{worst[1]}）")
    paired_ok = bool(gaps) and paired < 1e-4
    still = [still_seconds(action[ep == e], fps) for e in range(n_episodes) if (ep == e).any()]
    short = [(e, h, t) for e, (h, t) in enumerate(still) if h < MIN_HEAD_S or t < MIN_TAIL_S]
    if still:
        hs, ts_ = np.array(still).T
        print(f"  条首静止 中位 {np.median(hs):.1f} s、条尾静止 中位 {np.median(ts_):.1f} s（命令离首 / 末帧 ≤ {STILL_TOL_DEG:g}°；"
              f"要求条首 ≥ {MIN_HEAD_S:g} s、条尾 ≥ {MIN_TAIL_S:g} s）")
        print("  静止不足、建议重录：" + ("无" if not short else
              "；".join(f"第 {e + 1:02d} 条（序号 {e}，尾 {t:.1f} s）" for e, h, t in short))
              + ("。要重录就把「序号」写进 bad_episodes.txt，一行一个" if short else ""))

    # ---- 2. 关节曲线 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    font = use_cjk_font(plt)
    ts = np.asarray(hf["timestamp"])
    fig, axes = plt.subplots(7, 2, figsize=(12, 15), sharex="col")
    for j in range(7):
        for col, name in enumerate(("observation.state（实测）", f"action（实线）= 看到本帧后发的命令；q_target（点线）= 本拍在执行的")):
            ax = axes[j, col]
            for e in range(n_episodes):
                sel = ep == e
                fade = 0.35 + 0.65 / max(1, n_episodes) ** 0.5
                ax.plot(ts[sel], (state if col == 0 else action)[sel, j], lw=0.8, alpha=fade)
                if col == 1:
                    ax.plot(ts[sel], q_target[sel, j], ":", lw=0.7, alpha=fade)
            ax.set_ylabel(f"J{j}（°）")
            if j == 0:
                ax.set_title(name)
            if j == 6:
                ax.set_xlabel("条内时间（s）")
    fig.suptitle(f"{root.name}：{n_episodes} 条 {n_frames} 帧 {secs:.1f} s（J0–J5 URDF 角，J6 舵机角）")
    fig.tight_layout()
    curve_path = root / "check_dataset.png"
    fig.savefig(curve_path, dpi=110)
    plt.close(fig)
    print(f"  关节曲线 → {curve_path}" + (f"（字体 {font}）" if font else "（没找到中文字体，图里的中文会显示成方框）"))

    # ---- 3. 抽帧解码 ----
    ok = n_frames > 0 and not any(nan.values()) and contiguous and paired_ok
    if not args.no_frames:
        t_dec = time.perf_counter()
        shows = min(n_episodes, SHOW_EPISODES)
        picks = []                                        # (条, 帧下标)
        for e in range(shows):
            idx = np.flatnonzero(ep == e)
            picks += [int(idx[0]), int(idx[len(idx) // 2]), int(idx[-1])]
        tiles, bad, lo, hi = {c: [] for c in cameras}, [], 255, 0
        for i in picks:                                   # ds[i] 一次把各路都解出来
            try:
                item = ds[i]
                for c in cameras:
                    img = to_uint8(item[image_key(c)])
                    ch, h, w = features[image_key(c)]["shape"]   # 元数据记 (C, H, W)，解出来是 (H, W, C)
                    if img.shape != (h, w, ch):
                        bad.append((c, i, f"形状 {img.shape}"))
                        continue
                    tiles[c].append((i, img))
                    lo, hi = min(lo, int(img.min())), max(hi, int(img.max()))
            except Exception as ex:
                bad.append(("all", i, f"{type(ex).__name__}: {ex}"))
        n_ok = sum(len(v) for v in tiles.values())
        n_want = len(picks) * len(cameras)
        print(f"  抽帧解码：{n_want} 帧（{len(picks)} 个时刻 × {len(cameras)} 路）里解出 {n_ok} 帧，"
              f"用时 {time.perf_counter() - t_dec:.1f} s" + ("" if not bad else f"；失败 {len(bad)}：{bad[:3]}"))
        if n_ok:
            print(f"  像素范围（解出的帧）：{lo}–{hi}")
            cols = 3 * len(cameras)
            fig, axes = plt.subplots(shows, cols, figsize=(3.0 * cols, 2.35 * shows + 0.4), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            for c, camera in enumerate(cameras):
                for k, (i, img) in enumerate(tiles[camera]):
                    ax = axes[k // 3, 3 * c + k % 3]
                    ax.imshow(img)
                    ax.set_title(f"{camera}  第 {int(ep[i])} 条 帧 {int(fi[i])}（t={ts[i]:.2f} s）", fontsize=8)
            fig.suptitle(f"{root.name}：每条、每路的首 / 中 / 末三帧")
            fig.tight_layout()
            frame_path = root / "check_dataset_frames.png"
            fig.savefig(frame_path, dpi=100)
            plt.close(fig)
            print(f"  抽帧图 → {frame_path}")
        ok = ok and not bad and n_ok == n_want

    print(f"结论：{'通过' if ok else '不通过'}"
          + ("" if ok else "（没帧、有 NaN、帧号不连续、action 和 q_target 对不上，或有帧解不出来）"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
