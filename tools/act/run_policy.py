#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_policy — 用训好的 ACT 模型逐拍给臂发关节命令。

    python tools/act/run_policy.py <checkpoint 目录> [--sim] [--max-s 45] [--fake-camera]
    python tools/act/run_policy.py <checkpoint 目录> --real-ok [--goto-ready] [--n-action-steps 10]

用法（上位机，推理环境：source ~/.venvs/lerobot-0.7.0-cu130/bin/activate && cd ~/AI_drive_arm-public）：
  仿真：另一个终端先 bash deploy/sim_start.sh；这里 source deploy/env.sh sim '' '' sdk
  实机：source deploy/env.sh real <网卡> '' sdk；操作者在场、物理急停在手边才跑
  角色用 sdk（和回放一样）：遥操作不在跑的时候才轮到它给臂发命令。

每拍（跟 ArmState 帧，20 Hz）：取 7 维实测角和两路最新画面 → 策略给 7 维命令 → 过两道闸 →
stream_joints(action[:6], j6_deg=action[6])。两路相机、实测角的来源和预处理同录制器（tools/recorder/sources.py）：
腕部 D435i 自己直接打开（tools/act/wrist_camera.py，像素处理同 TeleRobot 发给录制器的那条路；不用再起
TeleRobot——只有显式给了 --wrist-endpoint 才沿用它的画面），第二路每次打开都重设并读回锁定值；图像进网络前的换算用
LeRobot 自己的 prepare_observation_for_inference（uint8 RGB → float32 /255 → CHW → 加 batch 维），再过 checkpoint 里存的归一化。

起步前：臂要在准备位 0,-40,60,0,30,0、夹爪全开附近（--ready-tol），差得远就拒绝；--goto-ready 先走到准备位并
张开夹爪。安全检查同 replay.py：仿真要 D1T_ENV 以 sim 开头且本机有带 --sim 的控制器；实机要 --real-ok 并在终端按回车
确认；Ctrl-C / 到时 / 被闸拦下 → stream_stop。
一条跑完（到 --max-s、命令保持、被闸拦下）：打印结果，然后提示「先托住瓶子。按回车：原地松开夹爪，然后回准备位；
输入 n 保持不动」——两步各带到位校验。Ctrl-C 结束、控制器 ESTOP / FAULT 时不提示（臂留在当前命令上）。--no-release 关掉提示。

动作块：LeRobot ACT 默认一次预测 chunk_size=100 步、执行 n_action_steps=100 步（推理一次闭眼 5 s）。这里是推理端
配置：--n-action-steps 改成每 N 拍推理一次（默认 10 = 0.5 s）；--temporal-ensemble M 开时间集成（每拍都推理，
n_action_steps 自动设成 1）。默认值和理由见 README。

推理慢过一拍（50 ms）：SDK 每帧照发最新目标，所以那一拍控制器收到的是上一条命令；下一拍到点再用新观测推理。
日志里按拍间隔能看出漏了几拍（汇总里「少了 N 拍」）。单次推理超过 --max-infer-ms 就停。

每次运行写逐帧日志（实测角、命令角、推理耗时、画面年龄）到 --log-dir（默认 <checkpoint>/runs/）：
  policy-<时分秒>.jsonl       每拍一行
  policy-<时分秒>.summary.json 配置 + 汇总（汇总一律从 jsonl 全量算）
  python tools/act/run_policy.py --summarize <jsonl>   重新从日志算一遍汇总

退出码：0 = 正常结束（到 --max-s，或命令保持 --hold-s）；1 = 被闸拦下 / 控制器停 / 出错；130 = Ctrl-C。
--info 只打印 checkpoint 的配置；--bench N 只量单帧推理耗时（打印 torch.cuda.is_available()）。都不连臂、不开相机。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(HERE), str(HERE.parent / "recorder"), str(REPO_ROOT / "sdk")):
    if p not in sys.path:
        sys.path.insert(0, p)

import policy_loop as pl  # noqa: E402
from d1t_sdk import D1Arm, D1ArmError  # noqa: E402
from d1t_sdk._common import CTRL_STATE_NAMES  # noqa: E402
from lerobot_writer import CAMERAS  # noqa: E402  （相机名的固定顺序：先导入它，离线模式设在 LeRobot 之前）
from record import SIDE_DEFAULTS, build_cameras, lock_side_camera  # noqa: E402  （只读复用：相机怎么建、怎么锁）
from replay import sim_controller_running  # noqa: E402  （只读复用：仿真安全检查）
from sources import (HEIGHT, SIDE_DEVICE_NAME, TELEIMAGER_ENDPOINT, WIDTH, ArmSource,  # noqa: E402
                     V4L2Camera)
import wrist_camera as wc  # noqa: E402  （腕部相机直开：像素处理同 TeleRobot → 录制器）
import hand_detector as hd  # noqa: E402
import handover as ho  # noqa: E402

IMAGE_PREFIX = "observation.images."
DEFAULT_N_ACTION_STEPS = 10                 # 每 10 拍（0.5 s）推理一次；理由见 README「动作块怎么执行」


# ---- checkpoint 和策略 ----
LAST = Path("checkpoints") / "last" / "pretrained_model"


def resolve_checkpoint(path: Path) -> Path:
    """接受几种写法：train.sh 的输出目录、lerobot-train 的输出目录、checkpoints/last（或某个步数目录）、
    pretrained_model 目录。→ 放 model.safetensors 的那一层。"""
    path = Path(path).expanduser()
    for cand in (path, path / "pretrained_model", path / LAST, path / "lerobot-train" / LAST):
        if (cand / "model.safetensors").is_file():
            return cand.resolve()
    raise SystemExit(f"{path} 里找不到 model.safetensors：要给 train.sh 的输出目录、里面的 lerobot-train/、"
                     "checkpoints/last，或 pretrained_model/")


def image_features(cfg) -> dict:
    """checkpoint 的图像输入 {相机名: (高, 宽)}，如 {"side": (480, 848), "wrist": (480, 848)}。"""
    return {key[len(IMAGE_PREFIX):]: tuple(int(v) for v in ft.shape[1:])
            for key, ft in cfg.input_features.items() if key.startswith(IMAGE_PREFIX)}


class PolicyRunner:
    """LeRobot ACT 和它的预处理 / 后处理：观测 → 7 维命令（度）。
    队列空、真跑了网络的那一拍返回耗时（毫秒）；从动作块队列里取的那一拍返回 None。"""

    def __init__(self, policy, preprocessor, postprocessor):
        self.policy, self.preprocessor, self.postprocessor = policy, preprocessor, postprocessor
        self.device = str(policy.config.device)
        self.image_keys = list(policy.config.image_features)        # 顺序 = 训练时进网络的顺序
        self.queued = 0

    @property
    def n_action_steps(self) -> int:
        return int(self.policy.config.n_action_steps)

    def image_shapes(self) -> dict:
        """{相机名: (高, 宽)}，和 checkpoint 的图像输入一致。"""
        return {key[len(IMAGE_PREFIX):]: tuple(int(v) for v in ft.shape[1:]) for key, ft in
                self.policy.config.input_features.items() if key.startswith(IMAGE_PREFIX)}

    def reset(self):
        self.policy.reset()                   # 清掉上一次运行剩下的动作块
        self.queued = 0

    def prepare(self, images: dict, state7):
        """实时帧 → 网络的输入批（已归一化、在设备上）。images = {相机名: uint8[高,宽,3] RGB}。
        换算用 LeRobot 自己的推理入口 prepare_observation_for_inference（lerobot/common/control_utils.py）：
        numpy uint8[高,宽,3] → 上设备 → float32/255 → CHW → 加 batch 维；再过 checkpoint 里存的归一化。
        test_preprocess.py 拿数据集读出来的张量逐元素比过这条路。"""
        import torch
        from lerobot.policies.utils import prepare_observation_for_inference

        observation = {key: images[key[len(IMAGE_PREFIX):]] for key in self.image_keys}
        observation["observation.state"] = np.asarray(state7, np.float32)
        with torch.inference_mode():
            observation = prepare_observation_for_inference(observation, torch.device(self.device))
            return self.preprocessor(observation)

    def act(self, observation) -> np.ndarray:
        """网络的输入批 → 7 维命令（度，已反归一化）。"""
        from lerobot.processor import policy_output_to_transition, transition_to_policy_action
        import torch

        with torch.inference_mode():
            action = self.policy.select_action(observation)
            action = self.postprocessor(transition_to_policy_action(policy_output_to_transition(action)))
        out = action.squeeze(0).cpu().numpy().astype(np.float64)
        self.queued = int(self.policy.count_queued_actions())
        return out

    def __call__(self, images: dict, state7) -> tuple:
        ran = self.queued == 0                # 队列空 → 这一拍要跑网络（时间集成时队列恒空，每拍都跑）
        t0 = time.perf_counter()
        out = self.act(self.prepare(images, state7))
        return out, (time.perf_counter() - t0) * 1000.0 if ran else None


def load_policy(ckpt: Path, device=None, n_action_steps=None, temporal_ensemble=None):
    """→ (PolicyRunner, 信息字典)。n_action_steps / temporal_ensemble 是推理端的改动：先改配置再建模型。"""
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import get_policy_class

    cfg = PreTrainedConfig.from_pretrained(ckpt)              # 读 config.json；设备不可用时它自己会退回 CPU 并告警
    if cfg.type != "act":
        raise SystemExit(f"{ckpt} 是 {cfg.type} 策略，这里只支持 ACT")
    if device:
        cfg.device = device
    saved = {"n_action_steps": int(cfg.n_action_steps), "temporal_ensemble_coeff": cfg.temporal_ensemble_coeff}
    if temporal_ensemble is not None:
        cfg.temporal_ensemble_coeff = float(temporal_ensemble)
        cfg.n_action_steps = 1                               # LeRobot 0.7.0：开了时间集成 n_action_steps 必须是 1
    elif n_action_steps is not None:
        cfg.n_action_steps = int(n_action_steps)
    if not 1 <= cfg.n_action_steps <= cfg.chunk_size:
        raise SystemExit(f"--n-action-steps 要在 1…chunk_size（{cfg.chunk_size}）内，收到 {cfg.n_action_steps}")
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
    # ↑ 同 make_policy 的预训练分支（lerobot/policies/factory.py：「加载预训练策略并按需覆盖配置，比如推理期
    #   才定的超参」）。不直接调 make_policy：它要 dataset 元数据或仿真环境来推特征，而这里特征全在 config.json 里，
    #   推理不该依赖训练数据集还在不在。
    policy.eval()
    overrides = {"device_processor": {"device": str(policy.config.device)},   # 同 lerobot-eval：设备跟着策略走
                 "rename_observations_processor": {"rename_map": {}}}
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=cfg, pretrained_path=ckpt,
                                                           preprocessor_overrides=overrides)
    runner = PolicyRunner(policy, preprocessor, postprocessor)
    info = {"checkpoint": str(ckpt), "device": runner.device, "chunk_size": int(cfg.chunk_size),
            "n_action_steps": int(cfg.n_action_steps), "saved": saved,
            "temporal_ensemble_coeff": cfg.temporal_ensemble_coeff, "images": image_features(cfg),
            "params": sum(p.numel() for p in policy.parameters()),
            "use_amp": bool(getattr(cfg, "use_amp", False))}
    return runner, info


def action_range(preprocessor):
    """checkpoint 里存的示范命令角范围 (min[7], max[7])；没有就 None。软限位从它来。"""
    for step in getattr(preprocessor, "steps", []):
        stats = getattr(step, "stats", None)
        if isinstance(stats, dict) and isinstance(stats.get("action"), dict) \
                and "min" in stats["action"] and "max" in stats["action"]:
            return np.asarray(stats["action"]["min"], np.float64).reshape(-1), np.asarray(stats["action"]["max"], np.float64).reshape(-1)
    return None


def print_info(runner, info) -> None:
    print(f"checkpoint：{info['checkpoint']}")
    print(f"策略：ACT，chunk_size {info['chunk_size']}，n_action_steps {info['n_action_steps']}"
          f"（checkpoint 里存的是 {info['saved']['n_action_steps']}），时间集成 "
          + (f"{info['temporal_ensemble_coeff']:g}" if info["temporal_ensemble_coeff"] is not None else "关")
          + f"；参数 {info['params'] / 1e6:.1f}M；设备 {info['device']}")
    print("图像输入：" + "，".join(f"{name} {w}×{h}" for name, (h, w) in info["images"].items())
          + "（宽×高），进网络顺序 " + " → ".join(k[len(IMAGE_PREFIX):] for k in runner.image_keys))
    rng = action_range(runner.preprocessor)
    if rng is not None:
        print("示范里命令角的范围（软限位基准）：" + " ".join(
            f"J{i}[{lo:.1f},{hi:.1f}]" for i, (lo, hi) in enumerate(zip(*rng))))


# ---- 进程检查（只读 /proc）----
def processes_matching(pattern: bytes) -> list:
    """命令行里含 pattern 的进程 → ["pid 命令行"]（不含自己）。"""
    out = []
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit() or int(pid_dir.name) == os.getpid():
            continue
        try:
            raw = (pid_dir / "cmdline").read_bytes()
        except OSError:
            continue
        if pattern in raw:
            out.append(f"{pid_dir.name} {raw.replace(b'\0', b' ').decode(errors='replace').strip()[:140]}")
    return out


def teleop_running() -> list:
    """正在跑的遥操作进程（python 跑着 pico_teleop.py；编辑器开着这个文件不算）。"""
    return [line for line in processes_matching(b"pico_teleop.py") if "python" in line.split(" ", 1)[1]]


def telerobot_camera_running() -> list:
    """TeleRobot 的相机进程（python -m teleimager.server）。它开着的时候 D435i 被它占着，推理就没法自己直开。"""
    return [line for line in processes_matching(b"teleimager.server") if "python" in line.split(" ", 1)[1]]


def default_log_dir(ckpt: Path) -> Path:
    """日志放训练输出目录下的 runs/：<输出目录>/lerobot-train/checkpoints/<步数>/pretrained_model → <输出目录>/runs；
    单独拷出来的 checkpoint 目录（操作者带回上位机的那种）→ 它自己下面的 runs/。"""
    if ckpt.name == "pretrained_model" and ckpt.parent.parent.name == "checkpoints":
        out = ckpt.parents[2]                      # lerobot-train 的输出目录
        if out.parent.name == "lerobot-train":
            out = out.parent                       # train.sh 的输出目录
        return out / "runs"
    return ckpt / "runs"


# ---- 相机（第二路：建法和锁定值同 record.py；腕部：默认自己直开 D435i）----
def add_camera_args(ap) -> None:
    g = ap.add_argument_group("相机（第二路的默认值和 tools/recorder/record.py 完全相同；腕部默认直开 D435i）")
    g.add_argument("--fake-camera", action="store_true", help="不用相机，两路都出纯色帧（只配合仿真）")
    g.add_argument("--wrist-endpoint", default=None, metavar="端点",
                   help="沿用旧路径：腕部画面取自 TeleRobot 的 ZMQ 端点（如 tcp://127.0.0.1:55555）。"
                        "不给（默认）就自己打开 D435i，不需要起 TeleRobot")
    g.add_argument("--wrist-device", default=None, help="腕部相机的 /dev/videoN；不给就按 --wrist-name 找")
    g.add_argument("--wrist-name", default=wc.WRIST_DEVICE_NAME, help="腕部相机的名字（默认 %(default)s）")
    g.add_argument("--wrist-fps", type=int, default=wc.FPS, help="腕部画面的帧率（默认 %(default)s）")
    g.add_argument("--wrist-width", type=int, default=wc.WIDTH, help="腕部画面的宽（默认 %(default)s）")
    g.add_argument("--wrist-height", type=int, default=wc.HEIGHT, help="腕部画面的高（默认 %(default)s）")
    g.add_argument("--side-device", default=None, help="第二路相机的 /dev/videoN；不给就按 --side-name 找")
    g.add_argument("--side-name", default=SIDE_DEVICE_NAME, help="第二路相机的名字（默认 %(default)s）")
    g.add_argument("--side-fps", type=int, default=30, help="第二路画面的帧率（默认 %(default)s）")
    g.add_argument("--side-width", type=int, default=WIDTH, help="第二路画面的宽（默认 %(default)s）")
    g.add_argument("--side-height", type=int, default=HEIGHT, help="第二路画面的高（默认 %(default)s）")
    g.add_argument("--side-exposure", type=int, default=SIDE_DEFAULTS["exposure"],
                   help="手动曝光 exposure_time_absolute（默认 %(default)s；三星只认档位）")
    g.add_argument("--side-wb", type=int, default=SIDE_DEFAULTS["wb"], help="白平衡色温 K（默认 %(default)s）")
    g.add_argument("--side-focus", type=int, default=SIDE_DEFAULTS["focus"], help="手动对焦（默认 %(default)s）")
    g.add_argument("--side-power-line", type=int, default=SIDE_DEFAULTS["power_line_hz"],
                   help="电源频率 Hz（默认 %(default)s）")
    g.add_argument("--side-auto", action="store_true", help="第二路的曝光 / 白平衡 / 对焦不动，交给相机自动（只做替身测试）")


def wrist_direct(args, names) -> bool:
    """腕部这一路要不要自己打开：要腕部画面、没给 --wrist-endpoint、不是假相机。"""
    return "wrist" in names and not args.fake_camera and not args.wrist_endpoint


def start_cameras(args, want: dict) -> dict:
    """建两路相机并等第一帧；尺寸必须和 checkpoint 的图像输入一致。先腕部后第二路（同录制器）。
    腕部默认自己直开 D435i（wrist_camera.WristDirectCamera）；给了 --wrist-endpoint 才用录制器的 TeleimagerCamera
    （record.build_cameras，只读复用）。第二路照 record.py：建法、锁定值、开流后读回校验都不变。"""
    names = [c for c in CAMERAS if c in want] or list(want)
    direct = wrist_direct(args, names)
    args.cameras = ",".join(n for n in names if not (direct and n == "wrist"))
    args.side_ctrl = []                                # 本脚本没有 --side-ctrl；build_cameras 读它（只读复用）
    built = build_cameras(args) if args.cameras else {}
    cameras = {}
    for name in names:
        if name == "wrist" and direct:
            cameras[name] = wc.WristDirectCamera("wrist", device=args.wrist_device, device_name=args.wrist_name,
                                                 fps=args.wrist_fps, width=args.wrist_width, height=args.wrist_height)
        else:
            cameras[name] = built[name]
    try:
        for cam in cameras.values():
            if isinstance(cam, (V4L2Camera, wc.WristDirectCamera)):
                cam.prepare()                          # 找设备、看有没有被占、设控制项：不对就在开流之前报
            cam.start()
        for cam in cameras.values():
            deadline = time.monotonic() + 5.0
            while not cam.started and cam.error is None and time.monotonic() < deadline:
                time.sleep(0.02)
            if cam.error is not None:
                raise cam.error
            if not cam.started:
                if isinstance(cam, wc.WristDirectCamera):
                    hint = "相机插好了吗？（v4l2-ctl --list-devices；被占着的话 prepare 那一步就报了）"
                elif cam.name == "wrist":
                    hint = ("TeleRobot 带画面起了吗？只有显式给了 --wrist-endpoint 才走 TeleRobot 的画面；默认是自己直开 D435i"
                            "（把 --wrist-endpoint 去掉）")
                else:
                    hint = "相机插好了吗？被别的程序占着？（pgrep -af cam_view）"
                raise RuntimeError(f"{cam.name} 这一路 5 s 内没收到画面。{hint}")
            if isinstance(cam, V4L2Camera):
                lock_side_camera(cam)
            elif isinstance(cam, wc.WristDirectCamera):
                cam.verify_controls()
            print(f"相机 {cam.describe()}", flush=True)
            if isinstance(cam, wc.WristDirectCamera):
                print("腕部相机控制项：" + " ".join(f"{k}={v}" for k, v in cam.controls.items())
                      + f"（只设了 {'、'.join(cam.want)}，同 TeleRobot；其余是相机自己的默认值）", flush=True)
        for name, (h, w) in want.items():
            if name not in cameras:
                raise RuntimeError(f"checkpoint 要 {name} 这一路画面，但现在没有建这一路相机")
            if tuple(cameras[name].size) != (h, w):
                fix = ("腕部直开：--wrist-width / --wrist-height；经 TeleRobot 时由它的 camera.image_shape 定" if name == "wrist"
                       else "第二路：--side-width / --side-height")
                raise RuntimeError(f"{name} 的画面是 {cameras[name].size[1]}×{cameras[name].size[0]}，训练时是 "
                                   f"{w}×{h}：尺寸对不上，不能推理（{fix}）")
        side = cameras.get("side")
        if isinstance(side, V4L2Camera):
            status = side.lock_status()
            print("第二路相机：" + "；".join(f"{k} {'手动' if locked else '自动'}{'' if v is None else f' {v}'}"
                                        for k, (locked, v) in status.items()), flush=True)
            on_auto = [k for k, (locked, _) in status.items() if not locked]
            if on_auto:
                print(f"提醒：第二路相机的{'、'.join(on_auto)}还是自动的，和录制时不一致。", flush=True)
    except BaseException:
        for cam in cameras.values():
            cam.stop()
        raise
    return cameras


# ---- 起步 ----
class Cancelled(Exception):
    """终端里回答了 n：这一步（复位 / 策略接管 / 收尾）什么都没发，正常退出。"""


def confirm(sim: bool, text: str) -> None:
    """实机要终端回车确认（回答 n 抛 Cancelled；不在终端里跑直接退出码 2）；仿真直接放行。
    参数是 sim：这里参数写反过、实机不确认就放行——test_run_policy_main.py 盯着。"""
    if sim:
        return
    if not sys.stdin.isatty():
        print("实机要在终端里跑：需要按回车确认", file=sys.stderr)
        raise SystemExit(2)
    if input(text).strip().lower().startswith("n"):
        raise Cancelled


DEFAULT_SETTLE_S = 3.0                 # 运动指令返回后，等实测到位最多这么久
READY_SKIP_CMD_DEG = 0.5    # 命令角 J0–J5 离准备位都在这以内，
READY_SKIP_MEAS_DEG = 2.0   # 且实测 J0–J5 在这以内（负载轴实测比命令低约 1°）、J6 离全开在这以内 → 已在准备位


def goto_ready(arm, sim: bool, vel_dps: float, tol_deg: float = pl.READY_TOL_DEG, settle_s: float = DEFAULT_SETTLE_S) -> None:
    """走到准备位、张开夹爪（J0–J5 用 move_joints，J6 用 gripper）。实机先回车确认。
    夹爪没张开（夹着上一轮的瓶子）：同收尾，先原地张开、再回准备位（release_and_home）。
    已在准备位、夹爪全开（命令角和实测角都对得上，即上一轮收尾回来的）：什么都不发，也不问。"""
    st = arm.state()
    confirmed = False
    if st["ctrl_state"] == pl.CTRL_RELEASED:
        # 刚上电 / park 之后：臂失力停在折叠位。锁在当前实测姿态（不动），再照常走到准备位；这一次回车两步都算
        print(f"臂失力（RELEASED，多半是刚上电或 park 后的折叠位）：实测 {pl.fmt7(st['meas_deg'])}", flush=True)
        confirm(sim, "确认臂靠自身架在原处（没人托着）、周围无人无物、物理急停在手边。按回车：锁在当前姿态，然后走到准备位；输入 n 取消：")
        arm.lock_all()
        deadline = time.monotonic() + 3.0
        while arm.state()["ctrl_state"] == pl.CTRL_RELEASED and time.monotonic() < deadline:
            arm.wait_frame(1.0)
        st = arm.state()
        print(f"已锁住：状态 {CTRL_STATE_NAMES.get(st['ctrl_state'], st['ctrl_state'])}", flush=True)
        confirmed = True
    block = pl.motion_blocker(st["ctrl_state"])
    if block:
        raise RuntimeError(block)
    meas = np.asarray(st["meas_deg"], np.float64)
    if not np.isfinite(meas).all():
        raise RuntimeError("实测角里有 NaN（该轴失力或还没收到状态）：先确认臂已锁住")
    print(f"当前：状态 {CTRL_STATE_NAMES.get(st['ctrl_state'], st['ctrl_state'])}  实测 {pl.fmt7(meas)}", flush=True)
    print(f"准备位：{pl.READY_Q_DEG}，夹爪全开 {pl.grip_open_deg():.1f}°", flush=True)
    cmd = np.asarray(st["cmd_deg"], np.float64)
    ready = np.asarray(pl.READY_Q_DEG)
    if (np.isfinite(cmd[:6]).all() and np.abs(cmd[:6] - ready).max() <= READY_SKIP_CMD_DEG
            and np.abs(meas[:6] - ready).max() <= READY_SKIP_MEAS_DEG and meas[6] >= pl.grip_open_deg() - READY_SKIP_MEAS_DEG):
        print("已在准备位、夹爪全开（上一轮收尾回来的）：不复位，跳过这次确认", flush=True)
        return
    if meas[6] < pl.grip_open_deg() - 0.5:
        # 夹爪没张开（多半夹着上一轮的瓶子）：同收尾，先原地张开、再回准备位，不带着瓶子走
        print("夹爪没张开（可能夹着瓶子）：先原地张开夹爪，再回准备位", flush=True)
        release_and_home(arm, {}, sim, vel_dps, tol_deg, settle_s)
        time.sleep(0.5)
        return
    if not confirmed:
        confirm(sim, "确认臂周围无人无物、物理急停在手边。按回车：走到准备位；输入 n 取消：")
    if np.abs(meas[:6] - np.asarray(pl.READY_Q_DEG)).max() > 0.5:
        r = arm.move_joints(list(pl.READY_Q_DEG), vel_dps=vel_dps)
        print(f"J0–J5 走到准备位，{r['duration_s']:.1f} s", flush=True)
    if meas[6] < pl.grip_open_deg() - 0.5:
        r = arm.gripper(70)
        print(f"夹爪张开到 70 mm（J6 {r['j6_deg']:.1f}°），{r['duration_s']:.1f} s", flush=True)
    time.sleep(0.5)


# ---- 一条跑完之后：松爪、回准备位 ----
RELEASE_REASONS = pl.NORMAL_END + ("jump", "limit", "nan", "slow", "error")
"""这些结束方式之后提示松爪、回准备位：到 --max-s、命令保持、被闸拦下、循环里出错。
不提示的：Ctrl-C（interrupt）、控制器 ESTOP / FAULT（ctrl）——臂留在当前命令上，保持原来的做法。"""
RELEASE_PROMPT = "先托住瓶子。按回车：原地松开夹爪，然后回准备位；输入 n 保持不动："


def grip_not_open(meas7, tol_deg) -> str | None:
    """J6 实测离全开不到 tol_deg → None；否则返回差在哪（实测角里有 NaN 也算没到位）。"""
    now = float(np.asarray(meas7, np.float64)[6])
    if np.isfinite(now) and now >= pl.grip_open_deg() - tol_deg:
        return None
    return f"J6 实测 {now:.1f}°，全开是 {pl.grip_open_deg():.1f}°"


def joints_off_ready(meas7, tol_deg) -> str | None:
    """J0–J5 实测都在准备位的 tol_deg 以内 → None；否则返回差在哪。"""
    meas = np.asarray(meas7, np.float64)
    off = [(pl.JOINTS[i], meas[i] - pl.READY_Q_DEG[i]) for i in range(6)
           if not np.isfinite(meas[i]) or abs(meas[i] - pl.READY_Q_DEG[i]) > tol_deg]
    return None if not off else "J0–J5 离准备位超过 {:g}°：".format(tol_deg) + "、".join(f"{j} {d:+.1f}°" for j, d in off)


def wait_arrived(arm, check, timeout_s: float) -> str:
    """运动指令返回后等舵机走到位：每帧查一次 check(实测角)（None = 到位）。到位返回 ""；到 timeout_s 秒还没到位，
    返回 check 的说明，不再等——舵机是被什么挡住了，再等下去它只会一直顶着目标出力。"""
    deadline = time.monotonic() + timeout_s
    while True:
        problem = check(arm.state()["meas_deg"])
        if problem is None:
            return ""
        if time.monotonic() >= deadline:
            return problem
        arm.wait_frame(1.0)


def open_gripper_checked(arm, grip: dict, tol_deg: float, settle_s: float) -> list:
    """原地张开夹爪并做实测到位校验（J0–J5 保持命令角）。"""
    st = arm.state()
    block = pl.motion_blocker(st["ctrl_state"])
    if block:
        raise RuntimeError(block)
    t0 = time.monotonic()
    meas = np.asarray(st["meas_deg"], np.float64)
    grip["moved"] = bool(np.isfinite(meas[6]) and meas[6] < pl.grip_open_deg() - 0.5)
    if grip["moved"]:
        r = arm.gripper(70)
        grip["command_s"] = round(float(r["duration_s"]), 2)
    problem = wait_arrived(arm, lambda m: grip_not_open(m, tol_deg), settle_s)
    now = arm.state()["meas_deg"]
    grip.update({"arrived": problem == "", "j6_deg": round(float(now[6]), 2), "waited_s": round(time.monotonic() - t0, 2)})
    if problem:
        raise RuntimeError(f"夹爪没有张到位：{problem}（指令后等了 {settle_s:g} s）。不再回准备位，臂 HOLD 在当前命令上")
    print(("① 夹爪张开到全开" if grip["moved"] else "① 夹爪已经全开，不动")
          + f"：J6 实测 {now[6]:.1f}°（全开 {pl.grip_open_deg():.1f}°）", flush=True)
    return now


def goto_ready_checked(arm, home: dict, vel_dps: float, tol_deg: float, settle_s: float) -> list:
    """J0–J5 回准备位（J6 保持当前命令角）并做实测到位校验。"""
    st = arm.state()
    block = pl.motion_blocker(st["ctrl_state"])
    if block:
        raise RuntimeError(block)
    now = st["meas_deg"]
    t0 = time.monotonic()
    home["moved"] = bool(np.abs(np.asarray(now, np.float64)[:6] - np.asarray(pl.READY_Q_DEG)).max() > 0.5)
    if home["moved"]:
        r = arm.move_joints(list(pl.READY_Q_DEG), vel_dps=vel_dps)
        home["command_s"] = round(float(r["duration_s"]), 2)
    problem = wait_arrived(arm, lambda m: joints_off_ready(m, tol_deg), settle_s)
    now = arm.state()["meas_deg"]
    home.update({"arrived": problem == "", "waited_s": round(time.monotonic() - t0, 2)})
    if problem:
        raise RuntimeError(f"没有回到准备位：{problem}（指令后等了 {settle_s:g} s）。臂 HOLD 在当前命令上")
    print(f"② J0–J5 回到准备位（{vel_dps:g}°/s）：实测 {pl.fmt7(now)}", flush=True)
    return now


def release_and_home(arm, out: dict, sim: bool, vel_dps: float, tol_deg: float, settle_s: float) -> None:
    """一条跑完之后：回车确认 → ①原地张开夹爪 → ②J0–J5 回准备位。过程和结果记进 out（写 summary.json）。
    回答 n 抛 Cancelled（这时还什么都没发）。

    超时有两层：运动指令本身有时限（d1t_sdk：进不了 STREAMING 约 3 s 报错；总时长不超过轨迹时长 + 40 s）；指令返回后
    最多再等 settle_s s，实测还差 tol_deg 以上就停、不做下一步（到位校验）。停了臂 HOLD 在当前命令上。
    Ctrl-C 打断这里和打断策略一样：臂停在当前命令上（看门狗约 0.3 s）。"""
    st = arm.state()
    block = pl.motion_blocker(st["ctrl_state"])
    if block:
        raise RuntimeError(block)
    print(f"臂 HOLD 在：实测 {pl.fmt7(st['meas_deg'])}", flush=True)
    confirm(sim, RELEASE_PROMPT)
    out.update({"answer": "回车", "gripper": {}, "home": None})
    open_gripper_checked(arm, out["gripper"], tol_deg, settle_s)
    out["home"] = {}
    goto_ready_checked(arm, out["home"], vel_dps, tol_deg, settle_s)
    print("已复位：臂 HOLD 在准备位、夹爪全开。", flush=True)


# ---- 一条跑完之后（--put-back）：把这一轮的命令倒着走一遍，瓶子放回原处 ----
PUT_BACK_SLOW = 1                      # 倒放每两条命令之间插几步：1 = 原速（原路径本来就过了闸），2 = 0.5 倍速
PUT_BACK_STILL_DEG = 0.5               # 结尾各关节命令变化都小于它的那段（保持不动）不倒放
PUT_BACK_PROMPT = ("先确认架子在原处、原来那个槽是空的。按回车：把这一轮的命令倒着走一遍（慢 {slow} 倍，1 = 原速），"
                   "瓶子放回原处、在原处张开夹爪，再回准备位；输入 n 保持不动：")


def reverse_path(cmds, slow: int = PUT_BACK_SLOW, still_deg: float = PUT_BACK_STILL_DEG) -> np.ndarray:
    """这一轮实际发出的 7 维命令（按拍）→ 倒放路径：去掉结尾保持不动的那段，倒序，相邻两条之间线性插 slow 步。
    第一条 = 最后发出的命令（臂现在 HOLD 的地方），最后一条 = 第 1 拍的命令（准备位附近、夹爪全开）。"""
    c = np.asarray(cmds, np.float64)
    if c.ndim != 2 or c.shape[1] != 7 or len(c) == 0:
        raise ValueError("没有可倒放的命令")
    end = len(c)
    while end > 1 and np.abs(c[end - 2] - c[-1]).max() < still_deg:
        end -= 1
    c = c[:end][::-1]
    if len(c) == 1:
        return c
    steps = [a + (b - a) * (k / slow) for a, b in zip(c[:-1], c[1:]) for k in range(slow)]
    return np.vstack(steps + [c[-1]])


def put_back(arm, cmds, out: dict, sim: bool, vel_dps: float, tol_deg: float, settle_s: float,
             slow: int = PUT_BACK_SLOW, ask_confirm: bool = True) -> None:
    """倒放这一轮的命令（流式，跟 ArmState 帧）：沿原路把瓶子放回去，J6 在当初夹紧的地方张开；走完再回准备位。
    回答 n 抛 Cancelled（什么都没发）。Ctrl-C / 出错：stream_stop，臂 HOLD 在当前命令上。"""
    st = arm.state()
    block = pl.motion_blocker(st["ctrl_state"])
    if block:
        raise RuntimeError(block)
    path = reverse_path(cmds, slow)
    step = float(np.abs(np.diff(path, axis=0)).max()) if len(path) > 1 else 0.0
    print(f"倒放：{len(path)} 拍，约 {len(path) * 0.05:.1f} s；单拍命令变化最大 {step:.2f}°；"
          f"终点 {pl.fmt7(path[-1])}", flush=True)
    if ask_confirm:
        confirm(sim, PUT_BACK_PROMPT.format(slow=slow))
    out.update({"answer": "回车" if ask_confirm else "自动", "beats": int(len(path)), "max_step_deg": round(step, 2), "done_beats": 0})
    arm.stream_start()
    try:
        for i, q in enumerate(path):
            arm.wait_frame(1.0)
            block = pl.motion_blocker(arm.state()["ctrl_state"])
            if block:
                raise RuntimeError(f"倒放第 {i} 拍：{block}")
            arm.stream_joints([float(v) for v in q[:6]], j6_deg=float(q[6]))
            out["done_beats"] = i + 1
    finally:
        arm.stream_stop()
    print(f"① 倒放走完：实测 {pl.fmt7(arm.state()['meas_deg'])}", flush=True)
    if grip_not_open(arm.state()["meas_deg"], 0.5):     # 第 1 拍的命令夹爪可能已经开始合：补张到全开
        arm.gripper(70)
    problem = wait_arrived(arm, lambda m: grip_not_open(m, tol_deg), settle_s)
    if problem:
        raise RuntimeError(f"倒放走完夹爪没张开：{problem}。不再回准备位，臂 HOLD 在当前命令上")
    now = np.asarray(arm.state()["meas_deg"], np.float64)
    if np.abs(now[:6] - np.asarray(pl.READY_Q_DEG)).max() > 0.5:
        arm.move_joints(list(pl.READY_Q_DEG), vel_dps=vel_dps)
    problem = wait_arrived(arm, lambda m: joints_off_ready(m, tol_deg), settle_s)
    out["home"] = problem == ""
    if problem:
        raise RuntimeError(f"没有回到准备位：{problem}。臂 HOLD 在当前命令上")
    print(f"② 回到准备位（{vel_dps:g}°/s）：实测 {pl.fmt7(arm.state()['meas_deg'])}", flush=True)


def make_hand_detector(endpoint: str, stale_s: float):
    """构造异步手检测客户端（独立函数便于单测替换）。"""
    client = hd.HandDetectorClient(endpoint, stale_s=stale_s)
    return ho.AsyncHandDetector(client, stale_s=stale_s)


def freeze_gc() -> int:
    """加载完模型后做一次完整回收，再把现有的对象全部冻结（之后第 2 代回收只扫新对象）。返回冻结的对象数。
    实测：不冻结的话堆里有约 48 万个对象，一次第 2 代回收 104 ms，每 100 次推理左右赶上一次，
    比一拍还长；冻结后 120 次推理最大 20.1 ms（附录 A 的 bench.out）。"""
    import gc

    gc.collect()
    gc.freeze()
    return gc.get_freeze_count()


# ---- 单帧推理耗时（验收用：不连臂、不开相机）----
BENCH_MODES = (            # (说明, 两次推理的起始间隔秒)。按真实节奏量：连着满载不是真实工况（见最后一档的说明）
    ("每拍推理一次（--temporal-ensemble 的节奏，间隔 50 ms）", pl.BEAT_S),
    ("每 10 拍推理一次（默认 --n-action-steps 10 的节奏，间隔 0.5 s）", 10 * pl.BEAT_S),
    ("连着不停地跑，只作参考（笔记本 GPU 持续满载会触到功耗墙：上位机那块 5060 上限 45 W，"
     "空闲之后头几秒每次 80 ms 上下，真实运行里不会这样）", 0.0),
)


def bench(runner, n: int) -> int:
    """按真实节奏量单帧推理耗时：每个节奏 n 次（先热 5 次，头一次含 CUDA 初始化，都不计入），打印
    torch.cuda.is_available() 和各节奏的 p50 / p90 / p99 / 最大。喂的是全零画面：只量耗时，不看输出。"""
    import torch

    images = {name: np.zeros((h, w, 3), np.uint8) for name, (h, w) in runner.image_shapes().items()}
    state = list(pl.READY_Q_DEG) + [pl.grip_open_deg()]
    on_gpu = runner.device.startswith("cuda")
    print(f"torch {torch.__version__} | torch.cuda.is_available(): {torch.cuda.is_available()} | 推理设备 {runner.device}")
    if torch.cuda.is_available() and not on_gpu:
        print("提醒：这台机器有 CUDA，但策略在 CPU 上（加 --device cuda）", flush=True)
    sync = torch.cuda.synchronize if on_gpu else (lambda: None)

    def once() -> float:
        runner.reset()                                # 清掉策略内部的动作块队列：这一拍一定跑网络
        sync()
        t0 = time.perf_counter()
        runner(images, state)
        sync()                                        # GPU 上要等它算完
        return (time.perf_counter() - t0) * 1000.0

    for _ in range(5):
        once()
    n_frozen = freeze_gc()                             # 同主程序：不然每 100 次左右会被一次垃圾回收卡 100 ms
    for label, period in BENCH_MODES:
        times = []
        next_t = time.perf_counter()
        for _ in range(n):
            next_t += period                          # 按起始时刻定节奏：推理自己占的时间不算在间隔里
            times.append(round(once(), 3))
            pause = next_t - time.perf_counter()
            if pause > 0:
                time.sleep(pause)
        stats = pl.percentiles(times)
        print(f"{label}：{len(times)} 次，p50 {stats['p50']:.2f} ms，p90 {stats['p90']:.2f} ms，"
              f"p99 {stats['p99']:.2f} ms，最大 {stats['max']:.2f} ms；超过 50 ms 的 "
              f"{sum(1 for t in times if t > pl.BEAT_MS)} 次", flush=True)
    print(f"（加载模型后冻结了 {n_frozen} 个常驻对象，推理不会被第 2 代垃圾回收卡住）")
    return 0


# ---- 汇总从日志重算 ----
def summarize_file(path: Path) -> int:
    """从逐帧 jsonl 重算汇总。结束方式、闸拦下的细节不在逐帧日志里，看同目录的 summary.json。"""
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    print(f"日志 {path}：{len(rows)} 行（逐帧日志里只有拍数据；结束方式看同目录的 summary.json）")
    print(pl.format_summary({"summary": pl.summarize(rows), "reason": None, "trip": None, "error": None,
                             "final": None}))
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, nargs="?", default=None,
                    help="训练输出目录 / checkpoints/last / pretrained_model 目录")
    ap.add_argument("--sim", action="store_true", help="声明这次是对 --sim 控制器跑（仍按 D1T_ENV 核对）")
    ap.add_argument("--real-ok", action="store_true", help="确认允许对非 sim 环境发命令（实机用，还要按回车确认）")
    ap.add_argument("--max-s", type=float, default=45.0, help="一条的上限秒数，到了正常结束（默认 %(default)s）")
    ap.add_argument("--goto-ready", action="store_true", help="起步前走到准备位并张开夹爪（实机同样要回车确认）")
    ap.add_argument("--goto-vel", type=float, default=82.0, help="复位 / 收尾回准备位时 J0–J5 的关节速度 °/s（默认 %(default)s；控制器上限 100）")
    ap.add_argument("--ready-tol", type=float, default=pl.READY_TOL_DEG,
                    help="起步时离准备位 / 夹爪全开的最大偏差 °（默认 %(default)s）")
    act = ap.add_argument_group("动作块怎么执行（推理端配置，不改训练超参）")
    act.add_argument("--n-action-steps", type=int, default=DEFAULT_N_ACTION_STEPS,
                     help="每 N 拍推理一次，其余拍从动作块队列里取（默认 %(default)s = 0.5 s；"
                          "LeRobot 默认是 100 = 5 s）")
    act.add_argument("--temporal-ensemble", type=float, default=None, metavar="M",
                     help="开时间集成（LeRobot 的 temporal_ensemble_coeff，原论文用 0.01）：每拍都推理，n_action_steps 自动设 1")
    gate = ap.add_argument_group("两道闸（阈值见 README；基准数用 data_stats.py 从数据集算）")
    gate.add_argument("--max-step-deg", type=float, default=pl.DEFAULT_MAX_STEP_DEG,
                      help="跳变闸：任一关节单拍命令变化超过它就停（默认 %(default)s）")
    gate.add_argument("--soft-margin", type=float, default=pl.DEFAULT_SOFT_MARGIN_DEG,
                      help="软限位：示范范围各外扩这么多 °（默认 %(default)s）")
    gate.add_argument("--limit-tol", type=float, default=pl.DEFAULT_LIMIT_TOL_DEG,
                      help="软限位就是硬限位的那一侧（夹爪全开、J3 / J4 / J5 贴限位），命令最多允许超这么多 ° 并夹回硬限位；"
                           "再多就停（默认 %(default)s）")
    end = ap.add_argument_group("结束条件")
    end.add_argument("--hold-s", type=float, default=pl.DEFAULT_HOLD_S,
                     help="命令连续保持不动这么久就算一条结束（默认 %(default)s；0 = 不判，只看 --max-s）")
    end.add_argument("--hold-deg", type=float, default=pl.DEFAULT_HOLD_DEG,
                     help="「不动」= 窗口内每个关节命令的极差小于它 °（默认 %(default)s）")
    end.add_argument("--min-s", type=float, default=pl.DEFAULT_MIN_S, help="开跑不满这么久不判保持（默认 %(default)s）")
    end.add_argument("--max-infer-ms", type=float, default=pl.DEFAULT_MAX_INFER_MS,
                     help="单次推理超过它就停（默认 %(default)s）")
    fin = ap.add_argument_group("收尾（一条跑完之后）")
    fin.add_argument("--no-release", action="store_true",
                     help="结束后不提示松爪、回准备位（保持原来：臂 HOLD 在最后一条命令上）")
    fin.add_argument("--put-back", action="store_true",
                     help="结束后不松爪：把这一轮的命令倒着走一遍，瓶子放回原处、原处张开夹爪，再回准备位")
    fin.add_argument("--put-back-slow", type=int, default=PUT_BACK_SLOW, metavar="N",
                     help="倒放慢 N 倍（相邻两条命令之间插 N 步；默认 %(default)s = 原速）")
    fin.add_argument("--settle-s", type=float, default=DEFAULT_SETTLE_S,
                     help="松爪 / 回准备位：运动指令返回后，等实测到位最多这么久（默认 %(default)s）")
    fin.add_argument("--handover", action="store_true",
                     help="摆正停住后原地递交给人（动态找瓶；拉一下/盖住/回车松爪；超时自动倒放回架）")
    fin.add_argument("--handover-config", type=Path, default=None,
                     help="递交配置 JSON（可选；不给用全默认参数）")
    fin.add_argument("--hand-detector", default=hd.DEFAULT_ENDPOINT,
                     help="检测服务 TCP 端点（默认 %(default)s）")
    fin.add_argument("--handover-timeout", type=float, default=None,
                     help="覆盖配置里的等接水超时秒数（默认读配置，通常 30）")
    fin.add_argument("--pull-enabled", action="store_true", default=None,
                     help="开启条件 A（拉一下松爪）；默认关 = log_only 只记录拉力特征不触发")
    fin.add_argument("--no-side-handover", action="store_true",
                     help="递交阶段不使用侧相机/检测器，仅用条件 A + 回车兜底")
    fin.add_argument("--sim-fake-pull-s", type=float, default=None,
                     help="仅仿真测试用：等接水开始 N 秒后向 J6 注入假拉力特征（实机拒绝）")
    run = ap.add_argument_group("运行")
    run.add_argument("--device", default=None, help="cuda / cpu；不给就用 checkpoint 里存的（不可用时退回 CPU）")
    run.add_argument("--warmup", type=int, default=5, help="起步前先空跑几次推理热身（默认 %(default)s）")
    run.add_argument("--log-dir", type=Path, default=None, help="逐帧日志目录（默认 <checkpoint>/runs/）")
    run.add_argument("--info", action="store_true", help="只打印 checkpoint 的配置，不连臂、不开相机")
    run.add_argument("--bench", type=int, default=None, metavar="N",
                     help="只量单帧推理耗时（按真实节奏：每拍一次、每 10 拍一次、连跑参考，各 N 次；先热 5 次）然后退出，"
                          "不连臂、不开相机")
    run.add_argument("--summarize", type=Path, default=None, help="从一份逐帧 jsonl 重算汇总，然后退出")
    add_camera_args(ap)
    return ap.parse_args(argv)


def check_environment(args):
    """连臂之前的环境检查，放在加载模型之前（便宜的先做：不对就马上退出，不用等几秒）。
    → (D1T_ENV, 是否仿真, DDS 角色, 问题)；问题不是 None 就该以退出码 2 退出、什么都不发。"""
    env = os.environ.get("D1T_ENV", "")
    if not env:
        return env, False, "", "未检测到 D1T_ENV：先 source deploy/env.sh（仿真 source deploy/env.sh sim '' '' sdk）"
    sim = env.startswith("sim")
    role = env.split()[-1] if env.split() else ""
    if role.split("/")[0] in ("ctrl", "0"):
        return env, sim, role, "角色不能用 ctrl：那是控制器自己的 ParticipantIndex。用 sdk：source deploy/env.sh … sdk"
    if sim and not sim_controller_running():
        return env, sim, role, "当前是 sim 环境，但本机没有带 --sim 的 d1t_arm_ctrl 在跑：先 bash deploy/sim_start.sh"
    if not sim:
        if args.sim:
            return env, sim, role, f"给了 --sim，但当前环境 D1T_ENV='{env}' 不是 sim：不跑"
        if not args.real_ok:
            return env, sim, role, f"当前环境 D1T_ENV='{env}' 不是 sim：加 --real-ok 才允许对真控制器发命令"
    if args.fake_camera and not sim:
        return env, sim, role, "--fake-camera 只配合仿真：对真控制器不能拿纯色帧推理"
    if args.wrist_endpoint is None and not args.fake_camera:
        telerobot = telerobot_camera_running()           # 便宜的先查：它在跑，腕部相机就没法自己直开（正式的检查在开相机那一步）
        if telerobot:
            return env, sim, role, ("TeleRobot 的相机进程还开着，腕部相机（D435i）被它占着。推理不用 TeleRobot，画面是自己直开的："
                                    "先停掉它（在起它的终端按 Ctrl-C）；要沿用它的画面就加 --wrist-endpoint "
                                    f"{TELEIMAGER_ENDPOINT}：\n" + "\n".join("  " + line for line in telerobot))
    if args.put_back_slow < 1:
        return env, sim, role, "--put-back-slow 至少是 1"
    if not args.settle_s >= 0:
        return env, sim, role, "--settle-s 不能是负数"
    teleop = teleop_running()
    if teleop:
        return env, sim, role, ("遥操作 pico_teleop 还在跑，两个程序不能同时给臂发命令。先停遥操作"
                                "（tmux kill-session -t teleop）：\n" + "\n".join("  " + line for line in teleop))
    if not args.max_s > 0:
        return env, sim, role, "--max-s 要大于 0"
    if args.handover:
        if args.put_back or args.no_release:
            return env, sim, role, "--handover 不能与 --put-back 或 --no-release 同时使用"
        if args.sim_fake_pull_s is not None:
            if not sim:
                return env, sim, role, "--sim-fake-pull-s 只配合仿真：对真控制器不允许注入假拉力"
            if args.sim_fake_pull_s < 0:
                return env, sim, role, f"--sim-fake-pull-s 不能为负，收到 {args.sim_fake_pull_s}"
        try:
            if not args.no_side_handover:
                hd.parse_endpoint(args.hand_detector)
            if args.handover_config is not None:
                ho.load_config(args.handover_config)
        except (FileNotFoundError, ValueError) as e:
            return env, sim, role, f"--handover 配置检查未通过：{e}"
        if args.handover_timeout is not None and not (args.handover_timeout > 0):
            return env, sim, role, f"--handover-timeout 须大于 0，收到 {args.handover_timeout}"
    elif args.sim_fake_pull_s is not None and not sim:
        return env, sim, role, "--sim-fake-pull-s 只配合仿真"
    return env, sim, role, None


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.summarize is not None:
        return summarize_file(args.summarize)
    if args.checkpoint is None:
        print("要给 <checkpoint 目录>（或用 --summarize <jsonl>）", file=sys.stderr)
        return 2
    view_only = args.info or args.bench is not None       # 只看配置 / 只量耗时：不连臂，也不改 checkpoint 的 n_action_steps
    env, sim, role, problem = (("", False, "", None) if view_only else check_environment(args))
    if problem is not None:
        print(problem, file=sys.stderr)
        return 2
    ckpt = resolve_checkpoint(args.checkpoint)
    runner, info = load_policy(ckpt, args.device, None if view_only else args.n_action_steps,
                               args.temporal_ensemble)
    print_info(runner, info)
    if args.info:
        return 0
    if args.bench is not None:
        return bench(runner, max(1, args.bench))

    handover_cfg = None
    if args.handover:
        handover_cfg = (ho.load_config(args.handover_config) if args.handover_config is not None
                        else ho.HandoverConfig())
        if not args.no_side_handover and "side" not in info["images"]:
            print("--handover 需要侧面相机（side），但 checkpoint 不含该图像输入（或加 --no-side-handover 仅用条件 A + 回车）",
                  file=sys.stderr)
            return 2
        overrides = {}
        if args.handover_timeout is not None:
            overrides["wait_timeout_s"] = float(args.handover_timeout)
        if args.pull_enabled:
            overrides["pull_enabled"] = True
        if overrides:
            handover_cfg = dataclasses.replace(handover_cfg, **overrides)

    n_frozen = freeze_gc()                  # 常驻对象冻结：推理不会被一次第 2 代垃圾回收卡住 100 ms
    rng = action_range(runner.preprocessor)
    soft = (pl.soft_limits_from_range(rng[0], rng[1], args.soft_margin) if rng is not None and rng[0].shape == (7,)
            else None)
    gates = pl.SafetyGates(args.max_step_deg, soft, args.limit_tol)
    print(f"环境 D1T_ENV='{env}'（{'仿真' if sim else '实机'}，DDS 角色 {role}）；已冻结 {n_frozen} 个常驻对象", flush=True)
    print("两道闸：" + gates.describe().replace("\n", "；"), flush=True)
    if soft is None:
        print("提醒：checkpoint 里没有示范命令角的范围，软限位退回关节硬限位", flush=True)

    arm, cameras, log_f, preview = None, {}, None, None
    exit_code = 1
    try:
        cameras = start_cameras(args, info["images"])
        if args.handover and not args.no_side_handover and not sim:
            preview = hd.SidePreview(args.hand_detector, cameras["side"], "准备中")
        arm = D1Arm()
        st = arm.state()
        print(f"臂：状态 {CTRL_STATE_NAMES.get(st['ctrl_state'], st['ctrl_state'])}  实测 {pl.fmt7(st['meas_deg'])}  "
              f"命令 {pl.fmt7(st['cmd_deg'])}", flush=True)
        if args.goto_ready:
            goto_ready(arm, sim, args.goto_vel, args.ready_tol, args.settle_s)
            st = arm.state()
            print(f"复位后：实测 {pl.fmt7(st['meas_deg'])}", flush=True)
        bad = pl.motion_blocker(st["ctrl_state"]) or pl.ready_error(st["meas_deg"], args.ready_tol)
        if bad:
            print(f"拒绝起步：{bad}" + ("" if args.goto_ready else "（加 --goto-ready 先复位）"), file=sys.stderr, flush=True)
            return 1

        # ---- 热身：头几次推理含 CUDA 预热，不计入 ----
        arm_source = ArmSource(arm)
        times = []
        for _ in range(args.warmup):
            images = {name: cam.latest()[0] for name, cam in cameras.items()}
            _, ms = runner(images, st["meas_deg"])
            runner.reset()                    # 热身的输出和队列里剩的动作都不要
            times.append(ms)
        if times:
            print(f"热身 {len(times)} 次（含头一次的 CUDA 预热）：首次 {times[0]:.1f} ms，"
                  f"之后最大 {max(times[1:]):.1f} ms" if len(times) > 1 else
                  f"热身 {len(times)} 次：{times[0]:.1f} ms", flush=True)
            if len(times) > 1 and max(times[1:]) >= pl.BEAT_MS:
                print(f"提醒：热身后的推理仍慢过一拍（{max(times[1:]):.1f} ms ≥ 50 ms），每个推理拍都会晚一拍发出"
                      "（那一拍控制器收到的是上一条命令）。", flush=True)

        suffix = "（跑完进入 --handover 递交给人手，超时自动倒放回架）" if args.handover else ""
        text = (f"臂已在准备位、夹爪全开。策略接管{suffix}：每 {runner.n_action_steps} 拍推理一次，最长 {args.max_s:g} s，"
                "Ctrl-C 随时停。按回车开始，输入 n 取消：")
        confirm(sim, text)

        log_dir = args.log_dir or default_log_dir(ckpt)
        log_dir.mkdir(parents=True, exist_ok=True)
        base = log_dir / f"policy-{time.strftime('%H%M%S')}"
        log_f = base.with_suffix(".jsonl").open("w", encoding="utf-8")
        meta = {"wall": time.strftime("%Y-%m-%d %H:%M:%S"), "env": env, "sim": sim, "policy": info,
                "gates": {"max_step_deg": gates.max_step_deg, "soft_limits": gates.soft_limits,
                          "limit_tol_deg": gates.limit_tol_deg},
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "warmup_ms": times,
                "cameras": {name: {"describe": cam.describe(), "size": list(cam.size),
                                   "controls": getattr(cam, "controls", None)} for name, cam in cameras.items()}}
        print(f"逐帧日志 → {base}.jsonl", flush=True)
        if preview is not None:
            preview.stage = "抓取中：人不要进画面"
        result = pl.run_loop(arm, arm_source, cameras, runner, gates, args.max_s, hold_s=args.hold_s,
                             hold_deg=args.hold_deg, min_s=args.min_s, max_infer_ms=args.max_infer_ms, log_f=log_f,
                             report=lambda text: print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True))
        if preview is not None:
            preview.stage = "收尾中：不要伸手"
        exit_code = result["exit_code"]
        print("\n== 结果 ==", flush=True)
        print(pl.format_summary(result), flush=True)
        meta.update({"summary": result["summary"], "reason": result["reason"], "exit_code": result["exit_code"],
                     "trip": result["trip"], "error": result["error"], "final": result["final"]})
        summary_path = base.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"汇总 → {base}.summary.json", flush=True)

        # ---- 收尾：--handover 递交给人手 / --put-back 倒放 / 默认提示松爪回准备位 ----
        meta["release"] = {}
        if result["reason"] not in RELEASE_REASONS:
            meta["release"]["skipped"] = f"结束方式是 {result['reason']}，不提示"
        elif args.handover and result["reason"] in pl.NORMAL_END:
            print("\n== 收尾：原地递交（--handover，v5）==", flush=True)
            meta["handover"] = {}
            meta["release"]["handover"] = True
            try:
                log_f.flush()
                rows = result["rows"]
                policy_cmds = [r["cmd"] for r in rows]
                log_ctx = {
                    "k": len(rows),
                    "t0_ns": rows[0]["t_arm_ns"] if rows else None,
                    "t_prev_ns": rows[-1]["t_arm_ns"] if rows else None,
                }
                pull_fn = None
                if sim and args.sim_fake_pull_s is not None:
                    trigger_s = float(args.sim_fake_pull_s)

                    def _sim_pull(_idx, elapsed_s, cur_ma, meas_p, cmd_p):
                        if elapsed_s < trigger_s:
                            return cur_ma, meas_p, cmd_p
                        c = list(cur_ma) if cur_ma is not None else [0] * 7
                        m = list(meas_p)
                        c[6] = int(c[6]) + 300
                        m[6] = float(m[6]) + 4.0
                        return c, m, cmd_p

                    pull_fn = _sim_pull

                ho_kwargs = dict(
                    put_back_fn=lambda a, o: put_back(
                        a, policy_cmds, o, sim, args.goto_vel, args.ready_tol, args.settle_s,
                        args.put_back_slow, ask_confirm=False,
                    ),
                    manual_check=ho.make_stdin_enter_checker(enabled=not sim),
                    open_gripper_fn=lambda a, o: open_gripper_checked(a, o, args.ready_tol, args.settle_s),
                    goto_ready_fn=lambda a, o: goto_ready_checked(a, o, args.goto_vel, args.ready_tol, args.settle_s),
                    max_step_deg=args.max_step_deg,
                    log=log_f,
                    log_ctx=log_ctx,
                    log_dir=base.parent,
                    report=lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True),
                    out=meta["handover"],
                    pull_feature_fn=pull_fn,
                    bottle_box_fn=None if sim else ho.load_bottle_box_fn(),
                )
                if args.no_side_handover:
                    ho.handover_at_rest(arm, arm_source, handover_cfg, side_cam=None, detector=None, **ho_kwargs)
                else:
                    with make_hand_detector(args.hand_detector, handover_cfg.stale_s) as det:
                        ho.handover_at_rest(arm, arm_source, handover_cfg, side_cam=cameras["side"], detector=det,
                                            **ho_kwargs)
                meta["release"]["outcome"] = meta["handover"].get("outcome")
            except KeyboardInterrupt:
                meta["handover"]["outcome"] = "interrupt"
                raise
            except (D1ArmError, RuntimeError, ValueError, OSError) as e:
                exit_code = 1
                meta["handover"]["error"] = f"{type(e).__name__}: {e}"
                meta["release"]["error"] = f"{type(e).__name__}: {e}"
                print(f"递交未完成（不松爪，臂 HOLD 在当前命令上）：{type(e).__name__}: {e}",
                      file=sys.stderr, flush=True)
        elif args.handover:
            msg = f"策略未正常结束（{result['reason']}），跳过递交"
            meta["handover"] = {"skipped": msg}
            print(f"\n== 收尾（{msg}）==", flush=True)
            try:
                release_and_home(arm, meta["release"], sim, args.goto_vel, args.ready_tol, args.settle_s)
            except Cancelled:
                meta["release"]["answer"] = "n"
                print("保持不动（臂 HOLD 在最后一条命令上）。", flush=True)
            except (D1ArmError, RuntimeError, ValueError, OSError) as e:
                exit_code = 1
                meta["release"]["error"] = f"{type(e).__name__}: {e}"
                print(f"松爪 / 回准备位没完成：{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        elif args.no_release:
            meta["release"]["skipped"] = "--no-release"
        elif args.put_back:
            print("\n== 收尾：倒放放回 ==", flush=True)
            meta["release"]["put_back"] = True
            try:
                log_f.flush()
                cmds = [json.loads(line)["cmd"] for line in base.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()]
                put_back(arm, cmds, meta["release"], sim, args.goto_vel, args.ready_tol, args.settle_s, args.put_back_slow)
            except Cancelled:
                meta["release"]["answer"] = "n"
                print("保持不动（臂 HOLD 在最后一条命令上）。", flush=True)
            except (D1ArmError, RuntimeError, ValueError, OSError) as e:
                exit_code = 1
                meta["release"]["error"] = f"{type(e).__name__}: {e}"
                print(f"倒放 / 回准备位没完成：{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        else:
            print("\n== 收尾 ==", flush=True)
            try:
                release_and_home(arm, meta["release"], sim, args.goto_vel, args.ready_tol, args.settle_s)
            except Cancelled:
                meta["release"]["answer"] = "n"
                print("保持不动（臂 HOLD 在最后一条命令上）。", flush=True)
            except (D1ArmError, RuntimeError, ValueError, OSError) as e:
                exit_code = 1
                meta["release"]["error"] = f"{type(e).__name__}: {e}"
                print(f"松爪 / 回准备位没完成：{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        log_f.close()                                   # 逐帧日志到结果块为止；收尾的过程记在 summary.json 的 release 里
        log_f = None
        summary_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    except Cancelled:
        print("已取消，没有发任何命令。", flush=True)
        exit_code = 0
    except KeyboardInterrupt:
        print("\nCtrl-C。", flush=True)
        exit_code = 130
    except (D1ArmError, RuntimeError, ValueError, OSError) as e:
        print(f"停止：{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        if log_f is not None:
            log_f.close()
        if preview is not None:
            preview.stop()
        for cam in cameras.values():
            cam.stop()
        if arm is not None:
            arm.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
