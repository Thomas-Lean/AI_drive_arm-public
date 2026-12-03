# -*- coding: utf-8 -*-
"""Recorder — 录制状态机与图像 / 关节配对。

状态机：IDLE →（X）→ RECORDING →（X）→ 保存；（Y）→ 作废。只认按下沿。
配对：每个关节帧，给每一路相机配一张时间上最近的图；每路的时间戳都留下
（timestamp_arm_ns、timestamp_cam_<相机>_ns，同一台机器的单调时钟）。

配对是事后做的。相机线程「收到 → 打时间戳 → 解码 → 放进缓冲」，解码要几毫秒（真腕部画面实测 p50 约 2 ms）；
关节帧一到就去配的话，刚到的那一帧可能还没解完、不在缓冲里，会配到前一帧或后一帧，差一整个周期（33 ms）。
所以关节帧先挂起，等每一路都已经有「比它晚半个相机周期」的帧再配——之后到的不可能更近；收尾时最多等这么久，
然后用手里的帧配。

命令角的时间关系（实测，见 README「时间关系」）：第 s 帧处理完之后设下的流式目标，要到第 s+2 帧才生效
（SDK 等下一帧 ArmState 才发，+1；控制器在命令到达后的下一拍才执行，再 +1）。所以控制器上报的
q_target[j] 是「产生 state[j] 的那一拍在执行的命令」，而「看到第 j 帧之后发出的命令」是 q_target[j+2]。
数据集里：
    action[j]     = q_target[j+2]     训练用：观测 j 配看到它之后该发的命令，延迟与遥操作、推理一致
    q_target[j]   = 原样保留          审计、逐帧复现用
一条的最后 ACTION_LEAD 帧没有对应的后续命令，定稿时丢掉。

作废的条目也留数据，由 record.py 写进 <root>/rejected/，不进训练集。作废原因：
    discard       按 Y
    too_long      超过 max_episode_s
    gap           关节帧断档（两帧间隔超过 1.5 个控制周期，中间漏了帧）
    nan           录制中出现 NaN（控制器失力 / 故障）
    sync          有帧没配上图像，或某一路的图像 / 关节时间差超过 max_pair_ms
    too_short     短于 min_episode_s（多半是误碰）
    interrupted   录制中 Ctrl-C / 断帧
本类只管内存里的帧，不碰 LeRobot、不写盘，离线测试直接喂假相机和假按键。
"""
from __future__ import annotations

import math
import time

from buttons import DISCARD, START_STOP

IDLE, RECORDING = "IDLE", "RECORDING"
ARM_PERIOD_NS = 50_000_000            # 控制器 20 Hz
GAP_NS = int(1.5 * ARM_PERIOD_NS)     # 关节帧间隔超过它 = 断档
ACTION_LEAD = 2                       # action[j] = q_target[j + ACTION_LEAD]
FLUSH_TIMEOUT_S = 0.04                # 收尾时每路相机最多等多久（半个相机周期再宽一点）


class Episode:
    """内存里的一条示范；images / t_cam 按相机各一份。

    录制中只往 states / q_target / images / 时间戳里追加；finalize() 之后才有 actions，并且最后
    ACTION_LEAD 帧被去掉（它们之后没有对应的命令）。"""

    def __init__(self, cameras):
        self.cameras = list(cameras)
        self.states = []       # 每帧 7 维实测角
        self.q_target = []     # 每帧 7 维命令角，控制器上报的原始值
        self.actions = None    # 定稿后：actions[j] = q_target[j + ACTION_LEAD]
        self.images = {c: [] for c in self.cameras}     # 每帧每路 rgb（uint8[480,640,3]；没配到为 None）
        self.t_arm = []        # 每帧关节收帧时刻
        self.t_cam = {c: [] for c in self.cameras}      # 每帧每路图像收帧时刻（没配到为 0）

    def add(self, state7, q_target7, t_arm_ns, images: dict, t_cam: dict) -> None:
        self.states.append(state7)
        self.q_target.append(q_target7)
        self.t_arm.append(t_arm_ns)
        for c in self.cameras:
            self.images[c].append(images[c])
            self.t_cam[c].append(t_cam[c])

    def __len__(self):
        return len(self.states)

    @property
    def duration_s(self) -> float:
        return (self.t_arm[-1] - self.t_arm[0]) / 1e9 if len(self) > 1 else 0.0

    def finalize(self) -> int:
        """定稿：生成 actions，去掉最后 ACTION_LEAD 帧。返回定稿后的帧数（不到 ACTION_LEAD + 1 帧时定稿后为 0）。"""
        n = max(len(self.states) - ACTION_LEAD, 0)
        self.actions = [self.q_target[j + ACTION_LEAD] for j in range(n)]
        self.states, self.q_target, self.t_arm = self.states[:n], self.q_target[:n], self.t_arm[:n]
        for c in self.cameras:
            self.images[c], self.t_cam[c] = self.images[c][:n], self.t_cam[c][:n]
        return n

    def missing(self, camera=None) -> int:
        """没配到图像的帧数（一路，或全部路合计）。"""
        names = [camera] if camera else self.cameras
        return sum(img is None for c in names for img in self.images[c])

    def max_pair_ms(self, camera=None) -> float:
        """图像 / 关节时间差绝对值的最大值（ms）。一帧都没配上时返回 inf。"""
        names = [camera] if camera else self.cameras
        pairs = [abs(c - a) / 1e6 for name in names for a, c in zip(self.t_arm, self.t_cam[name]) if c]
        return max(pairs) if pairs else math.inf


class Recorder:
    """一帧一步，由主循环在 arm.wait_frame() 之后调 step()。cameras = {相机名: CameraSource}。"""

    def __init__(self, arm_source, cameras: dict, buttons, max_episode_s: float = 45.0,
                 min_episode_s: float = 2.0, max_pair_ms: float = 25.0):
        """max_episode_s 默认 45 s；
        min_episode_s 默认 2 s；max_pair_ms 默认 25 ms（定义 #11）。"""
        self.arm = arm_source
        self.cameras = dict(cameras)
        self.buttons = buttons
        self.max_episode_ns = int(max_episode_s * 1e9)
        self.min_episode_ns = int(min_episode_s * 1e9)
        self.max_pair_ns = max_pair_ms * 1e6
        self.state = IDLE
        self.episode = None
        self.pending = []        # 已采到、还没配图的关节帧：[(实测角, 命令角, 收帧时刻), …]
        self.n_kept = 0          # 本次运行保存 / 作废的条数（给状态行用）
        self.n_rejected = 0
        self.last_error = ""     # 拒绝开录的原因
        self.dropped_at_start = None   # 本条开录时各路相机线程已丢弃的旧帧数（主循环设）
        self._t_first = 0        # 本条第一个关节帧的收帧时刻
        self._t_prev = 0         # 本条上一个关节帧的收帧时刻（含还没配图的）

    def step(self):
        """走一帧。返回 None，或 ("save" | "reject", Episode, 原因)。"""
        event = self.buttons.poll()
        state7, q_target7, t_arm = self.arm.sample()
        if self.state == IDLE:
            if event == START_STOP:
                bad = [i for i, v in enumerate(q_target7) if not math.isfinite(v)]
                if bad:
                    self.last_error = (f"命令角 J{bad[0]} 等是 NaN（控制器刚启动或失力，还没收到过命令）："
                                       f"先在遥操作里按住 A 回准备位，再按 X 开录")
                    return None
                self.last_error = ""
                self.state = RECORDING
                self.episode = Episode(self.cameras)
                self.pending, self._t_first, self._t_prev = [], 0, 0
            return None

        # ---- RECORDING ----
        if event == DISCARD:
            return self._finish("discard")
        if event == START_STOP:
            return self._finish(None)
        if self._t_prev and t_arm - self._t_prev > GAP_NS:
            return self._finish("gap")
        if self._t_first and t_arm - self._t_first > self.max_episode_ns:
            return self._finish("too_long")
        if not all(map(math.isfinite, q_target7)):
            return self._finish("nan")
        self._t_first, self._t_prev = self._t_first or t_arm, t_arm
        self.pending.append((state7, q_target7, t_arm))
        self._drain()
        return None

    def _drain(self, final: bool = False) -> None:
        """把能定稿的关节帧配上图、写进本条。

        final=False（平时）：每一路都已经有比这帧晚半个相机周期的帧才配，之后到的不可能更近。
        final=True（收尾）：每路最多等到那一刻，然后用手里的帧配。"""
        deadline = time.monotonic_ns() + int(FLUSH_TIMEOUT_S * 1e9) if final else 0
        while self.pending:
            t_arm = self.pending[0][2]
            if final:
                for cam in self.cameras.values():
                    left = (deadline - time.monotonic_ns()) / 1e9
                    if left > 0:
                        cam.wait_after(t_arm + cam.half_period_ns, left)
            elif not all(cam.newest_t >= t_arm + cam.half_period_ns for cam in self.cameras.values()):
                break
            state7, q_target7, t_arm = self.pending.pop(0)
            picked = {name: cam.nearest(t_arm) for name, cam in self.cameras.items()}
            self.episode.add(state7, q_target7, t_arm,
                             {name: rgb for name, (rgb, _) in picked.items()},
                             {name: t for name, (_, t) in picked.items()})

    def interrupt(self):
        """录制中被打断（Ctrl-C、断帧）：这一条作废。没在录就返回 None。"""
        if self.state == RECORDING:
            return self._finish("interrupted")
        return None

    def _finish(self, reason):
        self._drain(final=True)
        episode = self.episode
        self.episode, self.state = None, IDLE
        if len(episode) <= ACTION_LEAD:                # 刚开录就停 / 作废：定稿后一帧都不剩
            reason = reason or "too_short"
        elif reason is None:
            # 配对的问题先报：相机坏了时每条都会超差，报「太短」会把人带偏
            if episode.missing() or (self.max_pair_ns > 0 and episode.max_pair_ms() * 1e6 > self.max_pair_ns):
                reason = "sync"
            elif (episode.t_arm[-1] - episode.t_arm[0]) < self.min_episode_ns:
                reason = "too_short"
        if len(episode) > ACTION_LEAD:
            episode.finalize()                         # 训练集和作废区用同一种格式
        if reason is None:
            self.n_kept += 1
            return "save", episode, "keep"
        self.n_rejected += 1
        return "reject", episode, reason
