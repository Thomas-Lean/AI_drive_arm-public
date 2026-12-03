#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""recorder.py / sources.py / lerobot_writer.py / check_sync.py 的离线测试
（不连臂、不要相机、不要 TeleRobot；第二路 UVC 只测解析，不开设备）。

    python3 tools/recorder/test_recorder.py
写数据集、跑检查脚本那几项要装了 LeRobot 的环境（~/.venvs/lerobot-0.7.0）；没装会自动跳过。
"""
import contextlib
import io
import math
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from buttons import DISCARD, START_STOP, _Edges  # noqa: E402
from recorder import ACTION_LEAD, IDLE, RECORDING, Episode, Recorder  # noqa: E402
from sources import CameraSource, FakeCamera, parse_controls, parse_list_devices  # noqa: E402

MS = 1_000_000
READY = [0.0, -40.0, 60.0, 0.0, 30.0, 0.0, 64.5]
CAM_DT = 33_333_333                 # 30 fps


class Clock:
    """仿真时钟：桩相机和桩臂共用，测试不用真等。"""

    def __init__(self, now_ns=0):
        self.now = now_ns


class StubCamera(CameraSource):
    """按固定周期出帧的相机，但只在时钟推进时才「到帧」。
    period_ns=None 表示一帧都不出；phase_ns 是第一帧的时刻，用来给两路相机错开相位；
    latency_ns 模拟解码耗时：一帧到后要过这么久才在缓冲里看得到（真相机线程是收到 → 打时间戳 → 解码 → 放进缓冲）。"""

    def __init__(self, clock, period_ns=CAM_DT, stop_at_ns=None, phase_ns=0, name="cam", latency_ns=0):
        super().__init__(name)
        self.clock = clock
        self.period_ns = period_ns
        self.stop_at_ns = math.inf if stop_at_ns is None else stop_at_ns
        self.next_t = phase_ns
        self.latency_ns = latency_ns

    def _advance(self, t_ns):
        while self.period_ns is not None and self.next_t + self.latency_ns <= min(t_ns, self.stop_at_ns):
            self._push(np.full((4, 6, 3), (self._n + 1) % 256, np.uint8), self.next_t)   # 记的是到达时刻
            self.next_t += self.period_ns

    def latest(self):
        self._advance(self.clock.now)
        return super().latest()

    @property
    def newest_t(self):
        self._advance(self.clock.now)
        return super().newest_t

    def nearest(self, t_ns):
        self._advance(self.clock.now)
        return super().nearest(t_ns)

    def wait_after(self, t_ns, timeout_s):
        """等到有一帧「到达时刻比 t_ns 新、而且已经解码完（进得了缓冲）」；超时返回 False。"""
        deadline = self.clock.now + int(timeout_s * 1e9)
        self._advance(self.clock.now)                      # 已经到了的先放进去
        if self.period_ns is not None and self._ring and self._ring[-1][0] > t_ns:
            return True
        if self.period_ns is None:
            self.clock.now = deadline
            return False
        while self.next_t <= t_ns:                         # 已到但不比 t_ns 新的帧照常放进去
            if self.next_t > self.stop_at_ns:
                self.clock.now = deadline
                return False
            self.clock.now = max(self.clock.now, self.next_t + self.latency_ns)
            self._advance(self.clock.now)
        arrive = self.next_t
        if arrive > self.stop_at_ns or arrive + self.latency_ns > deadline:
            self.clock.now = deadline
            return False
        self.clock.now = max(self.clock.now, arrive + self.latency_ns)
        self._advance(self.clock.now)
        return True


class StubButtons(_Edges):
    @property
    def live(self):
        return True


class StubArm:
    """按脚本出样本：q 逐帧 +0.1°，帧间隔 50 ms；nan_axes 上的命令角给 NaN。"""

    def __init__(self, clock, nan_axes=()):
        self.clock, self.k, self.nan_axes = clock, 0, set(nan_axes)
        self.t0 = clock.now

    def sample(self):
        self.k += 1
        self.clock.now = self.t0 + self.k * 50 * MS
        state = [READY[i] + self.k * 0.1 for i in range(7)]
        action = [math.nan if i in self.nan_axes else READY[i] + self.k * 0.1 for i in range(7)]
        return state, action, self.clock.now


def run(recorder, frames, events=None):
    """走 frames 帧；events = {第几帧: 按键事件}。返回期间产出的 (kind, episode, reason)。"""
    events = events or {}
    out = []
    for k in range(frames):
        if k in events:
            recorder.buttons._set("x" if events[k] == START_STOP else "y")
        r = recorder.step()
        if r is not None:
            out.append(r)
    return out


class TestPairing(unittest.TestCase):
    """配对走 Recorder：关节帧先挂起，等每一路都有更晚的帧再从缓冲里取最近的。桩相机和桩臂共用一个时钟。"""
    T0 = 10_000_000_000
    HALF = CAM_DT // 2

    def record(self, frames, cams, **kw):
        """走 frames 帧，结束时把挂起的帧都配掉。返回定稿前的 Episode（还没去掉最后 2 帧）。"""
        clock = next(iter(cams.values())).clock
        rec = Recorder(StubArm(clock), cams, StubButtons(), **kw)
        rec.state, rec.episode = RECORDING, Episode(cams)
        for _ in range(frames):
            rec.step()
        rec._drain(final=True)
        return rec, rec.episode

    @staticmethod
    def diffs(ep, name="wrist"):
        return np.array([(c - a) / 1e6 for a, c in zip(ep.t_arm, ep.t_cam[name])])

    def test_nearest_frame_within_half_period_for_every_phase(self):
        """相机 30 fps、关节 20 Hz，相位自然铺满：每帧配到的都是最近的，差 ≤ 半个相机周期。"""
        clock = Clock(now_ns=self.T0)
        _, ep = self.record(200, {"wrist": StubCamera(clock, phase_ns=self.T0, name="wrist")})
        self.assertEqual(len(ep), 200)
        d = self.diffs(ep)
        np.testing.assert_allclose(d[:4], [16.666666, 0.0, 16.666666, 0.0], atol=1e-5,
                                   err_msg="关节帧在 50、100…；相机帧在 33.3、66.7、100…：一半正好压在相机帧上，"
                                           "一半落在两张正中")
        self.assertLessEqual(np.abs(d).max(), 1000 / 60 + 1e-6, f"最大配对差 {np.abs(d).max():.2f} ms")
        self.assertEqual(len(np.unique(ep.t_cam["wrist"])), 200, "这个相位下每个关节帧配到的相机帧都不同")

    def test_decode_latency_does_not_cause_a_one_period_miss(self):
        """回归：相机帧比关节帧早 0.7 ms 到，但解码要 5 ms，关节帧一到时它还不在缓冲里（真腕部画面解码 p50 约 2 ms；
        假相机没有解码延迟，只有这个用例测得到）。事后配对必须照样配到这一帧，而不是一整个周期之后的那张。"""
        latency = 5 * MS
        clock = Clock(now_ns=self.T0)
        cams = {"wrist": StubCamera(clock, phase_ns=self.T0, name="wrist", latency_ns=latency)}
        rec = Recorder(StubArm(clock), cams, StubButtons())
        arm = rec.arm                                      # 关节帧落在每个相机帧之后 0.7 ms
        arm.t0 = self.T0 + CAM_DT + int(0.7 * MS) - 50 * MS
        rec.state, rec.episode = RECORDING, Episode(cams)
        for _ in range(120):
            rec.step()
        self.assertEqual((len(rec.episode), len(rec.pending)), (119, 1), "平时的配对晚一拍：最后一帧还挂着")
        rec._drain(final=True)
        d = self.diffs(rec.episode)
        self.assertEqual(len(rec.episode), 120)
        # 关节帧在 34.03、84.03、134.03…；相机帧在 33.3、66.7、100、133.3…：
        # 偶数帧压在前一张相机帧后 0.7 ms（它要再过 5 ms 才解码完），奇数帧离后一张 15.97 ms
        np.testing.assert_allclose(d[:4], [-0.7, 15.966667, -0.7, 15.966667], atol=1e-5)
        self.assertLessEqual(np.abs(d).max(), 1000 / 60 + 1e-6)

    def test_two_cameras_pair_independently(self):
        """两路相位不同，各配各的最近一张。"""
        clock = Clock(now_ns=self.T0)
        cams = {"wrist": StubCamera(clock, phase_ns=self.T0, name="wrist"),
                "side": StubCamera(clock, phase_ns=self.T0 + CAM_DT // 2, name="side")}
        _, ep = self.record(100, cams)
        # 关节帧在 50、100、150…；腕部帧在 33.3、66.7、100…；第二路帧在 16.7、50、83.3…：各配各的最近一张
        np.testing.assert_allclose(self.diffs(ep, "wrist")[:3], [16.666666, 0.0, 16.666666], atol=1e-5)
        np.testing.assert_allclose(self.diffs(ep, "side")[:3], [0.0, 16.666665, 0.0], atol=1e-5,
                                   err_msg="第二路帧在 16.67、50、83.33、116.67…：第 100 ms 那帧离 116.67 近 1 ns")
        self.assertEqual((len(np.unique(ep.t_cam["wrist"])), len(np.unique(ep.t_cam["side"]))), (100, 100))

    def test_stalled_camera_uses_what_is_there(self):
        """相机中途停了：手里没有更晚的帧，收尾时等一小会儿，然后用最旧可用的那张（差很大，由调用方判）。"""
        stop = self.T0 + 10 * MS
        clock = Clock(now_ns=self.T0)
        _, ep = self.record(40, {"wrist": StubCamera(clock, phase_ns=self.T0, stop_at_ns=stop, name="wrist")})
        self.assertEqual(len(ep), 40)
        self.assertEqual(ep.missing(), 0, "停了也还有旧帧可配，不会变成空")
        self.assertGreater(np.abs(self.diffs(ep)).max(), 25.0)
        self.assertEqual(len(set(ep.t_cam["wrist"])), 1, "停之后每帧配到的都是同一张旧图")

        clock = Clock(now_ns=self.T0)
        cams = {"wrist": StubCamera(clock, phase_ns=self.T0, stop_at_ns=stop, name="wrist")}
        kind, kept, reason = self.record(40, cams, max_pair_ms=25, min_episode_s=0.5)[0]._finish(None)
        self.assertEqual((kind, reason, len(kept)), ("reject", "sync", 38), "上限 25 ms：整条作废")
        clock = Clock(now_ns=self.T0)
        cams = {"wrist": StubCamera(clock, phase_ns=self.T0, stop_at_ns=stop, name="wrist")}
        rec = Recorder(StubArm(clock), cams, StubButtons(), max_pair_ms=0, min_episode_s=0.5)
        rec.state, rec.episode = RECORDING, Episode(cams)
        for _ in range(40):
            rec.step()
        kind, kept, reason = rec._finish(None)
        self.assertEqual((kind, reason, len(kept)), ("save", "keep", 38), "上限 0：不因此作废")

    def test_dead_camera_comes_back_empty(self):
        clock = Clock(now_ns=self.T0)
        cams = {"wrist": StubCamera(clock, phase_ns=self.T0, name="wrist"),
                "side": StubCamera(clock, period_ns=None, name="side")}
        _, ep = self.record(30, cams)
        self.assertTrue(all(img is None for img in ep.images["side"]))
        self.assertTrue(all(img is not None for img in ep.images["wrist"]), "一路坏了不耽误另一路配对")
        self.assertEqual(ep.max_pair_ms("side"), math.inf)
        self.assertLessEqual(np.abs(self.diffs(ep)).max(), 1000 / 60 + 1e-6)


class TestRecorderStateMachine(unittest.TestCase):
    def make(self, nan_axes=(), cameras=("wrist",), **kw):
        clock = Clock(now_ns=10_000_000_000)
        cams = {name: StubCamera(clock, phase_ns=i * CAM_DT // 2, name=name) for i, name in enumerate(cameras)}
        return Recorder(StubArm(clock, nan_axes), cams, StubButtons(), **kw), clock

    def test_idle_until_x(self):
        rec, _ = self.make()
        self.assertEqual(run(rec, 10, events={3: DISCARD}), [], "待机时按 Y 什么都不做")
        self.assertEqual((rec.state, rec.n_rejected), (IDLE, 0))

    def test_start_refused_when_cmd_is_nan(self):
        rec, _ = self.make(nan_axes=(0, 6))
        self.assertEqual(run(rec, 5, events={1: START_STOP}), [])
        self.assertEqual(rec.state, IDLE)
        self.assertIn("NaN", rec.last_error)
        self.assertIn("按住 A", rec.last_error)

    def test_keep_on_second_x(self):
        rec, _ = self.make(cameras=("wrist", "side"))
        out = run(rec, 106, events={5: START_STOP, 105: START_STOP})
        self.assertEqual([(k, r) for k, _, r in out], [("save", "keep")])
        ep = out[0][1]
        self.assertEqual(len(ep), 97)                        # 录了第 6–104 步共 99 帧，定稿去掉最后 2 帧
        self.assertEqual(len(ep.q_target), 97)
        self.assertAlmostEqual(ep.duration_s, 96 * 0.05, places=9)
        # 桩臂第 k 步：实测角和命令角都是 READY + 0.1k。action[j] 是两步之后的命令角，不是本步的
        for index, step in ((0, 7), (3, 10)):                                    # 第 0 帧录的是臂的第 7 步……
            np.testing.assert_allclose(ep.states[index], [READY[i] + 0.1 * step for i in range(7)], atol=1e-12)
            np.testing.assert_allclose(ep.q_target[index], ep.states[index], atol=0)
            np.testing.assert_allclose(ep.actions[index], [READY[i] + 0.1 * (step + 2) for i in range(7)],
                                       atol=1e-12, err_msg="action 是两步之后的命令角")
        self.assertTrue(all(ep.actions[j] == ep.q_target[j + 2] for j in range(len(ep) - 2)))
        for c in ("wrist", "side"):
            self.assertEqual(len(ep.images[c]), 97)
            self.assertTrue(all(img is not None for img in ep.images[c]))
            self.assertEqual(ep.t_cam[c], sorted(ep.t_cam[c]), "配到的图像时间戳随关节帧单调")
            self.assertLessEqual(ep.max_pair_ms(c), 1000 / 60 + 1e-6)
        self.assertLessEqual(ep.max_pair_ms(), 1000 / 60 + 1e-6)
        self.assertEqual(ep.missing(), 0)
        self.assertEqual((rec.state, rec.n_kept, rec.n_rejected), (IDLE, 1, 0))

    def test_discard_on_y(self):
        rec, _ = self.make()
        out = run(rec, 30, events={2: START_STOP, 12: DISCARD})
        self.assertEqual([(k, r) for k, _, r in out], [("reject", "discard")])
        self.assertEqual(len(out[0][1]), 7)                  # 录了第 3–11 步共 9 帧，定稿去掉 2 帧
        self.assertEqual((rec.n_kept, rec.n_rejected), (0, 1))

    def test_stop_right_after_start(self):
        rec, _ = self.make()
        out = run(rec, 4, events={0: START_STOP, 1: START_STOP})
        self.assertEqual([(k, r, len(e)) for k, e, r in out], [("reject", "too_short", 0)])

    def test_too_long_and_too_short(self):
        rec, _ = self.make(max_episode_s=1.0, min_episode_s=0.5)
        out = run(rec, 60, events={0: START_STOP, 21: START_STOP, 40: START_STOP, 43: START_STOP})
        self.assertEqual([(k, r) for k, _, r in out], [("save", "keep"), ("reject", "too_short")])
        self.assertEqual(len(out[0][1]), 18)                 # 录了 20 帧（0.95 s，刚好没到 1.0 s 上限），定稿去掉 2 帧
        rec, _ = self.make(max_episode_s=1.0)
        out = run(rec, 40, events={0: START_STOP})
        self.assertEqual([(k, r) for k, _, r in out], [("reject", "too_long")])
        self.assertEqual(len(out[0][1]), 19)                 # 录了 21 帧（第 22 步跨度到 1.05 s，超了），定稿去掉 2 帧

    def test_default_limits_follow_the_data_definition(self):
        """默认值跟数据定义走：单条上限 45 s；最短 2 s；配对差上限 25 ms（定义 #11）。"""
        rec = Recorder(StubArm(Clock()), {"wrist": StubCamera(Clock())}, StubButtons())
        self.assertEqual((rec.max_episode_ns, rec.min_episode_ns, rec.max_pair_ns),
                         (45_000_000_000, 2_000_000_000, 25_000_000))

    def test_sync_reject(self):
        """相机不出帧 → 没图像的条目作废 sync；--max-pair-ms 0 也不能让它进训练集。"""
        for kw in ({}, {"max_pair_ms": 0}):
            with self.subTest(**kw):
                clock = Clock(now_ns=10_000_000_000)
                rec = Recorder(StubArm(clock), {"wrist": StubCamera(clock, period_ns=None)},
                               StubButtons(), **kw)
                out = run(rec, 30, events={0: START_STOP, 20: START_STOP})
                self.assertEqual([(k, r) for k, _, r in out], [("reject", "sync")])
                self.assertEqual(out[0][1].missing(), 17)     # 录了 19 帧，定稿去掉 2 帧

    def test_one_dead_camera_rejects_whole_episode(self):
        """两路里只有第二路坏了：整条作废 sync，missing 能指出是哪一路。"""
        clock = Clock(now_ns=10_000_000_000)
        rec = Recorder(StubArm(clock), {"wrist": StubCamera(clock), "side": StubCamera(clock, period_ns=None)},
                       StubButtons())
        out = run(rec, 30, events={0: START_STOP, 20: START_STOP})
        self.assertEqual([(k, r) for k, _, r in out], [("reject", "sync")])
        self.assertEqual((out[0][1].missing("wrist"), out[0][1].missing("side")), (0, 17))
        self.assertEqual(out[0][1].max_pair_ms("side"), math.inf)

    def test_stale_pair_reject_only_with_limit(self):
        """相机中途卡住，配对差 40 ms：上限 25 ms → 作废；上限 0（不因此作废）→ 保存。"""
        def go(**kw):
            clock = Clock(now_ns=10_000_000_000)
            cam = StubCamera(clock, stop_at_ns=10_000_000_000 + 10 * MS)   # 只出开录前那一批
            rec = Recorder(StubArm(clock), {"wrist": cam}, StubButtons(), min_episode_s=0.5, **kw)
            return run(rec, 40, events={0: START_STOP, 20: START_STOP})[0]
        kind, ep, reason = go()
        self.assertEqual((kind, reason), ("reject", "sync"))
        self.assertGreater(ep.max_pair_ms(), 25.0)
        kind, ep, reason = go(max_pair_ms=0)
        self.assertEqual((kind, reason), ("save", "keep"))

    def test_nan_during_recording(self):
        clock = Clock(now_ns=10_000_000_000)
        arm = StubArm(clock)
        rec = Recorder(arm, {"wrist": StubCamera(clock)}, StubButtons())
        real_sample = arm.sample

        def sample_then_nan():
            s, a, t = real_sample()
            return s, ([math.nan] * 7 if arm.k > 10 else a), t
        arm.sample = sample_then_nan
        out = run(rec, 20, events={0: START_STOP})
        self.assertEqual([(k, r) for k, _, r in out], [("reject", "nan")])

    def test_gap_during_recording(self):
        """中间漏了两帧（间隔 150 ms）→ 作废 gap；抖动到 70 ms 不算断档。"""
        class Jumpy(StubArm):
            def sample(self):
                if self.k in (8, 9):        # 第 8、9 次采样之间多隔 100 ms
                    self.extra = getattr(self, "extra", 0) + 100
                s, a, t = super().sample()
                return s, a, t + getattr(self, "extra", 0) * MS
        clock = Clock(now_ns=10_000_000_000)
        rec = Recorder(Jumpy(clock), {"wrist": StubCamera(clock)}, StubButtons())
        out = run(rec, 30, events={0: START_STOP})
        self.assertEqual([(k, r) for k, _, r in out], [("reject", "gap")])

        class Jitter(StubArm):
            def sample(self):
                s, a, t = super().sample()
                return s, a, t + (20 * MS if self.k % 2 else 0)   # 间隔 30 / 70 ms 交替
        clock = Clock(now_ns=10_000_000_000)
        rec = Recorder(Jitter(clock), {"wrist": StubCamera(clock)}, StubButtons(), min_episode_s=0.5)
        out = run(rec, 50, events={0: START_STOP, 40: START_STOP})
        self.assertEqual([(k, r) for k, _, r in out], [("save", "keep")])

    def test_interrupt(self):
        rec, _ = self.make()
        run(rec, 10, events={0: START_STOP})
        kind, ep, reason = rec.interrupt()
        self.assertEqual((kind, reason, len(ep)), ("reject", "interrupted", 7))   # 录了 9 帧，定稿去掉 2 帧
        self.assertEqual(rec.state, IDLE)
        self.assertIsNone(rec.interrupt(), "没在录时打断返回 None")


class TestFakeCamera(unittest.TestCase):
    def test_two_fakes_at_30fps_with_different_colors(self):
        cams = [FakeCamera("wrist"), FakeCamera("side")]
        for cam in cams:
            cam.start()
        try:
            time.sleep(1.05)
        finally:
            for cam in cams:
                cam.stop()
        colors = []
        for cam in cams:
            rgb, t = cam.latest()
            self.assertEqual((rgb.shape, rgb.dtype), ((480, 848, 3), np.uint8))   # 默认分辨率 848×480
            self.assertEqual(cam.size, (480, 848))
            self.assertIn("848×480", cam.describe())
            self.assertGreater(t, 0)
            self.assertTrue(27.0 <= cam.fps <= 32.0, f"{cam.name} {cam.fps:.1f} fps")
            self.assertEqual(cam.gaps, 0)
            colors.append(tuple(int(v) for v in rgb[0, 0]))
        self.assertNotEqual(colors[0], colors[1], "两路假相机要能靠颜色分清")


LIST_DEVICES_OUTPUT = """HD webcam: HD webcam (usb-0000:00:14.0-5):
\t/dev/video0
\t/dev/video1
\t/dev/media0

Intel(R) RealSense(TM) Depth Ca (usb-0000:00:14.0-9):
\t/dev/video2
\t/dev/video3
\t/dev/video4
\t/dev/video5
\t/dev/video6
\t/dev/video7
\t/dev/media1
\t/dev/media2

4K SlimFit Cam: 4K SlimFit Cam (usb-0000:00:14.0-7):
\t/dev/video8
\t/dev/video9
\t/dev/media3
"""
LIST_CTRLS_OUTPUT = """User Controls

                     brightness 0x00980900 (int)    : min=-64 max=64 step=1 default=0 value=0
                  white_balance_automatic 0x0098090c (bool)   : default=1 value=1
            white_balance_temperature 0x0098091a (int)    : min=2800 max=6500 step=1 default=4600 value=4600 flags=inactive
         power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=2 value=2 (60 Hz)
                                1: Disabled
                                2: 60 Hz
Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
     exposure_dynamic_framerate 0x009a0903 (bool)   : default=0 value=1
         exposure_time_absolute 0x009a0902 (int)    : min=1 max=5000 step=1 default=157 value=157 flags=inactive
                 focus_absolute 0x009a090a (int)    : min=0 max=255 step=1 default=0 value=0 flags=inactive
    focus_automatic_continuous 0x009a090c (bool)   : default=1 value=1
"""

LIST_FORMATS_OUTPUT = """ioctl: VIDIOC_ENUM_FMT
	Type: Video Capture

	[0]: 'YUYV' (YUYV 4:2:2)
		Size: Discrete 640x480
			Interval: Discrete 0.033s (30.000 fps)
			Interval: Discrete 0.042s (24.000 fps)
		Size: Discrete 1920x1080
			Interval: Discrete 0.033s (30.000 fps)
	[1]: 'MJPG' (Motion-JPEG, compressed)
		Size: Discrete 640x480
			Interval: Discrete 0.017s (60.000 fps)
			Interval: Discrete 0.033s (30.000 fps)
		Size: Discrete 3840x2160
			Interval: Discrete 0.033s (30.000 fps)
"""


LIST_CTRLS_MENUS_OUTPUT = """User Controls

           power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=2 value=1 (50 Hz)
				0: Disabled
				1: 50 Hz
				2: 60 Hz
      white_balance_temperature 0x0098091a (int)    : min=2800 max=7500 step=1 default=5000 value=5000
Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=1 (Manual Mode)
				1: Manual Mode
				3: Aperture Priority Mode
"""


class TestV4l2Parsing(unittest.TestCase):
    def test_parse_menus(self):
        from sources import parse_menus
        self.assertEqual(parse_menus(LIST_CTRLS_MENUS_OUTPUT), {
            "power_line_frequency": {0: "Disabled", 1: "50 Hz", 2: "60 Hz"},
            "auto_exposure": {1: "Manual Mode", 3: "Aperture Priority Mode"}})

    def test_lock_status_reads_the_camera_not_the_args(self):
        """锁没锁看相机当下的控制项：没传参数但相机已经是手动的，不算没锁。"""
        from unittest import mock
        import sources
        card = parse_controls(LIST_CTRLS_OUTPUT)                 # 样例里全是自动
        menus = {"auto_exposure": {1: "Manual Mode", 3: "Aperture Priority Mode"}}

        def status_of(have):
            with mock.patch.object(sources, "v4l2_controls", return_value=have), \
                    mock.patch.object(sources, "v4l2_menus", return_value=menus):
                return sources.V4L2Camera("side", device="/dev/video8").lock_status()

        self.assertEqual(status_of(card), {"曝光": (False, 157), "白平衡": (False, 4600), "对焦": (False, 0)})
        locked = {k: dict(v) for k, v in card.items()}
        locked["auto_exposure"]["value"] = 1
        locked["exposure_time_absolute"]["value"] = 312
        locked["white_balance_automatic"]["value"] = 0
        locked["focus_automatic_continuous"]["value"] = 0
        self.assertEqual(status_of(locked), {"曝光": (True, 312), "白平衡": (True, 4600), "对焦": (True, 0)})
        half = {k: dict(v) for k, v in locked.items() if k != "focus_automatic_continuous"}
        self.assertEqual(status_of(half)["对焦"], (False, 0), "没有自动对焦开关、也没设过对焦：按没锁算")
    def test_list_devices(self):
        cards = parse_list_devices(LIST_DEVICES_OUTPUT)
        self.assertEqual([c for c, _ in cards], ["HD webcam: HD webcam (usb-0000:00:14.0-5)",
                                                 "Intel(R) RealSense(TM) Depth Ca (usb-0000:00:14.0-9)",
                                                 "4K SlimFit Cam: 4K SlimFit Cam (usb-0000:00:14.0-7)"])
        self.assertEqual([d for _, d in cards], [["/dev/video0", "/dev/video1"],
                                                 [f"/dev/video{i}" for i in range(2, 8)],
                                                 ["/dev/video8", "/dev/video9"]])

    def test_controls(self):
        c = parse_controls(LIST_CTRLS_OUTPUT)
        self.assertEqual(c["brightness"], {"type": "int", "min": -64, "max": 64, "step": 1, "default": 0, "value": 0})
        self.assertEqual(c["white_balance_automatic"]["value"], 1)
        self.assertEqual(c["white_balance_temperature"]["max"], 6500)
        self.assertEqual(c["auto_exposure"], {"type": "menu", "min": 0, "max": 3, "default": 3, "value": 3})
        self.assertEqual(c["exposure_time_absolute"]["min"], 1)
        self.assertNotIn("User Controls", c, "分组标题不是控制项")
        self.assertNotIn("", c, "菜单项（1: Disabled）不是控制项")

    def test_wanted_controls_use_the_names_this_card_has(self):
        """要设哪些控制项由这张卡实际有什么决定；不碰设备，把查控制项的函数换成假的。"""
        from unittest import mock
        import sources
        card = parse_controls(LIST_CTRLS_OUTPUT)          # 这张卡只有 white_balance_automatic
        cam = sources.V4L2Camera("side", device="/dev/video0", exposure=157, wb=4500)
        cam.device = cam._device
        menus = {"auto_exposure": {1: "Manual Mode", 3: "Aperture Priority Mode"}}
        with mock.patch.object(sources, "v4l2_controls", return_value=card), \
                mock.patch.object(sources, "v4l2_menus", return_value=menus):
            want = cam._wanted_controls()
        self.assertEqual(want, {"exposure_dynamic_framerate": 0, "auto_exposure": 1,
                                "exposure_time_absolute": 157, "white_balance_automatic": 0,
                                "white_balance_temperature": 4500})
        standard = dict(card)
        standard["white_balance_automatic_continuous"] = {"type": "bool", "default": 1, "value": 1}
        with mock.patch.object(sources, "v4l2_controls", return_value=standard):
            want = cam._wanted_controls()
        self.assertIn("white_balance_automatic_continuous", want, "两个都有时用 UVC 标准名")
        self.assertNotIn("white_balance_automatic", want)
        order = list(want)                            # 先关自动，再写手动值
        self.assertLess(order.index("auto_exposure"), order.index("exposure_time_absolute"))
        self.assertLess(order.index("white_balance_automatic_continuous"),
                        order.index("white_balance_temperature"))

        cam = sources.V4L2Camera("side", device="/dev/video8", exposure=157, wb=4500, focus=40)
        cam.device = cam._device
        with mock.patch.object(sources, "v4l2_controls", return_value=card), \
                mock.patch.object(sources, "v4l2_menus", return_value=menus):
            want = cam._wanted_controls()
        self.assertEqual((want["focus_automatic_continuous"], want["focus_absolute"]), (0, 40))
        order = list(want)
        self.assertLess(order.index("focus_automatic_continuous"), order.index("focus_absolute"))

    def test_parse_modes(self):
        from sources import parse_modes
        modes = parse_modes(LIST_FORMATS_OUTPUT)
        self.assertEqual(modes, [("YUYV", "640x480", ["30.000", "24.000"]), ("YUYV", "1920x1080", ["30.000"]),
                                 ("MJPG", "640x480", ["60.000", "30.000"]), ("MJPG", "3840x2160", ["30.000"])])

    def test_wanted_controls_refuse_what_the_card_lacks(self):
        from unittest import mock
        import sources
        card = parse_controls(LIST_CTRLS_OUTPUT)
        menus = {"auto_exposure": {1: "Manual Mode", 3: "Aperture Priority Mode"}}
        with mock.patch.object(sources, "v4l2_menus", return_value=menus), \
                mock.patch.object(sources, "v4l2_controls", return_value=card):
            with self.assertRaisesRegex(ValueError, "没有控制项 gain_z"):
                sources.V4L2Camera("side", device="/dev/video0", ctrls={"gain_z": 3})._wanted_controls()
            no_wb = {k: v for k, v in card.items() if k != "white_balance_temperature"}
            with mock.patch.object(sources, "v4l2_controls", return_value=no_wb):
                with self.assertRaisesRegex(ValueError, "没有白平衡色温"):
                    sources.V4L2Camera("side", device="/dev/video0", wb=4500)._wanted_controls()
            no_focus = {k: v for k, v in card.items() if k != "focus_absolute"}
            with mock.patch.object(sources, "v4l2_menus", return_value=menus), \
                    mock.patch.object(sources, "v4l2_controls", return_value=no_focus):
                with self.assertRaisesRegex(ValueError, "没有手动对焦"):
                    sources.V4L2Camera("side", device="/dev/video0", focus=40)._wanted_controls()
        bare = {k: v for k, v in card.items()
                if not any(t in k for t in ("exposure", "white_balance", "focus"))}
        with mock.patch.object(sources, "v4l2_controls", return_value=bare):
            self.assertEqual(sources.V4L2Camera("side", device="/dev/video0", exposure=None)._wanted_controls(), {},
                             "没要求锁曝光 / 白平衡 / 对焦、也没有降帧开关时，什么都不动")

    def test_v4l2_set_applies_controls_one_at_a_time_in_order(self):
        """回归（三星 SlimFit 实测）：合并成一条 -c 提交时，v4l2-ctl 按编号排序，focus_absolute 排到「关自动对焦」
        前面，报 Input/output error，自动对焦也没关掉。必须一项一条、按给定顺序。"""
        import sources
        import subprocess
        from unittest import mock
        calls = []
        readback = {"focus_automatic_continuous": {"value": 0}, "focus_absolute": {"value": 0}}

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.object(sources, "subprocess") as sub, \
                mock.patch.object(sources, "v4l2_controls", return_value=readback):
            sub.run.side_effect = fake_run
            got = sources.v4l2_set("/dev/video8", {"focus_automatic_continuous": 0, "focus_absolute": 0})
        self.assertEqual([cmd[cmd.index("-c") + 1] for cmd in calls],
                         ["focus_automatic_continuous=0", "focus_absolute=0"], "一条命令只设一项，先关自动再写手动值")
        self.assertEqual(got, {"focus_automatic_continuous": 0, "focus_absolute": 0})
        self.assertEqual(sources.v4l2_set("/dev/video8", {}), {})

    def test_v4l2_set_says_which_control_failed_and_what_was_already_set(self):
        import sources
        import subprocess
        from unittest import mock

        def fake_run(cmd, **kw):
            failed = "focus_absolute" in cmd[cmd.index("-c") + 1]
            return subprocess.CompletedProcess(cmd, 1 if failed else 0, stdout="", stderr="focus_absolute: Input/output error")

        with mock.patch.object(sources, "subprocess") as sub:
            sub.run.side_effect = fake_run
            with self.assertRaisesRegex(ValueError, "设控制项 focus_absolute=0 失败：focus_absolute: Input/output error"
                                                    ".*\\['power_line_frequency'\\] 已经设上了"):
                sources.v4l2_set("/dev/video8", {"power_line_frequency": 1, "focus_absolute": 0})


class TestV4L2ReadLoop(unittest.TestCase):
    """V4L2Camera 打开相机和读帧循环的那一段，用假的 VideoCapture 和假时钟跑（不接相机、不要 OpenCV）。"""

    def run_loop(self, stamps_ms, fps=30):
        """让 read() 依次在给定的时刻（ms）返回一帧；最后一帧处理完就出循环。→ 相机对象"""
        import sources
        from types import SimpleNamespace
        from unittest import mock
        now = [0]
        cam = sources.V4L2Camera("side", device="/dev/video0", fps=fps)

        class FakeCap:
            def __init__(self):
                self.stamps = [int(round(s * MS)) for s in stamps_ms]
                self.reads = 0

            def read(self):
                now[0] = self.stamps[self.reads]
                self.reads += 1
                if self.reads == len(self.stamps):
                    cam._stop.set()
                return True, np.zeros((480, 848, 3), np.uint8)

        with mock.patch.object(sources, "time", SimpleNamespace(monotonic_ns=lambda: now[0])):
            cam._read_loop(FakeCap(), np)
        return cam

    @staticmethod
    def pushed_ms(cam):
        return [round(t / MS, 1) for t, _ in cam._ring]

    def test_steady_stream_pushes_every_frame(self):
        cam = self.run_loop([k * 1000 / 30 for k in range(60)])
        self.assertEqual(len(cam._ring), 60)
        self.assertEqual((cam.n_dropped, cam.gaps), (0, 0))
        self.assertEqual(cam.size, (480, 848))

    def test_backlog_after_a_stall_is_dropped(self):
        """回归：缓冲区不止一个，线程卡过之后队列里积着旧帧（时间戳是 read() 返回时才打的，会把旧图当新图）。
        卡顿后读到的第一帧、紧接着很快来的那一帧都丢掉；之后恢复正常。"""
        cam = self.run_loop([0, 33.3, 66.7, 200.7, 201.7, 235.0, 268.3])      # 卡了约 134 ms，积了 2 帧
        self.assertEqual(self.pushed_ms(cam), [0.0, 33.3, 66.7, 235.0, 268.3])
        self.assertEqual((cam.n_dropped, cam.gaps), (2, 1))                   # 断档只记一次

    def test_a_real_missing_frame_costs_one_more_dropped_frame(self):
        """分不清「线程卡了」还是「相机真的少发了一帧」：按前者处理，多丢一帧，不留时间不准的图。"""
        cam = self.run_loop([0, 33.3, 100.0, 133.3])
        self.assertEqual(self.pushed_ms(cam), [0.0, 33.3, 133.3])
        self.assertEqual((cam.n_dropped, cam.gaps), (1, 1))

    def test_open_asks_for_two_buffers_and_checks_the_size(self):
        """回归（三星 SlimFit 实测）：只申请 1 个缓冲区时相机每隔一帧丢一帧（15.6 fps）；要申请 2 个。"""
        import sys
        import types
        from unittest import mock
        import sources
        calls = []

        class FakeCap:
            give = (848, 480, 30.0)

            def isOpened(self):
                return True

            def set(self, prop, value):
                calls.append((prop, value))

            def get(self, prop):
                return {202: self.give[0], 203: self.give[1], 204: self.give[2]}[prop]

            def release(self):
                calls.append("release")

        cap = FakeCap()
        fake_cv2 = types.SimpleNamespace(
            CAP_V4L2=200, CAP_PROP_FOURCC=201, CAP_PROP_FRAME_WIDTH=202, CAP_PROP_FRAME_HEIGHT=203, CAP_PROP_FPS=204,
            CAP_PROP_BUFFERSIZE=205, VideoWriter_fourcc=lambda *letters: "YUYV", VideoCapture=lambda device, backend: cap)
        cam = sources.V4L2Camera("side", device="/dev/video8")
        with mock.patch.dict(sys.modules, {"cv2": fake_cv2}):
            self.assertIs(cam._open(), cap)
            self.assertEqual(calls, [(201, "YUYV"), (202, 848), (203, 480), (204, 30), (205, 2)])
            self.assertEqual(cam.negotiated, (848, 480, 30.0))
            cap.give = (640, 480, 30.0)                   # 相机只给得出 640×480：不将就，关掉、报错
            with self.assertRaisesRegex(RuntimeError, "没有给出要的 848×480，实际是 640×480"):
                cam._open()
        self.assertEqual(calls[-1], "release")
        self.assertEqual(sources.V4L2Camera.BUFFERS, 2)


try:
    import cv2  # noqa: F401
    HAVE_CV2 = True
except Exception:  # pragma: no cover
    HAVE_CV2 = False


@unittest.skipUnless(HAVE_CV2, "这个环境没有 OpenCV（解 JPEG 要用）")
class TestTeleimagerCamera(unittest.TestCase):
    """按 teleimager 的线上格式（一条消息 = JPEG 字节）喂给它，看解出来对不对。"""

    def test_decodes_jpeg_to_rgb_and_skips_garbage(self):
        import cv2
        import zmq
        from sources import TeleimagerCamera
        bgr = np.empty((480, 848, 3), np.uint8)
        bgr[...] = (10, 100, 200)                      # OpenCV 的 BGR：即 RGB (200, 100, 10)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.assertTrue(ok)
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        endpoint = f"tcp://127.0.0.1:{port}"
        cam = TeleimagerCamera("wrist", endpoint)
        cam.start()
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        pub.setsockopt(zmq.CONFLATE, 1)
        pub.setsockopt(zmq.SNDHWM, 1)
        pub.bind(endpoint)
        stop = threading.Event()

        def pump():
            while not stop.is_set():
                pub.send(jpg.tobytes())
                time.sleep(1.0 / 30.0)
        th = threading.Thread(target=pump, daemon=True)
        th.start()
        try:
            time.sleep(0.8)
            pub.send(b"this is not a jpeg")
            time.sleep(0.1)
        finally:
            stop.set()
            th.join(timeout=2)
            cam.stop()
            pub.close(linger=0)
            ctx.term()
        rgb, t = cam.latest()
        self.assertIsNotNone(rgb, "一帧都没收到")
        self.assertEqual((rgb.shape, rgb.dtype), ((480, 848, 3), np.uint8))
        self.assertEqual(cam.size, (480, 848))          # 尺寸是从第一帧读来的，不是写死的
        self.assertIn("848×480", cam.describe())
        self.assertTrue(np.allclose(rgb[240, 424], (200, 100, 10), atol=14), f"解出来是 {rgb[240, 424]}（应为 RGB 200,100,10）")
        self.assertGreater(t, 0)
        self.assertGreaterEqual(cam.fps, 20.0)
        self.assertEqual(cam.n_bad, 1, "解不出来的消息记一笔、跳过，线程不死")

    def test_backlog_keeps_only_the_newest_frame(self):
        """积压（线程刚被卡过）时只留最新的一条，丢掉的旧帧计数；缓冲不是 ZMQ 层合并的。"""
        import cv2
        import zmq
        from sources import TeleimagerCamera
        ok, jpg = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 50])
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        endpoint = f"tcp://127.0.0.1:{port}"
        cam = TeleimagerCamera("wrist", endpoint)
        cam.start()
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        pub.setsockopt(zmq.SNDHWM, 1000)
        pub.bind(endpoint)
        try:
            time.sleep(0.4)                              # 等订阅连上
            t_burst = time.monotonic_ns()
            for _ in range(200):                         # 突发：发得比解得快
                pub.send(jpg.tobytes())
            time.sleep(0.5)
        finally:
            cam.stop()
            pub.close(linger=0)
            ctx.term()
        self.assertGreaterEqual(cam.n_dropped, 1, "突发期间应有积压并被丢弃")
        self.assertLessEqual(cam._n + cam.n_dropped, 200 + 5)
        rgb, t = cam.latest()
        self.assertIsNotNone(rgb)
        self.assertGreaterEqual(t, t_burst, "留下的是最新的那条")
        self.assertEqual(cam.gaps, 0, "丢旧帧不算相机断流")

    def _feed(self, first, then=None, n_first=6, n_then=10):
        """起一个相机和一个发布器：先发 first 这种帧 n_first 帧，再发 then 这种帧、直到相机出错或发满 n_then 帧。
        → 相机对象（已停）。"""
        import zmq
        from sources import TeleimagerCamera
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        endpoint = f"tcp://127.0.0.1:{port}"
        cam = TeleimagerCamera("wrist", endpoint)
        cam.start()
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        pub.bind(endpoint)
        try:
            time.sleep(0.4)
            for _ in range(n_first):
                pub.send(first.tobytes())
                time.sleep(0.05)
            if then is not None:
                for _ in range(n_then):
                    pub.send(then.tobytes())
                    time.sleep(0.05)
                    if cam.error is not None:
                        break
        finally:
            cam.stop()
            pub.close(linger=0)
            ctx.term()
        return cam

    def test_size_comes_from_the_first_frame_and_must_stay_constant(self):
        """画面多大由 TeleRobot 定：这里不写死，以第一帧为准；之后变了才报错（数据集的特征按第一帧的高宽建）。"""
        import cv2
        wide = cv2.imencode(".jpg", np.zeros((480, 848, 3), np.uint8))[1]
        small = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1]      # 原先的 4:3 档
        cam = self._feed(wide, small)
        self.assertIsInstance(cam.error, RuntimeError)
        self.assertIn("第一帧是 848×480，现在这一帧是 640×480", str(cam.error))
        self.assertEqual(cam.size, (480, 848))          # 报错也不改口

    def test_first_frame_decides_even_for_a_non_default_size(self):
        """TeleRobot 还按 640×480 发的话，录制器照收，尺寸记成 480×640——不会悄悄按 848×480 去建数据集。"""
        import cv2
        small = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1]
        cam = self._feed(small, n_first=6, then=None)
        self.assertIsNone(cam.error, cam.error)
        rgb, _ = cam.latest()
        self.assertEqual((rgb.shape, cam.size), ((480, 640, 3), (480, 640)))
        self.assertIn("640×480", cam.describe())


SMALL = (480, 640)        # 测试里合成画面的尺寸（高, 宽）。比正式的 848×480 小，写数据集快；尺寸本身是任意的


def make_episode(n, cameras=("wrist", "side"), root_t=10_000_000_000, cam_offset_ms=None, size=SMALL):
    """一条定稿后的合成示范，n 帧。实测角 = READY + 0.01×帧号，命令角 q_target = READY − 0.02×帧号
    （两者斜率不同，谁是谁一眼能分清；action[j] = q_target[j+2]）。
    腕部图：红通道 = 帧号；第二路图：蓝通道 = 255 − 帧号。两路时间戳相对关节帧各偏一点（默认 wrist +10 / side −7 ms）。
    size 是画面的 (高, 宽)；给个字典就是各路各用各的（没给的用 SMALL）。"""
    from recorder import ACTION_LEAD, Episode
    cam_offset_ms = cam_offset_ms or {"wrist": 10, "side": -7}
    sizes = {c: tuple(size.get(c, SMALL) if isinstance(size, dict) else size) for c in cameras}
    ep = Episode(cameras)
    for k in range(n + ACTION_LEAD):               # 多录 ACTION_LEAD 帧，定稿时去掉
        images, t_cam = {}, {}
        for c in cameras:
            img = np.zeros((sizes[c][0], sizes[c][1], 3), np.uint8)
            if c == "wrist":
                img[..., 0] = k % 256
            else:
                img[..., 2] = 255 - k % 256
            images[c] = img
            t_cam[c] = root_t + k * 50 * MS + cam_offset_ms.get(c, 0) * MS
        ep.add([READY[i] + k * 0.01 for i in range(7)], [READY[i] - k * 0.02 for i in range(7)],
               root_t + k * 50 * MS, images, t_cam)
    assert ep.finalize() == n
    return ep


import lerobot_writer  # noqa: E402  （先导入它：里面设离线模式，要排在 LeRobot 之前）

try:
    import lerobot  # noqa: F401
    HAVE_LEROBOT = True
except Exception:  # pragma: no cover
    HAVE_LEROBOT = False


@unittest.skipUnless(HAVE_LEROBOT, "这个环境没装 LeRobot")
class TestLeRobotWriter(unittest.TestCase):
    CAMERAS = ("wrist", "side")

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="p23_writer_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def episode(self, n, **kw):
        return make_episode(n, **kw)

    def test_roundtrip_both_codecs_two_cameras(self):
        from lerobot_writer import (ACTION_KEY, Q_TARGET_KEY, STATE_KEY, T_ARM_KEY, LeRobotWriter, cameras_of,
                                    image_key, load_dataset, t_cam_key)
        for vcodec in ("libsvtav1", "h264"):
            with self.subTest(vcodec=vcodec):
                root = self.tmp / vcodec
                w = LeRobotWriter(root, vcodec=vcodec)
                self.assertEqual(w.n_episodes, 0)
                w.warmup({c: SMALL for c in self.CAMERAS})   # 启动即建好空数据集（按各路的尺寸建特征）；先写进作废区也不该把目录占住
                self.assertEqual(w.n_episodes, 0)
                (root / "episodes.jsonl").write_text("{}\n")   # 录制器的日志就放在数据集目录里
                a = w.save_episode(self.episode(30))
                b = w.save_episode(self.episode(40))
                self.assertEqual((a["episode_index"], b["episode_index"]), (0, 1))
                self.assertEqual(w.n_episodes, 2)
                ds = load_dataset(root)
                self.assertEqual((len(ds), ds.num_episodes, ds.fps), (70, 2, 20))
                self.assertEqual(cameras_of(ds.meta.features), {"wrist": (480, 640), "side": (480, 640)})
                for c in self.CAMERAS:
                    vi = ds.meta.features[image_key(c)]["info"]
                    self.assertEqual(vi.get("video.codec"), {"libsvtav1": "av1"}.get(vcodec, vcodec))
                hf = ds.hf_dataset
                got_state = np.array(hf[STATE_KEY], np.float32)
                got_action = np.array(hf[ACTION_KEY], np.float32)
                self.assertEqual(got_state.shape, (70, 7))
                np.testing.assert_allclose(got_state[5], [READY[i] + 0.05 for i in range(7)], atol=1e-5)
                got_q = np.array(hf[Q_TARGET_KEY], np.float32)
                # 全局第 35 帧 = 第 2 条（从 30 起）的第 5 帧
                np.testing.assert_allclose(got_q[35], [READY[i] - 0.02 * 5 for i in range(7)], atol=1e-5)
                np.testing.assert_allclose(got_action[35], [READY[i] - 0.02 * (5 + 2) for i in range(7)], atol=1e-5)
                # 整个数据集：action[j] = q_target[j+2]（每条内部；最后 2 帧的 q_target 没有对应的 action）
                for lo, hi in ((0, 30), (30, 70)):
                    np.testing.assert_allclose(got_action[lo:hi - 2], got_q[lo + 2:hi], atol=1e-5)
                self.assertEqual({k for k in ds.meta.features if k.startswith("observation")},
                                 {"observation.images.side", "observation.images.wrist", "observation.state"},
                                 "q_target 和时间戳不带 observation. 前缀，不会被当成策略输入")
                for extra in (Q_TARGET_KEY, T_ARM_KEY, t_cam_key("wrist"), t_cam_key("side")):
                    self.assertIn(extra, hf.column_names)
                arm = np.array(hf[T_ARM_KEY], np.int64)
                self.assertTrue((np.diff(arm[:30]) == 50 * MS).all())
                np.testing.assert_array_equal(np.array(hf[t_cam_key("wrist")]) - arm, 10 * MS)
                np.testing.assert_array_equal(np.array(hf[t_cam_key("side")]) - arm, -7 * MS)
                self.assertEqual({ds[i]["task"] for i in (0, 65)}, {"pick up the bottle"})
                item = ds[65]                             # 第 2 条的第 35 帧
                for c, expect in (("wrist", 35), ("side", 255 - 35)):
                    img = item[image_key(c)]
                    self.assertEqual(tuple(img.shape), (3, 480, 640))
                    ch = 0 if c == "wrist" else 2
                    self.assertAlmostEqual(float(img[ch].mean()), expect / 255, delta=0.03,
                                           msg=f"{c} 通道 {ch} 应是 {expect}")
                self.assertEqual(list(root.glob("images/**/*.png")), [], "编码完临时 PNG 应已删除")

    def test_rejected_first_does_not_block_kept(self):
        """第一条就作废：作废区先建出来，训练集目录随后仍然能写。"""
        from lerobot_writer import LeRobotWriter
        root = self.tmp / "rej_first"
        kept, rej = LeRobotWriter(root), LeRobotWriter(root / "rejected")
        kept.warmup({c: SMALL for c in self.CAMERAS})
        rej.save_episode(self.episode(20))
        (root / "episodes.jsonl").write_text("{}\n")
        self.assertEqual(kept.save_episode(self.episode(20))["episode_index"], 0)
        self.assertEqual((kept.n_episodes, rej.n_episodes), (1, 1))
        self.assertFalse((root / "rejected" / "episodes.jsonl").exists())

    def test_codec_mismatch_refused(self):
        from lerobot_writer import LeRobotWriter
        LeRobotWriter(self.tmp / "mix", vcodec="h264").save_episode(self.episode(12))
        with self.assertRaisesRegex(RuntimeError, "不能混着写"):
            LeRobotWriter(self.tmp / "mix", vcodec="libsvtav1").save_episode(self.episode(12))

    def test_each_camera_keeps_its_own_frame_size(self):
        """特征里视频的高宽按各路相机第一帧的实际尺寸各记一份，两路可以不一样；再往里写尺寸不同的条目会被拒。"""
        from lerobot_writer import LeRobotWriter, cameras_of, image_key, load_dataset
        sizes = {"wrist": (480, 848), "side": (240, 320)}
        root = self.tmp / "sizes"
        LeRobotWriter(root).save_episode(self.episode(12, size=sizes))
        ds = load_dataset(root)
        self.assertEqual(cameras_of(ds.meta.features), sizes)
        self.assertEqual(tuple(ds[3][image_key("wrist")].shape), (3, 480, 848))
        self.assertEqual(tuple(ds[3][image_key("side")].shape), (3, 240, 320))
        with self.assertRaisesRegex(RuntimeError, "已有的相机是"):      # 腕部换了个尺寸
            LeRobotWriter(root).save_episode(self.episode(12, size={"wrist": (480, 640), "side": (240, 320)}))

    def test_camera_set_mismatch_refused(self):
        """已有两路的数据集不能再写只有一路的条目，反过来也不行。"""
        from lerobot_writer import LeRobotWriter
        LeRobotWriter(self.tmp / "two").save_episode(self.episode(12))
        with self.assertRaisesRegex(RuntimeError, "已有的相机是"):
            LeRobotWriter(self.tmp / "two").save_episode(self.episode(12, cameras=("wrist",)))
        LeRobotWriter(self.tmp / "one").save_episode(self.episode(12, cameras=("wrist",)))
        with self.assertRaisesRegex(RuntimeError, "已有的相机是"):
            LeRobotWriter(self.tmp / "one").save_episode(self.episode(12))

    def test_bad_vcodec(self):
        from lerobot_writer import LeRobotWriter
        with self.assertRaises(ValueError):
            LeRobotWriter(self.tmp / "x", vcodec="av1_nvenc")

    def test_loading_an_empty_dataset_says_so_instead_of_calling_the_hub(self):
        """录的几条全被作废时训练集是空的。LeRobot 0.7.0 读不了空数据集，会转去 Hub 上找，离线模式下报的是一句
        HuggingFace 离线错误——要换成一句人话。"""
        from lerobot_writer import LeRobotWriter, load_dataset
        root = self.tmp / "empty"
        LeRobotWriter(root).warmup()                      # 录制器一启动就建好的空数据集
        with self.assertRaisesRegex(RuntimeError, "训练集里一条都没有"):
            load_dataset(root)
        with self.assertRaisesRegex(FileNotFoundError, "不是 LeRobot 数据集目录"):
            load_dataset(self.tmp / "nope")


@unittest.skipUnless(HAVE_LEROBOT, "这个环境没装 LeRobot")
class TestCheckScripts(unittest.TestCase):
    """验收脚本 1、2 在两路相机的数据集上各跑一遍。"""

    @classmethod
    def setUpClass(cls):
        from lerobot_writer import LeRobotWriter
        cls.tmp = Path(tempfile.mkdtemp(prefix="p23_check_"))
        cls.good = LeRobotWriter(cls.tmp / "good")               # 配对差每帧恒定：wrist +10 / side −7 ms
        cls.good.save_episode(make_episode(40))
        cls.good.save_episode(make_episode(40))
        LeRobotWriter(cls.tmp / "bad").save_episode(             # 腕部差 31 ms，超了
            make_episode(40, cam_offset_ms={"wrist": 31, "side": -7}))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @staticmethod
    def assert_row(text, camera, d_min, d_max, d_absmax):
        """表里某一路那一行的三个配对差数字（列宽随数字变，按空白切开放宽匹配）。"""
        import re
        pattern = rf"^\s*\d+\s+\d+\s+[\d.]+\s+{camera}\s+{d_min}\s+{d_max}\s+{d_absmax}\s"
        assert re.search(pattern, text, re.M), f"没找到 {camera} 的这一行 {d_min} / {d_max} / {d_absmax}：\n{text}"

    def test_check_sync_passes_within_limit_and_fails_beyond(self):
        import check_sync
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = check_sync.main([str(self.tmp / "good")])
        text = out.getvalue()
        self.assertEqual(rc, 0, text)
        self.assertIn("相机 2 路：side、wrist", text)
        self.assertEqual(len(text.splitlines()), 13, text)      # 表头 3 行 + 2 条 × 2 路 + 空行 + 小结 5 行
        self.assert_row(text, "side", r"-7\.0", r"-7\.0", r"7\.0")
        self.assert_row(text, "wrist", r"10\.0", r"10\.0", r"10\.0")
        self.assertIn("结论：通过", text)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = check_sync.main([str(self.tmp / "bad")])
        self.assertEqual(rc, 1)
        self.assert_row(out.getvalue(), "wrist", r"31\.0", r"31\.0", r"31\.0")
        self.assertIn("wrist", out.getvalue().split("最大 31.0 ms")[0])
        self.assertIn("结论：不通过", out.getvalue())

    def test_check_sync_refuses_foreign_dataset(self):
        import check_sync
        with self.assertRaises(SystemExit):
            check_sync.load_episodes(self.tmp)                   # 目录里没有 data/，是几句话不是 traceback

    def test_check_dataset_loads_decodes_and_plots(self):
        import check_dataset
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = check_dataset.main([str(self.tmp / "good")])
        text = out.getvalue()
        self.assertEqual(rc, 0, text)
        self.assertIn("相机 2 路：side、wrist", text)
        self.assertIn("抽帧解码：12 帧（6 个时刻 × 2 路）里解出 12 帧", text)
        self.assertIn("结论：通过", text)
        self.assertTrue((self.tmp / "good" / "check_dataset.png").is_file())
        self.assertTrue((self.tmp / "good" / "check_dataset_frames.png").is_file())
        for name, why in (("nope", "不是 LeRobot 数据集目录"), ("empty", "训练集里一条都没有")):
            if name == "empty":
                from lerobot_writer import LeRobotWriter
                LeRobotWriter(self.tmp / "empty").warmup()       # 全被作废：训练集是空的
            err = io.StringIO()
            with contextlib.redirect_stderr(err):                # 一句报错 + 退出码 1，不是一屏 traceback
                rc = check_dataset.main([str(self.tmp / name)])
            self.assertEqual(rc, 1)
            self.assertIn(why, err.getvalue())


try:
    import record  # noqa: E402  （它要 d1t_sdk：导入不了的环境里下面这一组跳过）
except ImportError:
    record = None


@unittest.skipUnless(record is not None, "这个环境导入不了 record.py（要 d1t_sdk）")
class TestRecordArgs(unittest.TestCase):
    """record.py 的命令行：第二路的尺寸参数、各路相机对象、--list-cameras 的模式表。不开相机、不连臂。"""

    def test_side_defaults(self):
        """分辨率 848×480、曝光 1250、白平衡 5000 K、对焦 0、电源频率 50 Hz。"""
        args = record.parse_args([])
        self.assertEqual((args.side_width, args.side_height, args.side_fps), (848, 480, 30))
        self.assertEqual((args.side_exposure, args.side_wb, args.side_focus, args.side_power_line),
                         (1250, 5000, 0, 50))
        self.assertIn(record.parse_args([]).side_exposure, record.SIDE_EXPOSURE_STEPS, "默认曝光必须是相机认的档位")
        args = record.parse_args(["--side-width", "640", "--side-height", "480", "--side-exposure", "625"])
        self.assertEqual((args.side_width, args.side_height, args.side_exposure), (640, 480, 625))

    def test_episode_limits_default(self):
        """单条上限 45 s（定义 #9）、最短 2 s、配对差上限 25 ms（定义 #11），和 Recorder 的默认值一致。"""
        args = record.parse_args([])
        self.assertEqual((args.max_episode_s, args.min_episode_s, args.max_pair_ms), (45.0, 2.0, 25.0))

    def test_build_cameras_gives_each_camera_its_size(self):
        from sources import V4L2Camera
        cams = record.build_cameras(record.parse_args([]))
        self.assertEqual(sorted(cams), ["side", "wrist"])
        self.assertIsInstance(cams["side"], V4L2Camera)      # 只是建对象，没开设备
        self.assertEqual((cams["side"]._width, cams["side"]._height, cams["side"]._fps), (848, 480, 30))
        self.assertEqual((cams["side"]._exposure, cams["side"]._wb, cams["side"]._focus, cams["side"]._power_line_hz),
                         (1250, 5000, 0, 50), "锁定的值原样交给相机对象")
        cams = record.build_cameras(record.parse_args(["--cameras", "side", "--side-width", "640"]))
        self.assertEqual((cams["side"]._width, cams["side"]._height), (640, 480))
        cams = record.build_cameras(record.parse_args(["--fake-camera"]))    # 假相机按默认分辨率出帧
        self.assertEqual({c.size for c in cams.values()}, {(480, 848)})

    def test_list_cameras_lists_every_mode_and_marks_the_requested_one(self):
        """模式表全列（不再只列一种分辨率），要的那一档做记号；相机没有这一档就明说，退出码 1。"""
        import subprocess
        from unittest import mock
        modes_text = ("[0]: 'YUYV' (YUYV 4:2:2)\n"
                      "\tSize: Discrete 640x480\n"
                      "\t\tInterval: Discrete 0.033s (30.000 fps)\n"
                      "\t\tInterval: Discrete 0.041s (24.000 fps)\n"
                      "\tSize: Discrete 848x480\n"
                      "\t\tInterval: Discrete 0.033s (30.000 fps)\n"
                      "[1]: 'MJPG' (Motion-JPEG, compressed)\n"
                      "\tSize: Discrete 1920x1080\n"
                      "\t\tInterval: Discrete 0.033s (30.000 fps)\n")   # v4l2-ctl --list-formats-ext 的原样格式

        def fake_run(cmd, **kw):
            return subprocess.CompletedProcess(cmd, 0, stdout=modes_text if "--list-formats-ext" in cmd else "控制项表",
                                                stderr="")

        with mock.patch.object(record, "list_v4l2_devices",
                               return_value=[("4K SlimFit Cam", ["/dev/video9", "/dev/video10"])]), \
                mock.patch.object(record, "find_v4l2_device", return_value=("4K SlimFit Cam", "/dev/video9")), \
                mock.patch.object(record, "device_users", return_value=[]), \
                mock.patch.object(record, "subprocess") as sub:
            sub.run.side_effect = fake_run
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = record.list_cameras(record.parse_args([]))
            self.assertEqual(rc, 0)
            text = out.getvalue()
            self.assertIn("第二路相机：4K SlimFit Cam → /dev/video9", text)
            for line in ("YUYV  640x480    30.000 / 24.000", "YUYV  848x480    30.000   ← 录制器要的",
                         "MJPG  1920x1080  30.000"):
                self.assertIn(line, text)
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = record.list_cameras(record.parse_args(["--side-width", "1234"]))
            self.assertEqual(rc, 1)
            self.assertIn("表里没有 YUYV 1234×480", err.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
