#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_policy_loop — run_policy.py 主循环和两道闸的离线测试：不连臂、不开相机、不用 torch / LeRobot。

    python3 tools/act/test_policy_loop.py

假臂（FakeArm）照 d1t_sdk + 控制器的行为搭：每调一次 wait_frame() 走一拍（50 ms，不真等）；stream_joints()
只是登记最新目标，SDK 每帧把它发出去；命令下一拍生效；控制器每拍每个关节最多走 5°。假策略按给定的计划出命令。
用它验证：正常跑到 --max-s、保持结束、两道闸各自拦停（越界的那条不发、臂 stream_stop 在上一条命令上）、
推理超时、NaN、控制器 ESTOP、推理慢过一拍时发生什么。
需要 numpy。上位机上另有一组核对 policy_loop 里的常量和 d1t_sdk / pico_teleop 一致（导入不了就跳过）。
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent / "recorder"), str(HERE.parent), str(HERE.parents[1] / "sdk")):
    if p not in sys.path:                              # HERE.parent = tools/：让 `from pico_teleop.goto import` 找得到
        sys.path.insert(0, p)

import policy_loop as pl  # noqa: E402

READY = list(pl.READY_Q_DEG) + [pl.grip_open_deg()]
FAR = [10.0, -50.0, 50.0, 10.0, 20.0, -10.0, 30.0]      # 一个离准备位很远的姿态（各轴都在硬限位内）


class FakeArm:
    """假控制器 + 假 SDK。sent 是真正发出去的流式命令（每个 ArmState 帧一条，同 d1t_sdk 的发送线程）。"""

    def __init__(self, q0, period_s=0.05):
        self.period_ns = int(round(period_s * 1e9))
        self.t_ns = 10_000_000_000
        self.q_target = np.array(q0, float)       # 控制器正在执行的目标 = state()["cmd_deg"]
        self.q = np.array(q0, float)              # 实测角
        self.stream_target = None                 # stream_joints() 设的最新目标（SDK 下一帧发）
        self._pending = None                      # 已发出、下一拍生效的目标
        self.streaming = False
        self.ctrl_state = pl.CTRL_HOLD
        self.events, self.sent = [], []

    def wait_frame(self, timeout_s=1.0):
        self.t_ns += self.period_ns
        if self._pending is not None:
            self.q_target, self._pending = self._pending, None
        if self.streaming:
            self.sent.append(np.array(self.stream_target))
            self._pending = np.array(self.stream_target)
        self.q += np.clip(self.q_target - self.q, -5.0, 5.0)

    def state(self, timeout_s=5.0):
        return {"meas_deg": [float(v) for v in self.q], "cmd_deg": [float(v) for v in self.q_target],
                "ctrl_state": self.ctrl_state}

    def stream_start(self):
        self.streaming = True
        self.stream_target = np.array(self.q_target)
        self.events.append("stream_start")

    def stream_joints(self, q_deg, j6_deg=None):
        if not self.streaming:
            raise RuntimeError("未在流式（先 stream_start()）")
        target = np.array(list(q_deg) + [self.stream_target[6] if j6_deg is None else j6_deg], float)
        for i, (lo, hi) in enumerate(pl.hard_limits()):    # 同 d1t_sdk：越硬限位直接抛，不发
            if not lo <= target[i] <= hi:
                raise RuntimeError(f"joint {i} (J{i}) = {target[i]:.1f}° 超出 [{lo:.1f}, {hi:.1f}]")
        self.stream_target = target

    def stream_stop(self):
        self.streaming = False
        self.q_target = np.array(self.stream_target)
        self.events.append("stream_stop")


class FakeArmSource:
    """同 sources.ArmSource 的接口，时间用假臂的时钟（真 ArmSource 打的是单调时钟）。"""

    def __init__(self, arm: FakeArm):
        self.arm, self._t_ns = arm, 0

    def wait_frame(self, timeout_s=1.0):
        self.arm.wait_frame(timeout_s)
        self._t_ns = self.arm.t_ns
        return self._t_ns

    def sample(self):
        st = self.arm.state()
        return st["meas_deg"], st["cmd_deg"], self._t_ns


class FakeCam:
    """最新一帧比当前拍早 10 ms；size 同 sources.CameraSource。"""

    def __init__(self, arm: FakeArm, frame=None):
        self.arm, self.frame = arm, frame

    def latest(self):
        if self.frame is None:
            return None, 0
        return self.frame, self.arm.t_ns - 10_000_000


class FakePolicy:
    """plan(k, state7) → 这一拍的命令；ms 是「推理耗时」（None = 从队列里取的）。"""

    def __init__(self, plan, ms=5.0):
        self.plan, self.ms, self.k, self.resets = plan, ms, 0, 0
        self.queued = 0

    def reset(self):
        self.resets += 1
        self.k = 0

    def __call__(self, images, state7):
        action = self.plan(self.k, state7)
        self.k += 1
        return action, self.ms


def ramp(k, state7, step=1.0):
    """J0 每拍 +step°，其余不动。"""
    cmd = list(READY)
    cmd[0] += step * (k + 1)
    return cmd


def run(plan, ms=5.0, max_s=2.0, arm=None, gates=None, cams=None, **kw):
    """跑一条，返回 (结果, 假臂, 假策略)。进度文字收进 result["report"]，不打到终端。"""
    arm = arm or FakeArm(READY)
    policy = FakePolicy(plan, ms)
    cameras = cams if cams is not None else {"wrist": FakeCam(arm, np.zeros((4, 6, 3), np.uint8)),
                                             "side": FakeCam(arm, np.zeros((4, 6, 3), np.uint8))}
    lines = []
    result = pl.run_loop(arm, FakeArmSource(arm), cameras, policy, gates or pl.SafetyGates(), max_s,
                         report=lines.append, **kw)
    result["report"] = lines
    return result, arm, policy


class TestArmModel(unittest.TestCase):
    def test_hard_limits_come_from_arm_model(self):
        self.assertEqual(pl.hard_limits(), [(-163.0, 163.0), (-90.3, 97.0), (-97.0, 89.0), (-163.0, 166.0),
                                            (-96.0, 113.0), (-166.0, 162.0), (-30.0, 64.5)])

    def test_grip_open_is_the_widest_row_of_the_table(self):
        self.assertAlmostEqual(pl.grip_open_deg(), 64.2)

    def test_ready_pose_is_the_data_definition_value(self):
        self.assertEqual(pl.READY_Q_DEG, (0.0, -40.0, 60.0, 0.0, 30.0, 0.0))


class TestGates(unittest.TestCase):
    def test_normal_command_passes(self):
        gates = pl.SafetyGates()
        gates.check(READY, ramp(0, None))

    def test_jump_boundary(self):
        gates = pl.SafetyGates(max_step_deg=10.0)
        cmd = list(READY)
        cmd[2] += 10.0                       # 正好到阈值：不拦
        gates.check(READY, cmd)
        cmd[2] += 0.01
        with self.assertRaises(pl.GateTrip) as ctx:
            gates.check(READY, cmd)
        self.assertEqual(ctx.exception.reason, "jump")
        self.assertEqual([j for j, _ in ctx.exception.offenders], ["J2"])
        self.assertIn("10.01°", str(ctx.exception))

    def test_limit_gate(self):
        gates = pl.SafetyGates(soft_limits=pl.soft_limits_from_range([-5.0] * 6 + [0.0], [5.0] * 6 + [60.0],
                                                                     margin_deg=0.0))
        cmd = list(FAR)
        cmd[0], cmd[1], cmd[2], cmd[3], cmd[4], cmd[5], cmd[6] = 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 60.0   # 正好在软限位上
        gates.check(cmd, cmd)                                   # 和上一拍相同：不拦
        prev = list(cmd)
        cmd[4] = 5.01
        with self.assertRaises(pl.GateTrip) as ctx:
            gates.check(prev, cmd)
        self.assertEqual((ctx.exception.reason, ctx.exception.offenders[0][0]), ("limit", "J4"))
        cmd[4], cmd[6] = 5.0, -0.01                    # 下界之外
        with self.assertRaises(pl.GateTrip) as ctx:
            gates.check(prev, cmd)
        self.assertEqual(ctx.exception.offenders[0][0], "J6")

    def test_jump_is_checked_before_limit(self):
        """两个都越了，报跳变：那一条命令哪儿都没到，先说最危险的。"""
        gates = pl.SafetyGates(soft_limits=pl.soft_limits_from_range([-5.0] * 7, [5.0] * 7, margin_deg=0.0))
        with self.assertRaises(pl.GateTrip) as ctx:
            gates.check([0.0] * 7, [40.0] * 7)
        self.assertEqual(ctx.exception.reason, "jump")

    def test_nan_and_wrong_shape(self):
        gates = pl.SafetyGates()
        cmd = list(READY)
        cmd[3] = float("nan")
        with self.assertRaises(pl.GateTrip) as ctx:
            gates.check(READY, cmd)
        self.assertEqual((ctx.exception.reason, ctx.exception.offenders), ("nan", [("J3", "NaN/Inf")]))
        with self.assertRaises(pl.GateTrip) as ctx:
            gates.check(READY, cmd[:6])
        self.assertEqual(ctx.exception.reason, "nan")

    def test_bad_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            pl.SafetyGates(max_step_deg=0.0)
        with self.assertRaises(ValueError):
            pl.SafetyGates(soft_limits=[(-200.0, 0.0)] + [(-1.0, 1.0)] * 6)      # J0 超出硬限位
        with self.assertRaises(ValueError):
            pl.SafetyGates(soft_limits=[(5.0, -5.0)] + [(-1.0, 1.0)] * 6)        # lo > hi
        with self.assertRaises(ValueError):
            pl.SafetyGates(soft_limits=[(-1.0, 1.0)] * 3)
        with self.assertRaises(ValueError):
            pl.SafetyGates(limit_tol_deg=-1.0)

    def test_overshoot_at_a_hard_limit_is_clamped(self):
        """回归：准备位时夹爪全开，J6 正好在硬限位 64.5° 上，Mock 模型给出的 J6
        一路偏高（第一条 67.29°，第 113 拍 67.82°），原先被软限位闸拦下。规则：落在硬限位上的那一侧，
        夹爪全开侧一律夹回，其它超不到 3° 的夹回；再出去、或者超的是硬限位里面的软限位，照拦。"""
        rng_min, rng_max = [-24.85, -40.0, 48.44, -163.0, 1.54, -165.98, -11.1], [0.0, -16.28, 66.86, 37.57, 113.0, 161.64, 64.5]
        gates = pl.SafetyGates(soft_limits=pl.soft_limits_from_range(rng_min, rng_max, 10.0))
        ready = list(pl.READY_Q_DEG) + [64.2]
        cmd = list(ready)
        cmd[6] = 67.29                                   # 超 J6 硬限位 2.79°
        sent = gates.check(ready, cmd)
        self.assertEqual(sent[6], 64.5)                  # 夹回硬限位
        np.testing.assert_allclose(sent[:6], cmd[:6])
        self.assertEqual(gates.clamped_joints(cmd, sent), ["J6"])
        for value in (67.82, 68.0, 80.0):                # 夹爪全开侧：超多少都夹回（「比全开更开」做不到，没有危险）
            cmd[6] = value
            self.assertEqual(gates.check(ready, cmd)[6], 64.5, value)
        near = list(ready)
        near[3] = -160.0                                # 上一拍 J3 已在限位附近（示范里 J3 到过 −163）
        cmd[6], cmd[3] = 64.2, -165.0                   # J3 下界：超 2°，在容忍度之内 → 夹回
        sent = gates.check(near, cmd)
        self.assertEqual((sent[3], gates.clamped_joints(cmd, sent)), (-163.0, ["J3"]))
        cmd[3] = -167.0                                 # 超 4° > 容忍度 3°：模型跑飞了，拦
        with self.assertRaises(pl.GateTrip) as ctx:
            gates.check(near, cmd)
        self.assertEqual((ctx.exception.reason, ctx.exception.offenders[0][0]), ("limit", "J3"))
        prev = list(ready)
        prev[6] = -15.0                                # 上一拍夹爪半开（示范范围里）
        cmd = list(prev)
        cmd[6] = -24.0                                 # 往闭合方向超了软限位下界 −21.1（在硬限位 −30 里面）：拦
        with self.assertRaises(pl.GateTrip) as ctx:
            gates.check(prev, cmd)
        self.assertEqual((ctx.exception.reason, ctx.exception.offenders[0][0]), ("limit", "J6"))

    def test_overshoot_past_a_soft_limit_inside_the_hard_limit_still_trips(self):
        """软限位在硬限位里面的那一侧不夹：J1 的示范范围 −40…−16.28，软限位 −50…−6.28，命令 −5° 就拦。"""
        soft = pl.soft_limits_from_range([-24.85, -40.0, 48.44, 0.0, 1.54, 0.0, -11.1], [0.0, -16.28, 66.86, 69.95, 35.22, 88.42, 64.5])
        gates = pl.SafetyGates(soft_limits=soft)
        cmd = list(pl.READY_Q_DEG) + [64.2]
        cmd[1] = -5.0
        with self.assertRaises(pl.GateTrip) as ctx:
            gates.check(cmd, cmd)
        self.assertEqual((ctx.exception.reason, ctx.exception.offenders[0][0]), ("limit", "J1"))
        self.assertIn("J1", gates.describe() or "")

    def test_check_returns_the_command_unchanged_when_nothing_is_wrong(self):
        gates = pl.SafetyGates()
        cmd = list(pl.READY_Q_DEG) + [64.2]
        sent = gates.check(cmd, cmd)
        np.testing.assert_array_equal(sent, cmd)
        self.assertEqual(gates.clamped_joints(cmd, sent), [])

    def test_soft_limits_from_range(self):
        soft = pl.soft_limits_from_range([-24.85, 0.0, float("nan"), 60.0, 0.0, 0.0, -30.0],
                                         [0.0, 163.0, 0.0, 70.0, 0.0, 0.0, 64.5], margin_deg=10.0)
        self.assertEqual(soft[0], (-34.85, 10.0))                # 正常外扩
        self.assertEqual(soft[1], (-10.0, 97.0))                 # 上界夹到 J1 的硬限位 97
        self.assertEqual(soft[2], pl.hard_limits()[2])           # 范围里有 NaN：退回硬限位
        self.assertEqual(soft[3], (50.0, 80.0))
        self.assertEqual(soft[6], (-30.0, 64.5))                 # 贴着硬限位的范围外扩后被夹住


class TestPrechecks(unittest.TestCase):
    def test_ready_pose(self):
        self.assertIsNone(pl.ready_error(READY))
        self.assertIsNone(pl.ready_error([3.0, -35.0, 60.0, -4.9, 30.0, 0.0, pl.grip_open_deg() - 5.0]))
        err = pl.ready_error(FAR)
        self.assertIn("J0–J5 离准备位超过 5°", err)
        self.assertIn("J0 +10.0°", err)
        self.assertIsNone(pl.ready_error(FAR, tol_deg=200.0))     # 放宽容差

    def test_gripper_must_be_open(self):
        meas = list(pl.READY_Q_DEG) + [40.0]
        err = pl.ready_error(meas)
        self.assertIn("夹爪没有全开", err)
        self.assertIn("J6 实测 40.0°", err)

    def test_nan_measurement(self):
        meas = list(READY)
        meas[2] = float("nan")
        self.assertIn("NaN", pl.ready_error(meas))

    def test_motion_blocker(self):
        for state in (pl.CTRL_IDLE, pl.CTRL_HOLD, pl.CTRL_STREAMING):
            self.assertIsNone(pl.motion_blocker(state), state)
        self.assertIn("ESTOP", pl.motion_blocker(pl.CTRL_ESTOP))
        self.assertIn("FAULT", pl.motion_blocker(pl.CTRL_FAULT))
        self.assertIn("INIT", pl.motion_blocker(pl.CTRL_INIT))
        self.assertIn("失力", pl.motion_blocker(pl.CTRL_RELEASED))


class TestRunLoop(unittest.TestCase):
    def test_runs_to_max_s_and_logs_every_beat(self):
        result, arm, policy = run(ramp, max_s=2.0)
        self.assertEqual((result["reason"], result["exit_code"]), ("max_s", 0))
        s = result["summary"]
        # 2.0 s = 40 拍命令（第 k 拍覆盖 [k×50, (k+1)×50) ms）：到 2.0 s 那一拍开头判到点，不再发
        self.assertEqual((s["beats"], s["expected_beats"], s["gaps"]), (40, 40, 0))
        self.assertEqual(s["duration_s"], 1.95)
        self.assertEqual((s["n_infer"], s["infer_ms"]["p50"], s["infer_ms"]["max"]), (40, 5.0, 5.0))
        self.assertEqual(s["max_step"][0], 1.0)
        self.assertEqual(s["age_ms_max"], {"wrist": 10.0, "side": 10.0})
        self.assertEqual([r["k"] for r in result["rows"]], list(range(40)))
        self.assertEqual(result["rows"][-1]["cmd"][0], 40.0)                            # J0 每拍 +1°
        self.assertEqual(arm.events[0], "stream_start")
        self.assertEqual(arm.events[-1], "stream_stop")
        self.assertEqual(policy.resets, 1)
        self.assertEqual(np.asarray(arm.sent).shape, (41, 7))                           # 每帧一条：第 0 帧是 HOLD 目标
        np.testing.assert_allclose(arm.sent[1:], [r["cmd"] for r in result["rows"]])
        self.assertEqual(len(result["final"]), 7)
        self.assertIn("拍数 40", pl.format_summary(result))
        self.assertIn("拍数不断", pl.format_summary(result))
        self.assertEqual(result["report"][-1], "已 stream_stop（臂 HOLD 在最后一条命令上）")

    def test_hold_ends_the_episode(self):
        result, arm, _ = run(lambda k, st: list(READY), max_s=10.0, hold_s=2.0, min_s=3.0)
        self.assertEqual((result["reason"], result["exit_code"]), ("hold", 0))
        self.assertEqual(result["summary"]["beats"], 61)                # 窗口 40 拍在第 39 拍填满，但不满 min_s；第 60 拍 3.0 s 才判
        self.assertEqual(result["summary"]["duration_s"], 3.0)
        self.assertEqual(arm.events[-1], "stream_stop")

    def test_small_motion_is_not_a_hold(self):
        """每拍动 0.4° 的命令：窗口 40 拍累计 16°，不是保持，跑到 --max-s。"""
        result, _, _ = run(lambda k, st: ramp(k, st, step=0.4), max_s=4.0)
        self.assertEqual(result["reason"], "max_s")
        self.assertEqual(result["summary"]["beats"], 80)

    def test_hold_can_be_disabled(self):
        result, _, _ = run(lambda k, st: list(READY), max_s=1.0, hold_s=0.0)
        self.assertEqual(result["reason"], "max_s")

    def test_jump_gate_stops_before_sending(self):
        def plan(k, st):
            cmd = ramp(k, st)
            if k == 10:
                cmd[0] += 30.0                   # 一拍跳 31°
            return cmd
        result, arm, _ = run(plan, max_s=5.0)
        self.assertEqual((result["reason"], result["exit_code"]), ("jump", 1))
        self.assertEqual(result["trip"]["reason"], "jump")
        self.assertEqual([j for j, _ in result["trip"]["offenders"]], ["J0"])
        self.assertEqual(len(result["rows"]), 10)                       # 越界的那一拍没有记、没有发
        self.assertEqual(arm.sent[-1][0], 10.0)                         # 臂停在上一条命令上
        self.assertEqual(arm.events[-1], "stream_stop")
        self.assertEqual(arm.q_target[0], 10.0)
        self.assertEqual(np.abs(np.asarray([r["cmd"] for r in result["rows"]])[-1] - arm.q_target).max(), 0.0)
        self.assertIn("跳变闸拦下", pl.format_summary(result))

    def test_limit_gate_stops_before_sending(self):
        soft = [(lo, hi) for lo, hi in pl.hard_limits()]
        soft[5] = (pl.hard_limits()[5][0], 8.0)                         # J5 软限位上界 8°
        def plan(k, st):
            cmd = list(READY)
            cmd[5] = min(9.0, 1.0 * (k + 1))                            # 每拍 +1°，第 8 拍 9° 越界（跳变没超）
            return cmd
        result, arm, _ = run(plan, max_s=5.0, gates=pl.SafetyGates(soft_limits=soft))
        self.assertEqual((result["reason"], result["exit_code"]), ("limit", 1))
        self.assertEqual(result["trip"]["offenders"][0][0], "J5")
        self.assertEqual(len(result["rows"]), 8)
        self.assertEqual(arm.sent[-1][5], 8.0)
        self.assertIn("软限位闸拦下", pl.format_summary(result))

    def test_nan_output_stops(self):
        def plan(k, st):
            cmd = ramp(k, st)
            if k == 10:
                cmd[4] = float("nan")
            return cmd
        result, arm, _ = run(plan, max_s=5.0)
        self.assertEqual((result["reason"], result["trip"]["reason"]), ("nan", "nan"))
        self.assertEqual((len(result["rows"]), arm.events[-1]), (10, "stream_stop"))

    def test_clamped_beat_is_logged(self):
        """主循环里：贴着硬限位超一点的命令被夹回后发出去，日志记下夹了哪个关节，汇总里数得出来。"""
        def plan(k, st):
            cmd = list(READY)
            cmd[6] = 66.5 if k == 0 else cmd[6]         # 只有第一拍的 J6 超了 2°
            return cmd
        result, arm, _ = run(plan, max_s=1.0, hold_s=0.0)
        self.assertEqual(result["reason"], "max_s")
        self.assertEqual(result["rows"][0]["cmd"][6], 64.5)
        self.assertEqual(result["rows"][0]["clamped"], ["J6"])
        self.assertEqual(result["rows"][1]["clamped"], [])
        self.assertEqual(arm.sent[1][6], 64.5)          # 发出去的是夹回后的
        self.assertEqual(result["summary"]["clamped"], {"beats": 1, "joints": {"J6": 1}})
        self.assertIn("夹回硬限位：1 拍（J6 1）", pl.format_summary(result))

    def test_slow_inference_stops(self):
        result, arm, _ = run(ramp, ms=151.0, max_s=5.0, max_infer_ms=150.0)
        self.assertEqual((result["reason"], result["exit_code"]), ("slow", 1))
        self.assertEqual((result["rows"], arm.sent[-1][0]), ([], 0.0))
        self.assertEqual(arm.events, ["stream_start", "stream_stop"])

    def test_controller_estop_is_reported_and_not_stopped_again(self):
        holder = {}
        def plan(k, st):
            if k == 20:
                holder["arm"].ctrl_state = pl.CTRL_ESTOP
            return ramp(k, st)
        arm = FakeArm(READY)
        holder["arm"] = arm
        result, arm, _ = run(plan, max_s=5.0, arm=arm)
        self.assertEqual((result["reason"], result["exit_code"]), ("ctrl", 1))
        self.assertEqual(len(result["rows"]), 21)                       # 第 20 拍发出了命令，下一拍开头发现 ESTOP
        self.assertNotIn("stream_stop", arm.events)
        self.assertIsNone(result["final"])

    def test_inference_slower_than_a_beat_skips_a_beat_and_repeats_the_last_command(self):
        """推理占掉一拍（60 ms）：那一拍 SDK 把上一条目标原样重发，下一条命令晚一拍发出；日志按拍间隔能看出来。"""
        arm = FakeArm(READY)
        def plan(k, st):
            if k == 10:
                arm.wait_frame()                # 推理期间过去了一帧
            return ramp(k, st)
        result, arm, _ = run(plan, max_s=3.0, arm=arm)
        self.assertEqual(result["reason"], "max_s")
        s = result["summary"]
        self.assertEqual((s["beats"], s["expected_beats"], s["gaps"]), (59, 60, 1))    # 3.0 s 应有 60 拍，漏了 1 拍
        self.assertEqual(s["max_dt_ms"], 100.0)
        row = result["rows"][11]
        self.assertEqual((row["dt_ms"], row["t"]), (100.0, 0.6))        # 第 11 条命令前隔了 100 ms
        self.assertAlmostEqual(row["t"] - result["rows"][10]["t"], 0.1)
        self.assertEqual(len(arm.sent), 61)                            # 59 条命令 + 开头 1 帧 HOLD + 重发的上一条
        np.testing.assert_array_equal(arm.sent[11], arm.sent[10])      # 漏掉的那一拍：上一条命令原样重发
        self.assertEqual(result["rows"][10]["t"], 0.5)
        self.assertIn("少了 1 拍", pl.format_summary(result))

    def test_queue_served_beats_log_no_inference(self):
        def plan(k, st):
            return ramp(k // 4, st, step=4.0)                          # 每 4 拍同一个命令（模仿动作块）
        policy_ms = [5.0, None, None, None] * 100
        arm = FakeArm(READY)
        policy = FakePolicy(plan)
        def infer(images, state7):
            action = policy(images, state7)
            return action[0], policy_ms[policy.k - 1]
        infer.reset = lambda: None                  # 主循环约定 infer 有 reset()；这个假策略没有要清的状态
        result = pl.run_loop(arm, FakeArmSource(arm), {"wrist": FakeCam(arm, np.zeros((2, 2, 3), np.uint8))},
                             infer, pl.SafetyGates(), 1.0, report=lambda text: None)
        s = result["summary"]
        self.assertEqual((s["beats"], s["n_infer"]), (20, 5))           # 第 0、4、8、12、16 拍推理（1.0 s = 20 拍）
        self.assertEqual([r["k"] for r in result["rows"] if r["infer_ms"] is None][:4], [1, 2, 3, 5])

    def test_missing_camera_frame_is_an_error_and_stops_the_stream(self):
        arm = FakeArm(READY)
        cams = {"wrist": FakeCam(arm, np.zeros((2, 2, 3), np.uint8)), "side": FakeCam(arm)}
        result, arm, _ = run(ramp, max_s=2.0, arm=arm, cams=cams)
        self.assertEqual(result["reason"], "error")
        self.assertIn("side 这一路还没有画面", result["error"])
        self.assertEqual(arm.events, ["stream_start", "stream_stop"])
        self.assertIn("出错", pl.format_summary(result))

    def test_nan_at_start_refuses_to_stream(self):
        q = list(READY)
        q[2] = float("nan")
        result, arm, _ = run(ramp, max_s=2.0, arm=FakeArm(q))
        self.assertEqual(result["reason"], "error")
        self.assertIn("NaN", result["error"])
        self.assertEqual(result["rows"], [])
        self.assertEqual(arm.events, ["stream_start", "stream_stop"])


class TestSummary(unittest.TestCase):
    def rows(self, n, infer_at, infer_ms, dt_ms=50.0, step=1.0):
        rows = []
        for k in range(n):
            ms = infer_ms[k] if k in infer_at else None
            rows.append({"k": k, "t": round(k * 0.05, 4), "dt_ms": None if k == 0 else dt_ms,
                         "infer_ms": ms, "work_ms": (ms or 0.5) + 0.3,
                         "cmd": [k * step] + [0.0] * 6, "meas": [0.0] * 7, "step": [step if k else 0.0] + [0.0] * 6,
                         "age_ms": {"wrist": 12.0, "side": 30.0}, "t_arm_ns": k * 50_000_000})
        return rows

    def test_percentiles_and_counts(self):
        s = pl.summarize(self.rows(100, {0, 10, 20, 30}, {0: 10.0, 10: 20.0, 20: 60.0, 30: 30.0}))
        self.assertEqual((s["beats"], s["expected_beats"], s["gaps"]), (100, 100, 0))
        self.assertEqual(s["duration_s"], 4.95)
        self.assertEqual(s["n_infer"], 4)
        self.assertEqual((s["infer_ms"]["p50"], s["infer_ms"]["max"]), (25.0, 60.0))
        self.assertEqual(s["late_infer"], 1)
        self.assertEqual(s["max_step"][0], 1.0)
        self.assertEqual(s["age_ms_max"], {"wrist": 12.0, "side": 30.0})
        self.assertEqual(s["work_ms"]["p50"], 0.8)

    def test_gaps_are_counted(self):
        rows = self.rows(50, set(), {})
        rows[20]["dt_ms"], rows[21]["dt_ms"] = 150.0, 50.0
        s = pl.summarize(rows)
        self.assertEqual((s["gaps"], s["max_dt_ms"]), (1, 150.0))

    def test_empty(self):
        s = pl.summarize([])
        self.assertEqual((s["beats"], s["n_infer"], s["infer_ms"]["p50"]), (0, 0, None))

    def test_rows_round_trip_through_json(self):
        result, _, _ = run(ramp, max_s=0.5)
        text = "\n".join(json.dumps(r) for r in result["rows"])
        back = [json.loads(line) for line in text.splitlines()]
        self.assertEqual(pl.summarize(back), result["summary"])


try:
    from d1t_sdk._common import CTRL_ESTOP, CTRL_FAULT, CTRL_HOLD, CTRL_IDLE, CTRL_INIT, CTRL_RELEASED, CTRL_STREAMING  # noqa: E402
    from d1t_sdk._common import SERVO_LIMITS  # noqa: E402
    from d1t_sdk._joint_model import gripper_mm_to_deg, urdf_limits  # noqa: E402
    SDK = True
except ImportError:
    SDK = False

try:
    from pico_teleop.goto import READY_Q_DEG as TELEOP_READY  # noqa: E402
    GOTO = True
except ImportError:
    GOTO = False


@unittest.skipUnless(SDK, "这个环境导入不了 d1t_sdk（要 cyclonedds 0.10.2）")
class TestMatchesSdk(unittest.TestCase):
    def test_ctrl_state_codes_match_sdk(self):
        self.assertEqual((pl.CTRL_INIT, pl.CTRL_IDLE, pl.CTRL_STREAMING, pl.CTRL_HOLD, pl.CTRL_RELEASED,
                          pl.CTRL_ESTOP, pl.CTRL_FAULT),
                         (CTRL_INIT, CTRL_IDLE, CTRL_STREAMING, CTRL_HOLD, CTRL_RELEASED, CTRL_ESTOP, CTRL_FAULT))

    def test_hard_limits_match_sdk(self):
        self.assertEqual(pl.hard_limits(), list(urdf_limits()) + [tuple(SERVO_LIMITS[6])])

    def test_grip_open_matches_sdk(self):
        self.assertAlmostEqual(pl.grip_open_deg(), gripper_mm_to_deg(70.0), places=5)


@unittest.skipUnless(GOTO, "这个环境导入不了 pico_teleop.goto")
class TestMatchesTeleop(unittest.TestCase):
    def test_ready_pose_matches_teleop_goto(self):
        self.assertEqual(pl.READY_Q_DEG, TELEOP_READY)


if __name__ == "__main__":
    unittest.main(verbosity=2)
