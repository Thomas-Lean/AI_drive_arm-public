# -*- coding: utf-8 -*-
"""state() 的 7 维实测角 meas_deg 与 7 维命令角 cmd_deg 离线测试（无 DDS）。

两个键布局相同：J0–J5 为 URDF 角（度），J6 为舵机角（度）。cmd_deg 取控制器上报的 q_target。"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # sdk/
sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests/

from d1t_sdk import D1Arm  # noqa: E402
from d1t_sdk._joint_model import servo_to_joint  # noqa: E402
from test_park import ParkCtrl  # noqa: E402
from test_stream_executor import em_wait_frames, make_arm  # noqa: E402

Q_MEAS = [0.0, -40.0, 60.0, 0.0, 30.0, 0.0, 64.5]   # 舵机角 7；J6 全开
Q_CMD = [10.0, -45.0, 62.0, 5.0, 28.0, -3.0, 29.2]  # 舵机角 7

# 0.1.5 的全部键 + 本次新增的两个：已有键只能增、不能少、不能改名
LEGACY_KEYS = {"q_deg", "servo_raw_deg", "gripper_mm", "calibrated", "tcp", "online", "voltage_mv",
               "mode", "stamp_ms", "seq", "ctrl_state", "fault", "warn", "j6_contact", "temp_c",
               "current_ma"}
NEW_KEYS = {"meas_deg", "cmd_deg"}


def urdf7(q_servo):
    """舵机角 7 → 与两个新键相同的布局：J0–J5 换成 URDF 角，J6 保持舵机角。"""
    return [servo_to_joint(i, q_servo[i]) for i in range(6)] + [q_servo[6]]


class TestStateCmdDeg(unittest.TestCase):
    def _arm(self, q, q_target):
        fc = ParkCtrl(q, q_target=q_target)
        arm, emitter = make_arm(fc)
        self.addCleanup(emitter.stop)
        self.addCleanup(arm.close)
        return arm, fc

    def test_layout_matches_q_deg_and_q_target(self):
        """meas_deg = q_deg + J6 实测舵机角；cmd_deg = q_target 换成同一布局（J0/J3 反号）。"""
        arm, _ = self._arm(Q_MEAS, Q_CMD)
        st = arm.state()
        self.assertEqual(len(st["meas_deg"]), 7)
        self.assertEqual(len(st["cmd_deg"]), 7)
        self.assertEqual(st["meas_deg"], st["q_deg"] + [Q_MEAS[6]])
        for got, want in zip(st["meas_deg"], urdf7(Q_MEAS)):
            self.assertAlmostEqual(got, want, places=9)
        for got, want in zip(st["cmd_deg"], urdf7(Q_CMD)):
            self.assertAlmostEqual(got, want, places=9)
        # J0/J3 的 URDF 角与舵机角反号：两个键都必须已经换算过
        self.assertEqual(st["cmd_deg"][0], -Q_CMD[0])
        self.assertEqual(st["cmd_deg"][3], -Q_CMD[3])
        self.assertEqual(st["cmd_deg"][6], Q_CMD[6], "J6 用舵机角，不换算")

    def test_j6_full_open_not_truncated(self):
        """J6 全开 64.5°：gripper_mm 经标定表只能反查到 64.2°，meas_deg[6] 原样给 64.5°。"""
        arm, _ = self._arm(Q_MEAS, Q_MEAS)
        st = arm.state()
        self.assertEqual(st["gripper_mm"], 70.0)
        self.assertEqual(st["meas_deg"][6], 64.5)
        self.assertEqual(st["cmd_deg"][6], 64.5)

    def test_nan_kept_per_axis(self):
        """q_target 里的 NaN（失力 / 从未下令的轴）在 cmd_deg 原位保留，其余轴照常换算。"""
        q_cmd = [math.nan, -45.0, math.nan, 5.0, 28.0, -3.0, math.nan]
        arm, _ = self._arm(Q_MEAS, q_cmd)
        st = arm.state()
        nan_axes = [i for i, v in enumerate(st["cmd_deg"]) if math.isnan(v)]
        self.assertEqual(nan_axes, [0, 2, 6])
        for i in (1, 4, 5):
            self.assertAlmostEqual(st["cmd_deg"][i], q_cmd[i], places=9)
        self.assertAlmostEqual(st["cmd_deg"][3], -q_cmd[3], places=9)
        self.assertTrue(all(math.isfinite(v) for v in st["meas_deg"]), "实测角不应有 NaN")

    def test_cmd_is_target_not_measured(self):
        """流式下发后 cmd_deg 跟着命令走：实测被顶开 / 下沉时，cmd_deg 仍是下发的目标。"""
        arm, fc = self._arm(Q_MEAS, Q_MEAS)
        target = [0.0, -40.0, 60.0, 0.0, 30.0, 0.0]
        j6 = 20.0
        arm.stream_start()
        arm.stream_joints(target, j6_deg=j6)
        em_wait_frames(arm, 3)
        for got, want in zip(arm.state()["cmd_deg"], target + [j6]):
            self.assertAlmostEqual(got, want, places=6)
        arm.stream_stop()   # 停流后 SDK 不再每帧下发，下面改的实测角不会被下一条命令覆盖
        with fc._lk:
            fc.q[1] -= 2.0      # J1 下沉 2°
            fc.q[6] = j6 + 5.0  # J6 被物体顶开
        em_wait_frames(arm, 3)
        st = arm.state()
        for got, want in zip(st["cmd_deg"], target + [j6]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(st["meas_deg"][1], target[1] - 2.0, places=6)
        self.assertAlmostEqual(st["meas_deg"][6], j6 + 5.0, places=6)

    def test_only_new_keys_added(self):
        """state() 的键 = 0.1.5 的全部键 + meas_deg + cmd_deg，不多不少。"""
        arm, _ = self._arm(Q_MEAS, Q_CMD)
        self.assertEqual(set(arm.state()), LEGACY_KEYS | NEW_KEYS)


if __name__ == "__main__":
    unittest.main()
