#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_handover — 通用原地递交（v5）核心单测：不连真臂、不开相机、不加载 YOLOE。

    python tools/act/test_handover.py
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent / "recorder"), str(HERE.parents[1] / "sdk")):
    if p not in sys.path:
        sys.path.insert(0, p)

import hand_detector as hd  # noqa: E402
import handover as ho  # noqa: E402
import policy_loop as pl  # noqa: E402
import test_policy_loop as tl  # noqa: E402

try:
    import run_policy as rp
    import test_run_policy_main as trp
    HAVE_RP = True
except ImportError:
    HAVE_RP = False


READY = list(pl.READY_Q_DEG) + [pl.grip_open_deg()]
E_SIM = [39.4, 8.4, 19.5, -69.9, 55.0, -98.2, 32.4]      # 实测/仿真典型摆正停住位（夹着瓶子）
BOTTLE_BOX = [540, 180, 680, 340]
DET_BOTTLE = {"bbox": BOTTLE_BOX, "conf": 0.72, "cls": "bottle"}
DET_PERSON_COVER = {"bbox": [520, 160, 720, 380], "conf": 0.80, "cls": "person"}   # 覆盖 bottle 1.0
DET_PERSON_FAR = {"bbox": [10, 20, 180, 420], "conf": 0.90, "cls": "person"}       # 覆盖 0.0


class HandoverFakeArm(tl.FakeArm):
    def __init__(self, q0, current_ma=None):
        super().__init__(q0)
        self.current_ma = list(current_ma) if current_ma is not None else [50] * 7
        self.motion = []

    def state(self, timeout_s=5.0):
        st = super().state(timeout_s)
        st["current_ma"] = list(self.current_ma)
        return st

    def move_joints(self, q_deg, vel_dps=80, **kw):
        self.motion.append(("move_joints", [float(v) for v in q_deg], float(vel_dps)))
        self.q[:6] = [float(v) for v in q_deg]
        self.q_target[:6] = self.q[:6]
        return {"ok": True, "duration_s": 1.0}

    def gripper(self, mm, **kw):
        self.motion.append(("gripper", float(mm)))
        self.q[6] = self.q_target[6] = pl.grip_open_deg()
        return {"ok": True, "duration_s": 1.0, "j6_deg": pl.grip_open_deg()}

    def close(self):
        pass


class DummySideCam:
    def __init__(self, arm):
        self.arm = arm
        self.frame = np.full((480, 848, 3), 64, np.uint8)

    def latest(self):
        return self.frame, self.arm.t_ns - 10_000_000


class TestHandoverV5Core(unittest.TestCase):
    def test_select_bottle_box(self):
        dets = [
            {"bbox": [10, 10, 100, 100], "conf": 0.95, "cls": "person"},
            {"bbox": [100, 100, 200, 220], "conf": 0.39, "cls": "bottle"},
            {"bbox": [200, 120, 300, 260], "conf": 0.55, "cls": "bottle"},
            {"bbox": [540, 180, 680, 340], "conf": 0.78, "cls": "bottle"},
        ]
        picked = ho.select_bottle_box(dets, min_conf=0.40)
        self.assertEqual(picked, ((540, 180, 680, 340), 0.78))
        self.assertIsNone(ho.select_bottle_box(dets[:2], min_conf=0.40))
        self.assertIsNone(ho.select_bottle_box([], min_conf=0.40))

    def test_pull_monitor_log_only_and_enabled(self):
        base_ma = [50, 50, 50, 50, 50, 50, 100]
        base_q = list(E_SIM)
        # 默认 log_only（pull_enabled=False）：特征超阈值持续超过 pull_hold_s 也不触发
        cfg_log = ho.HandoverConfig(pull_enabled=False, pull_baseline_s=1.0, pull_hold_s=0.25,
                                    pull_current_ma_thresh=150.0, pull_err_deg_thresh=2.0)
        mon_log = ho.PullMonitor(cfg_log)
        for k in range(21):
            info = mon_log.update(k * 0.05, base_ma, base_q, base_q)
        self.assertTrue(info["ready"])
        self.assertFalse(info["exceeded"])
        pull_ma = list(base_ma)
        pull_ma[6] = 350
        for k in range(21, 35):
            info = mon_log.update(k * 0.05, pull_ma, base_q, base_q)
        self.assertTrue(info["exceeded"])
        self.assertGreaterEqual(info["max_delta_ma"], 240.0)
        self.assertGreaterEqual(info["hold_s"], 0.25)
        self.assertFalse(info["triggered"])

        # 打开 pull_enabled=True：连续 ≥ 0.25 s 才触发，中途掉回基线清零
        cfg_on = ho.HandoverConfig(pull_enabled=True, pull_baseline_s=1.0, pull_hold_s=0.25,
                                   pull_current_ma_thresh=150.0, pull_err_deg_thresh=2.0)
        mon_on = ho.PullMonitor(cfg_on)
        for k in range(21):
            mon_on.update(k * 0.05, base_ma, base_q, base_q)
        # 连续 0.15 s 后中断，不触发
        for k in range(21, 24):
            self.assertFalse(mon_on.update(k * 0.05, pull_ma, base_q, base_q)["triggered"])
        self.assertFalse(mon_on.update(24 * 0.05, base_ma, base_q, base_q)["exceeded"])
        # 重新持续拉 0.25 s → 触发
        fired = False
        for k in range(25, 32):
            if mon_on.update(k * 0.05, pull_ma, base_q, base_q)["triggered"]:
                fired = True
                break
        self.assertTrue(fired)

    def test_cover_condition_and_1s_timer(self):
        arm = HandoverFakeArm(E_SIM)
        cam = DummySideCam(arm)
        # 前 0.5 s 覆盖 → 中断 1 拍 → 重新连续覆盖 1.0 s 才松爪
        def script(idx, elapsed_s, _rgb):
            if idx == 0:
                return [DET_BOTTLE]
            if 0.50 <= elapsed_s < 0.60:
                return [DET_BOTTLE, DET_PERSON_FAR]
            return [DET_BOTTLE, DET_PERSON_COVER]

        det = ho.FakeDetector(script)
        put_backs = []
        cfg = ho.HandoverConfig(wait_timeout_s=5.0, cover_hold_s=1.0, post_release_wait_s=0.1)
        buf = io.StringIO()
        out = ho.handover_at_rest(
            arm, tl.FakeArmSource(arm), cfg,
            put_back_fn=lambda a, o: put_backs.append(1),
            side_cam=cam, detector=det, log=buf,
        )
        self.assertEqual(out["outcome"], "handed")
        self.assertTrue(out["released"])
        self.assertEqual(out["release_trigger"], "person_cover")
        self.assertGreaterEqual(out["wait_s"], 1.5)   # 中断清零后又等满 1.0 s
        self.assertEqual(put_backs, [])
        self.assertGreater(out["retreat_beats"], 0)
        self.assertEqual(out["retreat_axis"], "-tcp_x")
        self.assertEqual(det.last_hud["bottle_box"], BOTTLE_BOX)

    def test_no_side_camera_uses_pull_and_enter_only(self):
        # 1) 无侧相机 + A 打开 → 拉瓶触发松爪，不要求 bottle_box
        arm1 = HandoverFakeArm(E_SIM)
        cfg1 = ho.HandoverConfig(pull_enabled=True, pull_baseline_s=0.5, pull_hold_s=0.25,
                                 wait_timeout_s=3.0, post_release_wait_s=0.05)

        def fake_pull(_idx, elapsed_s, cur_ma, meas_p, cmd_p):
            if elapsed_s >= 0.7:
                c = list(cur_ma)
                c[6] += 300
                return c, meas_p, cmd_p
            return cur_ma, meas_p, cmd_p

        out1 = ho.handover_at_rest(
            arm1, tl.FakeArmSource(arm1), cfg1,
            put_back_fn=lambda a, o: None,
            side_cam=None, detector=None, pull_feature_fn=fake_pull,
        )
        self.assertEqual(out1["outcome"], "handed")
        self.assertFalse(out1["has_vision"])
        self.assertIsNone(out1["bottle_box"])
        self.assertEqual(out1["release_trigger"], "pull")

        # 2) 无侧相机 + A 关闭（log_only）+ 回车兜底 → 手动松爪
        arm2 = HandoverFakeArm(E_SIM)
        calls = [0]
        def enter_at_5():
            calls[0] += 1
            return calls[0] >= 5

        out2 = ho.handover_at_rest(
            arm2, tl.FakeArmSource(arm2),
            ho.HandoverConfig(pull_enabled=False, wait_timeout_s=3.0, post_release_wait_s=0.05),
            put_back_fn=lambda a, o: None,
            side_cam=None, detector=None, manual_check=enter_at_5,
        )
        self.assertEqual(out2["outcome"], "handed")
        self.assertEqual(out2["release_trigger"], "manual_enter")

    def test_retreat_fallback_on_plan_reject(self):
        arm = HandoverFakeArm(E_SIM)
        cam = DummySideCam(arm)
        det = ho.FakeDetector([DET_BOTTLE, DET_PERSON_COVER])
        # 给一个必然触发规划拒绝的 max_j5_delta_deg=0.01，验证回退为原地直接回准备位
        cfg = ho.HandoverConfig(wait_timeout_s=4.0, cover_hold_s=0.2, post_release_wait_s=0.05,
                                retreat_m=0.08, max_j5_delta_deg=0.01)
        out = ho.handover_at_rest(
            arm, tl.FakeArmSource(arm), cfg,
            put_back_fn=lambda a, o: self.fail("不应走 put_back"),
            side_cam=cam, detector=det,
        )
        self.assertEqual(out["outcome"], "handed")
        self.assertTrue(out["released"])
        self.assertEqual(out["retreat_beats"], 0)
        self.assertIsNotNone(out["retreat_fallback"])
        self.assertIn(out["retreat_fallback"]["reason"], ("j5_flip", "ik_no_solution", "hard_limit", "joint_step"))
        # 确实执行了回准备位
        self.assertTrue(any(m[0] == "move_joints" for m in arm.motion))

    def test_bottle_not_found_direct_put_back(self):
        arm = HandoverFakeArm(E_SIM)
        cam = DummySideCam(arm)
        det = ho.FakeDetector([DET_PERSON_COVER])  # 有 person 但无 bottle
        put_backs = []
        with tempfile.TemporaryDirectory() as td:
            out = ho.handover_at_rest(
                arm, tl.FakeArmSource(arm), ho.HandoverConfig(wait_timeout_s=5.0),
                put_back_fn=lambda a, o: put_backs.append("called"),
                side_cam=cam, detector=det, log_dir=Path(td),
            )
            self.assertEqual(out["outcome"], "bottle_not_found")
            self.assertFalse(out["released"])
            self.assertIsNone(out["release_trigger"])
            self.assertEqual(out["wait_beats"], 0)
            self.assertEqual(put_backs, ["called"])
            self.assertTrue(Path(out["bottle_image"]).is_file())
            self.assertTrue(Path(out["bottle_box_file"]).is_file())
            self.assertFalse(any(m[0] == "gripper" for m in arm.motion))

    def test_wait_timeout_put_back_no_release(self):
        arm = HandoverFakeArm(E_SIM)
        cam = DummySideCam(arm)
        det = ho.FakeDetector([DET_BOTTLE, DET_PERSON_FAR])  # 瓶子在、人未覆盖
        put_backs = []
        out = ho.handover_at_rest(
            arm, tl.FakeArmSource(arm),
            ho.HandoverConfig(wait_timeout_s=1.5, cover_hold_s=1.0),
            put_back_fn=lambda a, o: put_backs.append("timeout"),
            side_cam=cam, detector=det,
        )
        self.assertEqual(out["outcome"], "wait_timeout")
        self.assertFalse(out["released"])
        self.assertIsNone(out["release_trigger"])
        self.assertEqual(put_backs, ["timeout"])
        self.assertFalse(any(m[0] == "gripper" for m in arm.motion))

    def test_hand_detector_no_zmq_and_bottle_default(self):
        args = hd.parse_args([])
        self.assertEqual(hd.parse_classes(args.classes), ["hand", "person", "bottle"])
        img = np.zeros((480, 848, 3), np.uint8)
        vis = hd.draw_overlay(img, [DET_BOTTLE, DET_PERSON_COVER], {
            "stage": "请接水", "bottle_box": BOTTLE_BOX,
            "person_cover": 1.0, "cover_timer": "0.5/1.0 s", "stale": False,
        })
        self.assertEqual(vis.shape, img.shape)


@unittest.skipUnless(HAVE_RP, "需要完整推理环境测试 run_policy --handover 集成")
class TestRunPolicyHandoverV5Main(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log_dir = Path(self.tmp.name) / "logs"
        self.ckpt = Path(self.tmp.name) / "ckpt"
        self.ckpt.mkdir()

    def _run(self, extra_args, det_obj):
        arm = HandoverFakeArm(READY)
        cams = {"wrist": trp.FakeCam(arm, "wrist"), "side": trp.FakeCam(arm, "side")}
        policy = trp.FakeRunner(plan=lambda k, s, imgs: list(E_SIM))
        info = dict(trp.INFO)

        class _Ctx:
            def __enter__(self_inner):
                return det_obj
            def __exit__(self_inner, *exc):
                return False

        argv = [str(self.ckpt), "--sim", "--fake-camera", "--max-s", "0.5", "--hold-s", "0",
                "--max-step-deg", "120", "--soft-margin", "120", "--warmup", "0",
                "--log-dir", str(self.log_dir)] + extra_args
        env = {"D1T_ENV": "sim lo 127.0.0.1 sdk/3"}
        with mock.patch.dict("os.environ", env, clear=False), \
             mock.patch.object(rp, "sim_controller_running", return_value=True), \
             mock.patch.object(rp, "teleop_running", return_value=[]), \
             mock.patch.object(rp, "telerobot_camera_running", return_value=[]), \
             mock.patch.object(rp, "resolve_checkpoint", return_value=self.ckpt), \
             mock.patch.object(rp, "load_policy", return_value=(policy, info)), \
             mock.patch.object(rp, "start_cameras", return_value=cams), \
             mock.patch.object(rp, "D1Arm", return_value=arm), \
             mock.patch.object(rp, "ArmSource", side_effect=tl.FakeArmSource), \
             mock.patch.object(rp, "make_hand_detector", return_value=_Ctx()), \
             mock.patch.object(rp, "freeze_gc", return_value=0):
            rc = rp.main(argv)
        summaries = sorted(self.log_dir.glob("*.summary.json"))
        meta = json.loads(summaries[0].read_text(encoding="utf-8")) if summaries else None
        return rc, meta, arm

    def test_conflicting_and_real_fake_pull_rejected(self):
        env_real = {"D1T_ENV": "real enp5s0 192.168.123.100 sdk/3"}
        with mock.patch.dict("os.environ", env_real, clear=False), \
             mock.patch.object(rp, "teleop_running", return_value=[]), \
             mock.patch.object(rp, "telerobot_camera_running", return_value=[]):
            args = rp.parse_args([str(self.ckpt), "--real-ok", "--handover", "--put-back"])
            self.assertIsNotNone(rp.check_environment(args)[3])
            args2 = rp.parse_args([str(self.ckpt), "--real-ok", "--handover", "--sim-fake-pull-s", "1.0"])
            self.assertIn("只配合仿真", rp.check_environment(args2)[3])

    def test_main_handover_cover_and_bottle_not_found(self):
        rc, meta, _ = self._run(
            ["--handover", "--handover-timeout", "3"],
            ho.FakeDetector([DET_BOTTLE, DET_PERSON_COVER]),
        )
        self.assertEqual(rc, 0)
        self.assertEqual(meta["handover"]["outcome"], "handed")
        self.assertEqual(meta["handover"]["release_trigger"], "person_cover")
        jsonls = sorted(self.log_dir.glob("*.jsonl"))
        self.assertEqual(rp.summarize_file(jsonls[0]), 0)

        # 找不到瓶子 → 直接自动倒放，0 松爪
        self.log_dir = Path(self.tmp.name) / "logs2"
        rc2, meta2, _ = self._run(
            ["--handover", "--handover-timeout", "3"],
            ho.FakeDetector([DET_PERSON_FAR]),
        )
        self.assertEqual(rc2, 0)
        self.assertEqual(meta2["handover"]["outcome"], "bottle_not_found")
        self.assertFalse(meta2["handover"]["released"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
