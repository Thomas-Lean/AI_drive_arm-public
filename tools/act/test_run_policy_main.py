#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_run_policy_main — run_policy.py 命令行主流程的离线测试：不连臂、不开相机、不加载真模型。

    python tools/act/test_run_policy_main.py

把 run_policy 里的臂、相机、策略都换成假的，走 main()：环境和参数不对时必须「什么都不发就退出」；起步前臂不在
准备位要拒绝；--goto-ready 会先复位；实机要终端确认，回答 n 不发命令；跑完日志和汇总落盘；跑完之后提示松爪、回准备位
（回答 n、--no-release、Ctrl-C 结束、控制器 ESTOP 时不提示；哪一步没到位就停）。另有一组测 start_cameras：腕部默认
自己直开 D435i，给了 --wrist-endpoint 才走 TeleRobot。要能导入 d1t_sdk（上位机）。
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent / "recorder"), str(HERE.parents[1] / "sdk")):
    if p not in sys.path:
        sys.path.insert(0, p)

import policy_loop as pl  # noqa: E402
import test_policy_loop as tl  # noqa: E402  （借它的假臂）

try:
    import run_policy as rp
    HAVE_RP = True
except ImportError:
    HAVE_RP = False

SIM_ENV = "sim lo 127.0.0.1 sdk/3"
REAL_ENV = "real enp5s0 192.168.123.100 sdk/3"
READY = list(pl.READY_Q_DEG) + [pl.grip_open_deg()]
FAR = tl.FAR
INFO = {"checkpoint": "/tmp/x/pretrained_model", "device": "cpu", "chunk_size": 100, "n_action_steps": 10,
        "saved": {"n_action_steps": 100, "temporal_ensemble_coeff": None}, "temporal_ensemble_coeff": None,
        "images": {"wrist": (480, 848), "side": (480, 848)}, "params": 1, "use_amp": False}


class FakeArm(tl.FakeArm):
    """在 test_policy_loop 的假臂上加上 main() 会用到的：move_joints / gripper / close。"""

    def __init__(self, q0):
        super().__init__(q0)
        self.motion, self.closed = [], False

    def move_joints(self, q_deg, vel_dps=80, **kw):
        self.motion.append(("move_joints", [float(v) for v in q_deg], vel_dps))
        self.q[:6] = [float(v) for v in q_deg]
        self.q_target[:6] = self.q[:6]
        return {"ok": True, "duration_s": 1.0}

    def gripper(self, mm, **kw):
        self.motion.append(("gripper", float(mm)))
        self.q[6] = self.q_target[6] = pl.grip_open_deg()
        return {"ok": True, "duration_s": 1.0, "j6_deg": pl.grip_open_deg()}

    def close(self):
        self.closed = True

    def lock_all(self):
        self.motion.append(("lock_all",))
        self.ctrl_state = pl.CTRL_HOLD
        self.q_target = list(self.q) if isinstance(self.q_target, list) else np.array(self.q, dtype=float)
        return {"ok": True}


class FakeCam:
    def __init__(self, arm, name):
        self.arm, self.name, self.size, self.stopped = arm, name, (480, 848), False

    def latest(self):
        return np.zeros((480, 848, 3), np.uint8), self.arm.t_ns - 10_000_000

    def describe(self):
        return f"{self.name}：假相机"

    def stop(self):
        self.stopped = True


def default_plan(k, state7, images):
    """默认计划：准备位附近的小偏移，J0 每拍 +1°（不会触发闸）。"""
    cmd = list(READY)
    cmd[0] = min(1.0 * k, 20.0)
    return cmd


class FakeRunner:
    """同 PolicyRunner 的接口。plan(k, state7, images) → 这一拍的命令；rng 是 checkpoint 里示范范围的替身。"""

    device, queued, n_action_steps = "cpu", 0, 10
    image_keys = ["observation.images.wrist", "observation.images.side"]

    def __init__(self, rng=None, plan=default_plan):
        self.preprocessor = type("P", (), {"steps": [] if rng is None else [type("S", (), {"stats": {"action": rng}})()]})()
        self.resets, self.k, self.plan = 0, 0, plan

    def reset(self):
        self.resets += 1
        self.k = 0

    def __call__(self, images, state7):
        cmd = self.plan(self.k, state7, images)
        self.k += 1
        return cmd, 5.0


class FakeStdin:
    def __init__(self, tty, answers=()):
        self.tty, self.answers, self.asked = tty, list(answers), 0

    def isatty(self):
        return self.tty

    def readline(self):
        self.asked += 1
        return (self.answers.pop(0) if self.answers else "") + "\n"


class TestTeleopScan(unittest.TestCase):
    def test_only_python_processes_count(self):
        """命令行里有 pico_teleop.py 的 python 进程算遥操作；别的程序（编辑器、shell）带着这个名字不算。"""
        py = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)", "pico_teleop.py"])
        sh = subprocess.Popen(["bash", "-c", "sleep 20 pico_teleop.py"])
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and len(rp.teleop_running()) < 2:
                time.sleep(0.05)
            pids = {line.split(" ", 1)[0] for line in rp.teleop_running()}
        finally:
            for proc in (py, sh):
                proc.terminate()
                proc.wait(timeout=5)
        self.assertIn(str(py.pid), pids)                 # 录制示范时真遥操作也在表里，所以只查成员，不查整张表
        self.assertNotIn(str(sh.pid), pids)

    def test_telerobot_camera_process_is_recognised(self):
        """命令行里有 teleimager.server 的 python 进程 = TeleRobot 的相机进程，它占着 D435i。"""
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)", "teleimager.server"])
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not any(line.startswith(str(proc.pid))
                                                           for line in rp.telerobot_camera_running()):
                time.sleep(0.05)
            hit = [line for line in rp.telerobot_camera_running() if line.startswith(str(proc.pid))]
        finally:
            proc.terminate()
            proc.wait(timeout=5)
        self.assertEqual(len(hit), 1)


@unittest.skipUnless(HAVE_RP, "这个环境导入不了 run_policy（要 d1t_sdk / cyclonedds）")
class TestMain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.tmp.name) / "logs"
        self.ckpt = Path(self.tmp.name) / "ckpt"
        self.arms, self.constructed = [], []
        tests_dir = self

        class ArmFactory:
            def __call__(self):
                tests_dir.constructed.append(1)
                return tests_dir.arm

        self.patches = [
            mock.patch.dict(os.environ, {"D1T_ENV": SIM_ENV}),
            mock.patch.object(rp, "resolve_checkpoint", lambda path: self.ckpt),
            mock.patch.object(rp, "load_policy", lambda *a, **k: (self.runner, dict(INFO))),
            mock.patch.object(rp, "start_cameras", lambda args, want: self.cameras(want)),
            mock.patch.object(rp, "D1Arm", ArmFactory()),
            mock.patch.object(rp, "ArmSource", tl.FakeArmSource),
            mock.patch.object(rp, "sim_controller_running", lambda: True),
            mock.patch.object(rp, "teleop_running", lambda: []),
            mock.patch.object(rp, "telerobot_camera_running", lambda: []),
            mock.patch.object(rp.time, "sleep", lambda s: None),
            mock.patch("sys.stdin", FakeStdin(False)),
            mock.patch("builtins.input", lambda prompt="": (_ for _ in ()).throw(AssertionError("仿真不该要确认"))),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        self.runner = FakeRunner()
        self.arm = FakeArm(READY)                     # 没特别摆位的测试：臂在准备位、夹爪全开

    def arm_at(self, q0):
        self.arm = FakeArm(q0)
        return self.arm

    def cameras(self, want):
        cams = {name: FakeCam(self.arm, name) for name in want}
        self.cams = cams
        return cams

    def run_main(self, *extra, env=SIM_ENV, tty=False, answers=()):
        """走一遍 main()。终端输出收进 self.output（stderr 也收），不打扰测试输出。SystemExit(n) → n。"""
        os.environ["D1T_ENV"] = env
        stdin = FakeStdin(tty, answers)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdin", stdin), mock.patch("sys.stderr", err), \
                mock.patch("builtins.input", lambda prompt="": stdin.readline().rstrip("\n")), \
                contextlib.redirect_stdout(out):
            try:
                rc = rp.main([str(self.ckpt), "--log-dir", str(self.log_dir), "--warmup", "2", *extra])
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
        self.output = out.getvalue() + err.getvalue()
        return rc, stdin

    def files(self, suffix):
        return sorted(self.log_dir.glob(f"*{suffix}"))

    # ---- 什么都不发就退出（退出码 2）----
    def test_no_env_refuses_before_touching_the_arm(self):
        rc, _ = self.run_main("--sim", env="")
        self.assertEqual((rc, self.constructed), (2, []))

    def test_sim_without_sim_controller_refuses(self):
        with mock.patch.object(rp, "sim_controller_running", lambda: False):
            rc, _ = self.run_main("--sim")
        self.assertEqual((rc, self.constructed), (2, []))

    def test_real_without_real_ok_refuses(self):
        rc, _ = self.run_main(env=REAL_ENV)
        self.assertEqual((rc, self.constructed), (2, []))

    def test_sim_flag_on_real_env_refuses(self):
        rc, _ = self.run_main("--sim", "--real-ok", env=REAL_ENV)
        self.assertEqual((rc, self.constructed), (2, []))

    def test_fake_camera_is_sim_only(self):
        rc, _ = self.run_main("--real-ok", "--fake-camera", env=REAL_ENV, tty=True, answers=["", ""])
        self.assertEqual((rc, self.constructed), (2, []))

    def test_ctrl_role_refuses(self):
        rc, _ = self.run_main(env="sim lo 127.0.0.1 ctrl/0")
        self.assertEqual((rc, self.constructed), (2, []))

    def test_teleop_running_refuses(self):
        with mock.patch.object(rp, "teleop_running", lambda: ["4242 python3 tools/pico_teleop/pico_teleop.py --real-ok"]):
            rc, _ = self.run_main("--sim")
        self.assertEqual((rc, self.constructed), (2, []))

    def test_telerobot_holding_the_camera_refuses_before_loading_the_model(self):
        """腕部默认直开 D435i；TeleRobot 的相机进程在跑就占着它。要在加载模型之前就拒绝，并说清两条出路。"""
        with mock.patch.object(rp, "telerobot_camera_running", lambda: ["917819 /x/python -u -m teleimager.server --config y"]):
            rc, _ = self.run_main("--sim", "--max-s", "0.3", "--hold-s", "0")
        self.assertEqual((rc, self.constructed), (2, []))
        self.assertIn("TeleRobot", self.output)
        self.assertIn("teleimager.server", self.output)
        self.assertIn("--wrist-endpoint", self.output)

    def test_telerobot_is_fine_with_the_old_path_or_with_fake_cameras(self):
        busy = lambda: ["917819 /x/python -u -m teleimager.server"]
        with mock.patch.object(rp, "telerobot_camera_running", busy):
            rc_old, _ = self.run_main("--sim", "--wrist-endpoint", "tcp://127.0.0.1:55555", "--max-s", "0.3", "--hold-s", "0")
            rc_fake, _ = self.run_main("--sim", "--fake-camera", "--max-s", "0.3", "--hold-s", "0")
        self.assertEqual((rc_old, rc_fake), (0, 0))

    def test_negative_settle_refuses(self):
        rc, _ = self.run_main("--sim", "--settle-s", "-1")
        self.assertEqual((rc, self.constructed), (2, []))

    # ---- 起步检查 ----
    def test_far_from_ready_is_refused_without_goto(self):
        arm = self.arm_at(FAR)
        rc, _ = self.run_main("--sim", "--max-s", "0.5", "--hold-s", "0")
        self.assertEqual(rc, 1)
        self.assertIn("拒绝起步", self.output)
        self.assertIn("加 --goto-ready", self.output)
        self.assertEqual((arm.events, arm.motion), ([], []))            # 一条命令都没发
        self.assertEqual(self.files(".jsonl"), [])                      # 没开跑，没有逐帧日志
        self.assertTrue(all(c.stopped for c in self.cams.values()))
        self.assertTrue(arm.closed)

    def test_released_without_goto_is_refused(self):
        arm = self.arm_at(READY)
        arm.ctrl_state = pl.CTRL_RELEASED
        rc, _ = self.run_main("--sim", "--max-s", "0.5")
        self.assertEqual((rc, arm.motion, arm.events), (1, [], []))

    FOLDED = [0.2, -90.8, 88.9, 0.3, 10.4, -0.5, 64.0]          # 上电后实测的折叠位（失力，夹爪开着）

    def test_real_released_folded_locks_then_moves_with_one_confirmation(self):
        arm = self.arm_at(self.FOLDED)
        arm.ctrl_state = pl.CTRL_RELEASED
        rc, stdin = self.run_main("--real-ok", "--goto-ready", "--max-s", "0.3", "--hold-s", "0", "--no-release",
                                  env=REAL_ENV, tty=True, answers=["", ""])
        self.assertEqual((rc, stdin.asked), (0, 2))                      # 锁住+走到准备位 一次，策略接管 一次
        self.assertEqual([m[0] for m in arm.motion], ["lock_all", "move_joints"])

    def test_real_released_cancel_sends_nothing(self):
        arm = self.arm_at(self.FOLDED)
        arm.ctrl_state = pl.CTRL_RELEASED
        rc, stdin = self.run_main("--real-ok", "--goto-ready", env=REAL_ENV, tty=True, answers=["n"])
        self.assertEqual((rc, stdin.asked, arm.motion, arm.events), (0, 1, [], []))

    # ---- 仿真跑一条 ----
    def test_sim_run_logs_and_summarizes(self):
        arm = self.arm_at(READY)
        rc, _ = self.run_main("--sim", "--max-s", "1.0", "--hold-s", "0")
        self.assertEqual(rc, 0)
        rows = [json.loads(line) for line in self.files(".jsonl")[0].read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 20)                                 # 1.0 s = 20 拍
        self.assertEqual(rows[0]["cmd"][0], 0.0)
        self.assertEqual(rows[-1]["cmd"][0], 19.0)
        meta = json.loads(self.files(".summary.json")[0].read_text(encoding="utf-8"))
        self.assertEqual((meta["reason"], meta["exit_code"]), ("max_s", 0))
        self.assertEqual(meta["policy"]["checkpoint"], INFO["checkpoint"])
        self.assertEqual(meta["summary"]["beats"], 20)
        self.assertEqual(meta["gates"]["max_step_deg"], 10.0)
        self.assertEqual(meta["args"]["max_s"], 1.0)
        self.assertEqual(len(meta["warmup_ms"]), 2)
        self.assertEqual(self.runner.resets, 3)                        # 热身 2 次各 reset + 正式 1 次
        self.assertEqual(arm.events[-1], "stream_stop")
        self.assertEqual([k for k, *_ in arm.motion], ["move_joints"])  # 起步前没有复位动作；跑完收尾：J0 被策略带到 +19°，回准备位
        self.assertTrue(all(c.stopped for c in self.cams.values()))
        self.assertTrue(arm.closed)

    def test_goto_ready_moves_then_runs(self):
        arm = self.arm_at(FAR)
        rc, _ = self.run_main("--sim", "--goto-ready", "--goto-vel", "15", "--max-s", "0.5", "--hold-s", "0", "--no-release")
        self.assertEqual(rc, 0)
        self.assertEqual([m[0] for m in arm.motion], ["gripper", "move_joints"])    # 夹爪没开（FAR 的 J6 = 30°）：先原地张开，再走
        self.assertEqual(arm.motion[0][1], 70.0)
        self.assertEqual(arm.motion[1][1], list(pl.READY_Q_DEG))
        self.assertEqual(arm.motion[1][2], 15.0)
        self.assertEqual(len(self.files(".jsonl")), 1)

    def test_goto_ready_gripper_open_only_moves(self):
        """夹爪已全开（如折叠位起步）：只走 J0–J5，默认 82°/s。"""
        arm = self.arm_at(FAR[:6] + [pl.grip_open_deg()])
        rc, _ = self.run_main("--sim", "--goto-ready", "--max-s", "0.3", "--hold-s", "0", "--no-release")
        self.assertEqual(rc, 0)
        self.assertEqual([(m[0], m[2]) for m in arm.motion], [("move_joints", 82.0)])

    def test_goto_ready_already_there_sends_no_motion(self):
        arm = self.arm_at(READY)
        rc, _ = self.run_main("--sim", "--goto-ready", "--max-s", "0.3", "--hold-s", "0", "--no-release")
        self.assertEqual((rc, arm.motion), (0, []))

    def test_hold_ends_and_soft_limits_fall_back_to_hard(self):
        runner = FakeRunner(plan=lambda k, state7, images: list(READY))     # 命令不动：保持 2 s 后正常结束
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (runner, dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "10")
        self.assertEqual(rc, 0)
        meta = json.loads(self.files(".summary.json")[0].read_text(encoding="utf-8"))
        self.assertEqual((meta["reason"], meta["summary"]["beats"]), ("hold", 61))
        self.assertEqual(meta["gates"]["soft_limits"], [list(x) for x in pl.hard_limits()])   # 没有示范范围：硬限位

    def test_soft_limits_from_checkpoint_range(self):
        rng = {"min": np.array([-24.85, -40.0, 48.44, 0.0, 1.54, 0.0, -11.1]), "max": np.array([0.0, -16.28, 66.86, 69.95, 35.22, 88.42, 64.5])}
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(rng), dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "0.3", "--hold-s", "0")
        self.assertEqual(rc, 0)
        meta = json.loads(self.files(".summary.json")[0].read_text(encoding="utf-8"))
        self.assertEqual(meta["gates"]["soft_limits"][1][0], -50.0)                         # −40 − 10
        self.assertAlmostEqual(meta["gates"]["soft_limits"][1][1], -16.28 + 10.0)            # −16.28 + 10
        self.assertEqual(meta["gates"]["soft_limits"][6][1], 64.5)                          # 64.5 + 10 被硬限位夹住

    def test_gate_trip_exits_1_and_records_the_trip(self):
        def jump(k, state7, images):                                   # 一拍 J0 +40°
            return [40.0, -40.0, 60.0, 0.0, 30.0, 0.0, pl.grip_open_deg()]
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(plan=jump), dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "1.0", "--hold-s", "0")
        self.assertEqual(rc, 1)
        meta = json.loads(self.files(".summary.json")[0].read_text(encoding="utf-8"))
        self.assertEqual((meta["reason"], meta["trip"]["reason"], meta["trip"]["offenders"][0][0]), ("jump", "jump", "J0"))
        self.assertEqual(meta["gates"]["limit_tol_deg"], 3.0)
        self.assertEqual(self.files(".jsonl")[0].read_text(encoding="utf-8"), "")        # 越界的那一拍没发、没记

    def test_limit_trip_past_soft_limit_exits_1(self):
        """软限位在硬限位里面的那一侧超了就停：J1 示范范围 −40…−16.28，软限位上界 −6.28；每拍走 6°，第 7 拍
        （下标 6）到 −4° 越界，不发、停。"""
        def plan(k, state7, images):
            cmd = list(READY)
            cmd[1] = -40.0 + 6.0 * k
            return cmd
        rng = {"min": np.array([-24.85, -40.0, 48.44, 0.0, 1.54, 0.0, -11.1]),
               "max": np.array([0.0, -16.28, 66.86, 69.95, 35.22, 88.42, 64.5])}
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(rng, plan), dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "2.0", "--hold-s", "0")
        self.assertEqual(rc, 1)
        meta = json.loads(self.files(".summary.json")[0].read_text(encoding="utf-8"))
        self.assertEqual((meta["reason"], meta["trip"]["reason"], meta["trip"]["offenders"][0][0]), ("limit", "limit", "J1"))
        self.assertEqual(meta["summary"]["beats"], 6)            # 第 7 拍（下标 6）没发
        self.assertAlmostEqual(meta["gates"]["soft_limits"][1][1], -6.28, places=2)
        self.assertEqual(meta["gates"]["limit_tol_deg"], 3.0)

    def test_summarize_reads_a_log(self):
        self.run_main("--sim", "--max-s", "0.3", "--hold-s", "0")
        log = self.files(".jsonl")[0]
        rc, text = self.capture(lambda: rp.main(["--summarize", str(log)]))
        self.assertEqual(rc, 0)
        self.assertIn("拍数 6", text)                                  # 0.3 s = 6 拍
        self.assertIn("拍数不断", text)

    def capture(self, fn):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fn()
        return rc, buf.getvalue()

    # ---- 实机：必须终端确认 ----
    def test_real_without_tty_refuses(self):
        arm = self.arm_at(READY)
        rc, _ = self.run_main("--real-ok", env=REAL_ENV, tty=False)
        self.assertEqual((rc, arm.events), (2, []))
        self.assertIn("实机要在终端里跑", self.output)

    def test_real_cancel_at_goto_sends_nothing(self):
        arm = self.arm_at(FAR)
        rc, stdin = self.run_main("--real-ok", "--goto-ready", env=REAL_ENV, tty=True, answers=["n"])
        self.assertEqual(rc, 0)
        self.assertEqual((arm.motion, arm.events, self.files(".jsonl")), ([], [], []))
        self.assertEqual(stdin.asked, 1)

    def test_real_cancel_before_policy_takes_over(self):
        arm = self.arm_at(READY)
        rc, stdin = self.run_main("--real-ok", env=REAL_ENV, tty=True, answers=["n"])
        self.assertEqual(rc, 0)
        self.assertEqual((arm.events, self.files(".jsonl")), ([], []))
        self.assertEqual(stdin.asked, 1)

    def test_real_already_at_ready_skips_goto_confirmation(self):
        """上一轮收尾回到准备位、夹爪全开：--goto-ready 不再问，只剩策略接管前那一次回车。"""
        arm = self.arm_at(READY)
        arm.q[1] -= 1.2                                     # 负载轴实测比命令低约 1°，命令角仍在准备位
        rc, stdin = self.run_main("--real-ok", "--goto-ready", "--max-s", "0.3", "--hold-s", "0", "--no-release",
                                  env=REAL_ENV, tty=True, answers=[""])
        self.assertEqual((rc, stdin.asked, arm.motion), (0, 1, []))
        self.assertIn("跳过这次确认", self.output)

    def test_real_ready_measured_but_command_elsewhere_still_asks(self):
        """实测在准备位、命令角不在（比如断电后手拖到附近）：照样问、照样复位。"""
        arm = self.arm_at(READY)
        arm.q_target[0] = 10.0
        rc, stdin = self.run_main("--real-ok", "--goto-ready", env=REAL_ENV, tty=True, answers=["n"])
        self.assertEqual((rc, stdin.asked, arm.motion), (0, 1, []))
        self.assertNotIn("跳过这次确认", self.output)

    def test_real_two_confirmations_then_runs(self):
        arm = self.arm_at(FAR)
        rc, stdin = self.run_main("--real-ok", "--goto-ready", "--max-s", "0.3", "--hold-s", "0", "--no-release",
                                  env=REAL_ENV, tty=True, answers=["", ""])
        self.assertEqual(rc, 0)
        self.assertEqual(stdin.asked, 2)
        self.assertEqual([m[0] for m in arm.motion], ["gripper", "move_joints"])
        self.assertEqual(len(self.files(".jsonl")), 1)
        meta = json.loads(self.files(".summary.json")[0].read_text(encoding="utf-8"))
        self.assertFalse(meta["sim"])
        self.assertEqual(meta["env"], REAL_ENV)
        self.assertEqual(meta["release"]["skipped"], "--no-release")

    # ---- 跑完之后：提示 → 松爪 → 回准备位 ----
    @staticmethod
    def closing_plan(k, state7, images):
        """夹爪每拍合 5°，合到 40° 为止；J0–J5 在准备位不动。"""
        cmd = list(READY)
        cmd[6] = max(40.0, pl.grip_open_deg() - 5.0 * (k + 1))
        return cmd

    def summary(self):
        return json.loads(self.files(".summary.json")[0].read_text(encoding="utf-8"))

    def test_reverse_path_trims_still_tail_and_slows_down(self):
        cmds = [[float(i)] * 6 + [64.0 - i] for i in range(5)] + [[4.0] * 6 + [60.0]] * 3   # 走 4 拍，再保持 3 拍
        path = rp.reverse_path(cmds, slow=2)
        self.assertEqual(path[0].tolist(), cmds[4])          # 起点 = 最后发出的命令（保持段去掉）
        self.assertEqual(path[-1].tolist(), cmds[0])         # 终点 = 第 1 拍
        self.assertEqual(len(path), 4 * 2 + 1)
        self.assertAlmostEqual(float(np.abs(np.diff(path, axis=0)).max()), 0.5)   # 原来每拍 1°，倒放每拍 0.5°

    def test_sim_put_back_reverses_then_goes_ready(self):
        """--put-back：J0 被策略带走、夹爪合上 → 倒放回到第 1 拍 → 夹爪张到全开 → 回准备位。"""
        def plan(k, state7, images):
            cmd = self.closing_plan(k, state7, images)
            cmd[0] = float(k)
            return cmd
        arm = self.arm_at(READY)
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(plan=plan), dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "1.0", "--hold-s", "0", "--put-back")
        self.assertEqual(rc, 0, self.output)
        self.assertEqual(arm.events.count("stream_start"), 2)                   # 策略一次、倒放一次
        rel = self.summary()["release"]
        self.assertTrue(rel["put_back"])
        self.assertEqual(rel["done_beats"], rel["beats"])
        self.assertTrue(rel["home"])
        np.testing.assert_allclose(arm.q, READY, atol=0.5)
        self.assertIn("倒放走完", self.output)

    def test_real_put_back_answer_n_keeps_still(self):
        arm = self.arm_at(READY)
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(plan=self.closing_plan), dict(INFO))):
            rc, stdin = self.run_main("--real-ok", "--max-s", "0.3", "--hold-s", "0", "--put-back", env=REAL_ENV,
                                      tty=True, answers=["", "n"])
        self.assertEqual((rc, stdin.asked, arm.events.count("stream_start")), (0, 2, 1))
        self.assertEqual(self.summary()["release"]["answer"], "n")

    def test_sim_release_after_max_s(self):
        """仿真里收尾自动确认：到 --max-s 之后臂从策略留下的姿态回到准备位（夹爪本来就开着，不动）。"""
        arm = self.arm_at(READY)
        rc, _ = self.run_main("--sim", "--max-s", "1.0", "--hold-s", "0")
        self.assertEqual(rc, 0)
        self.assertEqual([m[0] for m in arm.motion], ["move_joints"])
        self.assertEqual(arm.motion[0][1], list(pl.READY_Q_DEG))
        self.assertEqual(arm.motion[0][2], 82.0)                            # 同 --goto-vel（默认 82）
        self.assertIn("== 收尾 ==", self.output)
        self.assertIn("① 夹爪已经全开，不动：J6 实测 64.2°", self.output)
        self.assertEqual(rp.RELEASE_PROMPT, "先托住瓶子。按回车：原地松开夹爪，然后回准备位；输入 n 保持不动：")
        self.assertIn("② J0–J5 回到准备位（82°/s）", self.output)
        rel = self.summary()["release"]
        self.assertEqual((rel["answer"], rel["gripper"]["moved"], rel["gripper"]["arrived"],
                          rel["home"]["moved"], rel["home"]["arrived"]), ("回车", False, True, True, True))
        np.testing.assert_allclose(arm.q, READY, atol=1e-9)
        self.assertEqual(arm.events[-1], "stream_stop")

    def test_sim_release_opens_the_gripper_first(self):
        """夹爪合着（夹着瓶子）：先原地张开，到位了才看 J0–J5（这里本来就在准备位，不再动）。"""
        arm = self.arm_at(READY)
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(plan=self.closing_plan), dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "1.0", "--hold-s", "0")
        self.assertEqual(rc, 0)
        self.assertEqual([(m[0], m[1]) for m in arm.motion], [("gripper", 70.0)])
        self.assertIn("① 夹爪张开到全开：J6 实测 64.2°", self.output)
        self.assertAlmostEqual(arm.q[6], pl.grip_open_deg())
        rel = self.summary()["release"]
        self.assertEqual((rel["gripper"]["moved"], rel["gripper"]["arrived"], rel["home"]["moved"]), (True, True, False))

    def test_release_after_a_gate_trip_too(self):
        """被闸拦下（退出码 1）之后同样提示；越界的那条命令没发出去，臂停在上一条命令上，再从那里松爪、回准备位。"""
        arm = self.arm_at(READY)

        def plan(k, state7, images):
            return ([40.0, -40.0, 60.0, 0.0, 30.0, 0.0, 45.0] if k == 10 else self.closing_plan(k, state7, images))
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(plan=plan), dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "1.0", "--hold-s", "0")
        self.assertEqual(rc, 1)
        self.assertEqual(self.summary()["reason"], "jump")
        self.assertEqual([m[0] for m in arm.motion], ["gripper"])
        self.assertIn("跳变闸拦下", self.output)
        self.assertIn("① 夹爪张开到全开", self.output)
        self.assertEqual(self.summary()["release"]["answer"], "回车")

    def test_release_after_hold_end(self):
        runner = FakeRunner(plan=lambda k, state7, images: list(READY))
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (runner, dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "10")
        self.assertEqual(rc, 0)
        self.assertEqual(self.summary()["release"]["answer"], "回车")

    def test_no_release_keeps_the_old_behaviour(self):
        arm = self.arm_at(READY)
        rc, _ = self.run_main("--sim", "--max-s", "1.0", "--hold-s", "0", "--no-release")
        self.assertEqual((rc, arm.motion), (0, []))
        self.assertNotIn("先托住瓶子", self.output)
        self.assertNotIn("== 收尾 ==", self.output)
        self.assertEqual(self.summary()["release"]["skipped"], "--no-release")

    def test_no_release_prompt_after_ctrl_estop(self):
        arm = self.arm_at(READY)

        def plan(k, state7, images):
            if k == 5:
                arm.ctrl_state = pl.CTRL_ESTOP
            return default_plan(k, state7, images)
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(plan=plan), dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "1.0", "--hold-s", "0")
        self.assertEqual((rc, arm.motion), (1, []))
        self.assertNotIn("先托住瓶子", self.output)
        self.assertEqual(self.summary()["release"]["skipped"], "结束方式是 ctrl，不提示")

    def test_no_release_prompt_after_ctrl_c(self):
        arm = self.arm_at(READY)

        def plan(k, state7, images):
            if k == 5:
                raise KeyboardInterrupt
            return default_plan(k, state7, images)
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(plan=plan), dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "1.0", "--hold-s", "0")
        self.assertEqual((rc, arm.motion), (130, []))
        self.assertNotIn("先托住瓶子", self.output)

    def test_real_release_is_a_third_confirmation(self):
        arm = self.arm_at(FAR)
        rc, stdin = self.run_main("--real-ok", "--goto-ready", "--max-s", "0.3", "--hold-s", "0",
                                  env=REAL_ENV, tty=True, answers=["", "", ""])
        self.assertEqual(rc, 0)
        self.assertEqual(stdin.asked, 3)                                   # 复位、策略接管、收尾
        self.assertEqual([m[0] for m in arm.motion], ["gripper", "move_joints", "move_joints"])

    def test_real_release_answer_n_keeps_still(self):
        arm = self.arm_at(READY)
        rc, stdin = self.run_main("--real-ok", "--max-s", "0.3", "--hold-s", "0", env=REAL_ENV, tty=True,
                                  answers=["", "n"])
        self.assertEqual((rc, stdin.asked), (0, 2))                        # 起步一次、收尾一次；跑完的退出码不因为回答 n 而变
        self.assertEqual(arm.motion, [])
        self.assertIn("保持不动", self.output)
        self.assertEqual(self.summary()["release"]["answer"], "n")
        self.assertEqual(self.summary()["summary"]["beats"], 6)             # 那一条的记录不受影响

    def test_release_stops_when_the_gripper_does_not_open(self):
        class StuckGripper(FakeArm):
            def gripper(self, mm, **kw):                                   # 被挡住：指令发了，J6 不动
                self.motion.append(("gripper", float(mm)))
                return {"ok": True, "duration_s": 1.0, "j6_deg": pl.grip_open_deg()}
        arm = self.arm = StuckGripper(READY)
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(plan=self.closing_plan), dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "0.5", "--hold-s", "0", "--settle-s", "0.05")
        self.assertEqual(rc, 1)
        self.assertEqual([m[0] for m in arm.motion], ["gripper"])          # 张爪没到位：不回准备位
        self.assertIn("夹爪没有张到位", self.output)
        rel = self.summary()["release"]
        self.assertEqual((rel["gripper"]["moved"], rel["gripper"]["arrived"], rel["home"], "error" in rel),
                         (True, False, None, True))

    def test_release_stops_when_the_arm_does_not_reach_ready(self):
        class StuckArm(FakeArm):
            def move_joints(self, q_deg, vel_dps=80, **kw):                # 被挡住：指令发了，不动
                self.motion.append(("move_joints", [float(v) for v in q_deg], vel_dps))
                return {"ok": True, "duration_s": 1.0}
        arm = self.arm = StuckArm(READY)
        rc, _ = self.run_main("--sim", "--max-s", "0.5", "--hold-s", "0", "--settle-s", "0.05")
        self.assertEqual(rc, 1)
        self.assertEqual([m[0] for m in arm.motion], ["move_joints"])
        self.assertIn("没有回到准备位", self.output)
        rel = self.summary()["release"]
        self.assertEqual((rel["gripper"]["arrived"], rel["home"]["moved"], rel["home"]["arrived"]), (True, True, False))

    def test_released_arm_at_release_time_is_left_alone(self):
        arm = self.arm_at(READY)

        def plan(k, state7, images):
            if k == 5:
                arm.ctrl_state = pl.CTRL_RELEASED                          # 跑的中途臂失力了
            return default_plan(k, state7, images)
        with mock.patch.object(rp, "load_policy", lambda *a, **k: (FakeRunner(plan=plan), dict(INFO))):
            rc, _ = self.run_main("--sim", "--max-s", "0.5", "--hold-s", "0")
        self.assertEqual((rc, arm.motion), (1, []))
        self.assertIn("失力", self.output)

    def test_ctrl_c_during_the_release_motion(self):
        class Interrupted(FakeArm):
            def move_joints(self, q_deg, vel_dps=80, **kw):
                raise KeyboardInterrupt
        self.arm = Interrupted(READY)
        rc, _ = self.run_main("--sim", "--max-s", "0.5", "--hold-s", "0")
        self.assertEqual(rc, 130)


class FakeDirect:
    """wrist_camera.WristDirectCamera 的替身：记下构造参数，prepare / start / verify_controls 都成功。fail = prepare 抛的异常。"""
    made, fail = [], None

    def __init__(self, name="wrist", device=None, device_name="direct", fps=30, width=848, height=480, pixel_format="YUYV"):
        self.name, self.device, self.device_name = name, device, device_name
        self.fps, self.width, self.height, self.pixel_format = fps, width, height, pixel_format
        self.calls, self.size, self.error = [], (height, width), None
        self.want, self.controls = {"exposure_dynamic_framerate": 0}, {"exposure_dynamic_framerate": 0, "auto_exposure": 3}
        FakeDirect.made.append(self)

    @property
    def started(self):
        return "start" in self.calls

    def prepare(self):
        self.calls.append("prepare")
        if FakeDirect.fail is not None:
            raise FakeDirect.fail

    def start(self):
        self.calls.append("start")

    def verify_controls(self):
        self.calls.append("verify_controls")

    def stop(self):
        self.calls.append("stop")

    def describe(self):
        return f"{self.name}：{self.device} 直开"


class FakeBuilt:
    """record.build_cameras 造出来的相机的替身（TeleimagerCamera、假相机都算）。"""

    def __init__(self, name):
        self.name, self.size, self.error, self.calls = name, (480, 848), None, []
        self.stopped = False

    started = property(lambda self: True)

    def prepare(self):
        self.calls.append("prepare")

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.stopped = True

    def describe(self):
        return f"{self.name}：录制器建的"


@unittest.skipUnless(HAVE_RP, "这个环境导入不了 run_policy（要 d1t_sdk / cyclonedds）")
class TestStartCameras(unittest.TestCase):
    """start_cameras：腕部默认自己直开（WristDirectCamera）；给了 --wrist-endpoint 或 --fake-camera 才交给 record.build_cameras。"""

    def setUp(self):
        FakeDirect.made, FakeDirect.fail = [], None
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def start(self, argv, want=None):
        """→ (args, 相机, 录制器 build_cameras 看到的 --cameras, 终端输出, 出错时的异常)。"""
        args = rp.parse_args([str(Path(self.tmp.name) / "ckpt"), "--sim", *argv])
        built, cams, error, out = {}, {}, None, io.StringIO()
        objs = built["objs"] = {}                                     # 录制器 build_cameras 造出来的那几个

        def build_cameras(a):
            built["cameras"] = a.cameras
            objs.update({name: FakeBuilt(name) for name in a.cameras.split(",") if name})
            return dict(objs)

        with mock.patch.object(rp, "build_cameras", build_cameras), \
                mock.patch.object(rp, "lock_side_camera", lambda cam: None), \
                mock.patch.object(rp.wc, "WristDirectCamera", FakeDirect), contextlib.redirect_stdout(out):
            try:
                cams = rp.start_cameras(args, want or INFO["images"])
            except RuntimeError as e:
                error = e
        return args, cams, built, out.getvalue(), error

    def test_default_opens_the_wrist_camera_directly(self):
        args, cams, built, text, error = self.start([])
        self.assertIsNone(error)
        self.assertEqual((built["cameras"], args.cameras), ("side", "side"))    # 录制器的 build_cameras 只建第二路
        self.assertEqual(list(cams), ["wrist", "side"])                        # 先腕部后第二路（同录制器）
        made = cams["wrist"]
        self.assertIs(made, FakeDirect.made[-1])
        self.assertEqual((made.device, made.device_name, made.width, made.height, made.fps, made.pixel_format),
                         (None, "RealSense", 848, 480, 30, "YUYV"))
        self.assertEqual(made.calls[:3], ["prepare", "start", "verify_controls"])
        self.assertEqual(cams["side"].calls, ["start"])                        # 替身不是 V4L2Camera：不 prepare、不锁
        self.assertIn("只设了 exposure_dynamic_framerate", text)
        self.assertIn("auto_exposure=3", text)

    def test_old_path_only_when_the_endpoint_is_given(self):
        args, cams, built, text, _ = self.start(["--wrist-endpoint", "tcp://127.0.0.1:55555"])
        self.assertEqual((built["cameras"], FakeDirect.made), ("wrist,side", []))
        self.assertEqual(cams["wrist"].calls, ["start"])                      # TeleimagerCamera 不用 prepare
        self.assertEqual(args.wrist_endpoint, "tcp://127.0.0.1:55555")

    def test_fake_cameras(self):
        _, cams, built, _, _ = self.start(["--fake-camera"])
        self.assertEqual((built["cameras"], FakeDirect.made), ("wrist,side", []))

    def test_wrist_device_and_size_are_passed_through(self):
        _, cams, _, _, error = self.start(["--wrist-device", "/dev/video9", "--wrist-width", "640", "--wrist-height", "480",
                                           "--wrist-fps", "15"], want={"wrist": (480, 640)})
        self.assertIsNone(error)
        made = cams["wrist"]
        self.assertEqual((made.device, made.width, made.height, made.fps), ("/dev/video9", 640, 480, 15))

    def test_wrist_only_checkpoint_never_hands_an_empty_list_to_the_recorder_builder(self):
        args, cams, built, _, error = self.start([], want={"wrist": (480, 848)})
        self.assertIsNone(error)
        self.assertEqual((args.cameras, list(cams)), ("", ["wrist"]))
        self.assertNotIn("cameras", built)                                   # 录制器的 build_cameras 一次都没调

    def test_size_mismatch_names_the_wrist_options_and_stops_everything(self):
        _, cams, built, _, error = self.start([], want={"wrist": (480, 640), "side": (480, 848)})
        self.assertIsNotNone(error)
        self.assertIn("wrist 的画面是 848×480，训练时是 640×480", str(error))
        self.assertIn("--wrist-width", str(error))
        self.assertEqual(FakeDirect.made[-1].calls[-1], "stop")                # 出错时两路都停掉
        self.assertTrue(built["objs"]["side"].stopped)

    def test_busy_camera_message_comes_from_prepare(self):
        FakeDirect.fail = RuntimeError(rp.wc.busy_message("/dev/video6", ["917819 /x/python -u -m teleimager.server"]))
        _, cams, built, _, error = self.start([])
        self.assertIn("正被 TeleRobot 占着", str(error))
        self.assertIn("--wrist-endpoint", str(error))
        self.assertEqual(built["objs"]["side"].calls, [])                      # 腕部没准备好，第二路还没起
        self.assertTrue(built["objs"]["side"].stopped)                         # 但收尾照样把它停掉


if __name__ == "__main__":
    unittest.main(verbosity=2)
