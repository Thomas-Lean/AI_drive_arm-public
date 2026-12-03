#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compare_replay.py 的离线测试：平移对照的统计、拍数核对、通过 / 不通过的判据。

    python3 tools/recorder/test_compare_replay.py
不需要 LeRobot，也不要臂：数据集用替身（只给 compare_replay 读的那几列），回放日志现写。
"""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compare_replay as cr  # noqa: E402
from lerobot_writer import Q_TARGET_KEY, STATE_KEY  # noqa: E402


def ramp(n=40, step=1.0):
    """每个关节每帧走 step 度的实测轨迹 [n, 7]。"""
    return np.tile(np.arange(n, dtype=float)[:, None] * step, (1, 7))


def all_nan(stats):
    return all(math.isnan(v) for v in stats)


def lagged_by(state, k):
    """比 state 晚 k 拍的轨迹：第 j 拍的实测 = 录制第 j-k 帧；开头 k 拍补第 0 帧。"""
    return np.vstack([np.repeat(state[:1], k, axis=0), state[:-k]])


def rows_of(meas):
    """replay.py 的逐帧日志行：每拍都发了、序号都对。"""
    return [{"k": k, "sent": k, "t": round(k * 0.05, 4), "meas": [float(x) for x in row]}
            for k, row in enumerate(meas)]


class FakeDataset:
    """LeRobotDataset 的替身：只有 compare_replay 读的几列和条数。"""

    def __init__(self, state, q_target):
        self.num_episodes = 1
        self.hf_dataset = {"episode_index": np.zeros(len(state), int), STATE_KEY: state.astype(np.float32),
                           Q_TARGET_KEY: q_target.astype(np.float32)}


def run(tmp, state, q_target, rows, *extra):
    """按 compare_replay.main 跑一遍（数据集换成替身）→ (退出码, 打印的内容)。"""
    log = Path(tmp) / "replay.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = io.StringIO()
    with mock.patch.object(cr, "load_dataset", lambda root: FakeDataset(state, q_target)), \
            contextlib.redirect_stdout(out):
        rc = cr.main([str(Path(tmp) / "ds"), str(log), *extra])
    return rc, out.getvalue()


class TestCompare(unittest.TestCase):
    def test_identical_trajectories(self):
        res = cr.compare(ramp(), ramp())
        self.assertEqual(res["n"], 40)
        self.assertEqual(res["same"], (0.0, 0.0, 0.0))

    def test_shifted_comparison_is_exactly_the_shift(self):
        """每帧走 1° 的轨迹：平移 k 帧再比，差恰好是 k°——对照行量的是「错开几帧」。"""
        res = cr.compare(ramp(), ramp())
        for k in cr.SHIFTS:
            self.assertEqual(res[f"late{k}"], (float(k), float(k), float(k)), f"late{k}")
            self.assertEqual(res[f"early{k}"], (float(k), float(k), float(k)), f"early{k}")

    def test_flat_trajectory_cannot_tell_alignment(self):
        """臂没动的轨迹怎么平移都是 0：所以 Mock 自测另外要求命令角动过（--min-move-deg）。"""
        state = np.zeros((40, 7))
        res = cr.compare(state, state)
        for key in ("same", "late1", "early1", "late2", "early2"):
            self.assertEqual(res[key], (0.0, 0.0, 0.0), key)

    def test_lagging_replay_fails_same_frame_and_matches_the_late_row(self):
        state = ramp()
        res = cr.compare(lagged_by(state, 1), state)
        self.assertEqual(res["same"][2], 1.0)                    # 同帧差 1°：判不出来对齐
        self.assertEqual(res["late1"], (0.0, 0.0, 0.0))          # 平移一帧后完全重合：差的是一个控制周期
        res2 = cr.compare(lagged_by(state, 2), state)
        self.assertEqual(res2["same"][2], 2.0)
        self.assertEqual(res2["late2"], (0.0, 0.0, 0.0))

    def test_unequal_lengths_compare_the_overlap(self):
        res = cr.compare(ramp(50), ramp(30))
        self.assertEqual(res["n"], 30)
        self.assertEqual(res["same"], (0.0, 0.0, 0.0))

    def test_too_few_beats_gives_nan_not_a_crash(self):
        """去掉前 skip 拍之后没得比的，三个数给 nan，不报错。"""
        for n in (0, 1, 3, 6, 7):
            res = cr.compare(ramp(n), ramp(n))
            self.assertEqual(res["n"], n)
            for key in ("same", "late1", "early1", "late2", "early2"):
                self.assertTrue(all(math.isnan(v) for v in res[key]) or all(math.isfinite(v) for v in res[key]),
                                (n, key, res[key]))
        # 同帧有 n 对：下标 5 是第一个算的，n=6 留 1 对
        self.assertEqual(cr.compare(ramp(6), ramp(6))["same"], (0.0, 0.0, 0.0))
        # 晚 / 早 1 帧只有 n-1 对：n=6 时 5 对全落在前 5 拍里
        self.assertTrue(all_nan(cr.compare(ramp(6), ramp(6))["late1"]))
        self.assertEqual(cr.compare(ramp(7), ramp(7))["late1"], (1.0, 1.0, 1.0))
        # 晚 / 早 2 帧只有 n-2 对
        self.assertTrue(all_nan(cr.compare(ramp(7), ramp(7))["late2"]))
        self.assertEqual(cr.compare(ramp(8), ramp(8))["late2"], (2.0, 2.0, 2.0))
        # 回放日志是空的
        self.assertTrue(all_nan(cr.compare(ramp(0), ramp(40))["same"]))

    def test_custom_skip(self):
        res = cr.compare(ramp(), ramp(), skip=0)
        self.assertEqual(res["n"], 40)
        self.assertEqual(res["same"], (0.0, 0.0, 0.0))


class TestMain(unittest.TestCase):
    def test_pass_prints_expected_beats_and_shift_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ramp()
            rc, out = run(tmp, state, state, rows_of(state), "--min-move-deg", "2")
        self.assertEqual(rc, 0, out)
        self.assertIn("RESULT: PASS", out)
        self.assertIn("第 0 条 40 帧；回放日志 40 拍（按 action 列应为 40）", out)
        self.assertIn("对照 35 拍 × 7 轴", out)
        self.assertIn("同一帧（对齐）：    中位 0.000°  95% 分位 0.000°  最大 0.000°", out)
        self.assertIn("对照·回放晚 2 帧：  中位 2.000°  95% 分位 2.000°  最大 2.000°", out)
        self.assertIn("对照·回放早 2 帧：  中位 2.000°  95% 分位 2.000°  最大 2.000°", out)
        self.assertIn("变化范围（度）： [39.0, 39.0, 39.0, 39.0, 39.0, 39.0, 39.0]", out)

    def test_lagging_replay_fails_with_the_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ramp()
            rc, out = run(tmp, state, state, rows_of(lagged_by(state, 1)))
            rc_loose, out_loose = run(tmp, state, state, rows_of(lagged_by(state, 1)), "--tol-deg", "2")
        self.assertEqual(rc, 1)
        self.assertIn("RESULT: FAIL 同帧最大差 1.000° 超过 0.5°", out)
        self.assertEqual(rc_loose, 0, out_loose)                 # 放宽到 2° 就过：判据就是同帧最大差

    def test_wrong_number_of_beats_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ramp()
            rc, out = run(tmp, state, state, rows_of(state[:-1]))
        self.assertEqual(rc, 1)
        self.assertIn("RESULT: FAIL 回放拍数应为 40，实际 39", out)

    def test_arm_not_moved_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ramp()
            rc, out = run(tmp, state, np.zeros_like(state), rows_of(state), "--min-move-deg", "2")
        self.assertEqual(rc, 1)
        self.assertIn("RESULT: FAIL 臂没被带动（命令角最大变化 0.00° < 2°）", out)
        with tempfile.TemporaryDirectory() as tmp:               # 不给 --min-move-deg 就不查
            rc, out = run(tmp, state, np.zeros_like(state), rows_of(state))
        self.assertEqual(rc, 0, out)

    def test_report_only_skips_the_same_frame_verdict_but_not_the_rest(self):
        """真臂回放：同帧差本来就有几度，不下结论；拍数不对、臂没动照样不通过。"""
        with tempfile.TemporaryDirectory() as tmp:
            state = ramp()
            rc, out = run(tmp, state, state, rows_of(lagged_by(state, 1)), "--report-only")
            self.assertEqual(rc, 0, out)
            self.assertIn("同一帧（对齐）：    中位 1.000°  95% 分位 1.000°  最大 1.000°", out)   # 数照样打印
            self.assertIn("RESULT: 拍数对、臂被带动；同帧差见上，不下通过与否的结论", out)
            rc, out = run(tmp, state, state, rows_of(state[:-1]), "--report-only")
            self.assertEqual(rc, 1)
            self.assertIn("RESULT: FAIL 回放拍数应为 40，实际 39", out)
            rc, out = run(tmp, state, np.zeros_like(state), rows_of(state), "--report-only", "--min-move-deg", "2")
            self.assertEqual(rc, 1)
            self.assertIn("RESULT: FAIL 臂没被带动（命令角最大变化 0.00° < 2°）", out)

    def test_qtarget_column_expects_two_fewer_beats(self):
        """按 q_target 列回放，最后两帧没有后续命令：应为 n-2 拍。"""
        with tempfile.TemporaryDirectory() as tmp:
            state = ramp()
            rc, out = run(tmp, state, state, rows_of(state[:-2]), "--column", "q_target")
            rc_full, out_full = run(tmp, state, state, rows_of(state), "--column", "q_target")
        self.assertEqual(rc, 0, out)
        self.assertIn("回放日志 38 拍（按 q_target 列应为 38）", out)
        self.assertEqual(rc_full, 1)
        self.assertIn("RESULT: FAIL 回放拍数应为 38，实际 40", out_full)

    def test_missing_episode_and_empty_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ramp()
            rc, out = run(tmp, state, state, rows_of(state), "--episode", "3")
            self.assertEqual(rc, 2)
            rc, out = run(tmp, state, state, [])
            self.assertEqual(rc, 2)

    def test_empty_or_missing_dataset_is_one_line(self):
        """数据集读不了（目录不是数据集、或录的几条全被作废）：一句话 + 退出码 2。"""
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "replay.jsonl"
            log.write_text(json.dumps(rows_of(ramp())[0]) + "\n", encoding="utf-8")
            for exc in (RuntimeError("某目录 的训练集里一条都没有"), FileNotFoundError("某目录 不是 LeRobot 数据集目录")):
                err = io.StringIO()
                with mock.patch.object(cr, "load_dataset", side_effect=exc), contextlib.redirect_stderr(err):
                    rc = cr.main([str(Path(tmp) / "ds"), str(log)])
                self.assertEqual(rc, 2)
                self.assertEqual(err.getvalue().strip(), str(exc))


if __name__ == "__main__":
    unittest.main(verbosity=2)
