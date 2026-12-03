#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lock_status.py 的离线测试：逐条日志里读回的控制项，和要锁的值逐项比。不碰相机、不要 LeRobot。

    python3 tools/recorder/test_lock_status.py
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lock_status as ls  # noqa: E402


def controls(**override):
    """一条里第二路相机读回的控制项：默认全都等于要锁的值；override 用来改坏其中几项。"""
    got = {name: value for name, value, _ in ls.WANT}
    got.update(override)
    return got


def record(controls_, **kw):
    """一条的日志，格式同 record.py 写的 episodes.jsonl。"""
    rec = {"wall": "2026-11-27 11:28:48", "where": "训练集", "reason": "keep", "episode_index": 0,
           "frames": 1189, "duration_s": 59.399, "max_pair_ms": {"wrist": 16.74, "side": 18.0}, "save_s": 29.499,
           "bytes": 32775157, "cam_gaps": {"wrist": 0, "side": 0}, "cam_dropped": {"wrist": 0, "side": 0},
           "cameras": {"wrist": {"endpoint": "tcp://127.0.0.1:55555", "device": None, "controls": None},
                       "side": {"endpoint": None, "device": "/dev/video8", "controls": controls_}}}
    rec.update(kw)
    return rec


def write(root: Path, records) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "episodes.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return root


class TestLockStatus(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="p23_lock_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_tool(self, root, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = ls.main([str(root), *extra])
        return rc, out.getvalue()

    def test_values_match_the_recorder_defaults(self):
        """要锁的数值就是 record.py 的默认值，两边不能走散。"""
        try:
            import record
        except ImportError:
            self.skipTest("这个环境导入不了 record.py（要 d1t_sdk）")
        want = {name: value for name, value, _ in ls.WANT}
        self.assertEqual(want["exposure_time_absolute"], record.SIDE_DEFAULTS["exposure"])
        self.assertEqual(want["white_balance_temperature"], record.SIDE_DEFAULTS["wb"])
        self.assertEqual(want["focus_absolute"], record.SIDE_DEFAULTS["focus"])
        self.assertEqual(want["power_line_frequency"], {"50": 1, "60": 2}[str(record.SIDE_DEFAULTS["power_line_hz"])])

    def test_all_locked_passes_and_prints_every_item(self):
        root = write(self.tmp / "ds", [record(controls())])
        rc, text = self.run_tool(root)
        self.assertEqual(rc, 0, text)
        self.assertEqual(text.count(" 读回 "), len(ls.WANT), "锁住的项逐项列出来")
        self.assertRegex(text, r"exposure_time_absolute\s+读回 1250\s+曝光 1250（单位 100 µs）")
        self.assertRegex(text, r"第 0 条 → 训练集（keep）：1189 帧 59\.399 s；配对最大差 \{'wrist': 16\.74, 'side': 18\.0\} ms")
        self.assertIn("录制期间相机断档 {'wrist': 0, 'side': 0}", text)
        self.assertIn("第二路相机：/dev/video8", text)
        self.assertIn("都锁住了", text)
        self.assertIn("结论：要锁的项都读回了设定的值", text)

    def test_one_item_off_fails_and_says_which(self):
        root = write(self.tmp / "ds", [record(controls(focus_automatic_continuous=1, exposure_time_absolute=625))])
        rc, text = self.run_tool(root)
        self.assertEqual(rc, 1)
        self.assertRegex(text, r"focus_automatic_continuous\s+读回 1\s+自动对焦关\s+← 不一致")
        self.assertRegex(text, r"exposure_time_absolute\s+读回 625\s+曝光 1250（单位 100 µs）\s+← 不一致")
        self.assertEqual(text.count(" 读回 "), 2, "只列不对的项")
        self.assertNotIn("都锁住了", text)
        self.assertIn("结论：2 项没锁住", text)

    def test_rejected_and_kept_episodes_are_both_looked_at(self):
        bad = record(controls(white_balance_automatic=1), episode_index=1, where="rejected/", reason="sync")
        root = write(self.tmp / "ds", [record(controls()), bad])
        rc, text = self.run_tool(root)
        self.assertEqual(rc, 1)
        self.assertIn("第 0 条", text)
        self.assertIn("第 1 条 → rejected/（sync）", text)
        rc, text = self.run_tool(root, "--episode", "0")
        self.assertEqual(rc, 0, text)
        self.assertNotIn("第 1 条", text)

    def test_fake_camera_or_missing_side_is_reported(self):
        root = write(self.tmp / "ds", [record(controls(), cameras={"wrist": {"fake": True}})])
        rc, text = self.run_tool(root)
        self.assertEqual(rc, 1)
        self.assertIn("这条的日志里没有读回的控制项（没录第二路，或用的是假相机）", text)
        self.assertIn("结论：1 项没锁住", text)

    def test_not_a_recorder_directory(self):
        self.assertEqual(self.run_tool(self.tmp / "nope")[0], 2)
        self.assertEqual(self.run_tool(write(self.tmp / "ds", []))[0], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
