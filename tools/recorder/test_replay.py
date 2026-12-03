#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""replay.py 日志核对（verify_log）的离线测试：不连臂，只造逐帧日志。

    python3 tools/recorder/test_replay.py
replay.py 导入了 d1t_sdk，导入不了的环境里整组自动跳过。
"""
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    import replay
except ImportError:
    replay = None


def beats_for(n, lead=0, vel=1.0):
    """按 replay.py 主循环同样的规则，造出每一拍「发的是第几个命令」：每拍都发，放慢时同一个命令连发几拍。"""
    total = math.ceil((n - 1 - lead) / vel) + 1
    return [min(int(beat * vel) + lead, n - 1) for beat in range(total)]


def rows_of(sent):
    return [{"k": k, "sent": s, "t": round(k * 0.05, 4), "meas": [0.0] * 7} for k, s in enumerate(sent)]


@unittest.skipUnless(replay is not None, "这个环境导入不了 replay.py（要 d1t_sdk）")
class TestVerifyLog(unittest.TestCase):
    def check(self, sent, n=None, lead=0, vel=1.0):
        return replay.verify_log(rows_of(sent), n or len(sent), lead, vel)

    def test_full_speed_is_strictly_increasing(self):
        sent = beats_for(40)
        self.assertEqual(sent, list(range(40)))
        v = self.check(sent, 40)
        self.assertEqual((v["missing"], v["in_order"], v["max_repeat"]), ([], True, 1))

    def test_half_speed_sends_each_command_twice_and_is_in_order(self):
        """回归：--vel-scale 0.5 时每个命令发两拍，原先按严格递增判，
        半速回放总打印「顺序错乱」，是误报。"""
        sent = beats_for(40, vel=0.5)
        self.assertEqual((len(sent), sent[:5], sent[-1]), (79, [0, 0, 1, 1, 2], 39))
        v = self.check(sent, 40, vel=0.5)
        self.assertEqual((v["missing"], v["in_order"], v["max_repeat"]), ([], True, 2))

    def test_other_speeds(self):
        for vel in (0.9, 0.7, 0.5, 0.34, 0.3, 0.2, 0.1):
            with self.subTest(vel=vel):
                sent = beats_for(30, vel=vel)
                self.assertEqual(sent[-1], 29, "最后一个命令要发得出去（速度除不尽的时候原先会被跳过）")
                v = self.check(sent, 30, vel=vel)
                self.assertEqual((v["missing"], v["in_order"]), ([], True))
                self.assertLessEqual(v["max_repeat"], math.ceil(round(1.0 / vel, 6)))

    def test_the_last_command_is_sent_at_any_speed(self):
        """回归：末尾原先有一条「beat*vel > n-1 就当收尾、不再发」的特判。速度除不尽时（0.9、0.7、0.3…）最后一拍
        beat*vel 超过 n-1、下标却正是 n-1，于是最后一个命令永远发不出去。现在每拍都发，没有这条特判。"""
        def old_rule(n, vel):
            return [min(int(beat * vel), n - 1) if beat * vel <= n - 1 else None
                    for beat in range(math.ceil((n - 1) / vel) + 1)]

        for n, vel in ((30, 0.9), (30, 0.7), (41, 0.3), (333, 0.9)):
            old = [s for s in old_rule(n, vel) if s is not None]
            self.assertNotIn(n - 1, old, "旧规则：最后一个命令没发出去")
            self.assertEqual(beats_for(n, vel=vel)[-1], n - 1, "新规则：最后一拍发的就是最后一个命令")
        self.assertEqual(beats_for(40, vel=0.5)[-1], 39)       # 除得尽的速度两种规则一样
        self.assertEqual(beats_for(40)[-1], 39)

    def test_qtarget_column_starts_from_the_lead(self):
        v = self.check(beats_for(40, lead=2, vel=0.5), 40, lead=2, vel=0.5)
        self.assertEqual((v["missing"], v["in_order"], v["max_repeat"]), ([], True, 2))

    def test_a_command_that_was_never_sent(self):
        sent = beats_for(40)
        sent[7] = None                                  # 第 7 个命令没发出去
        v = self.check(sent, 40)
        self.assertEqual((v["missing"], v["in_order"]), ([7], True))

    def test_out_of_order_is_still_caught(self):
        sent = beats_for(40)
        sent[9], sent[10] = sent[10], sent[9]
        v = self.check(sent, 40)
        self.assertEqual((v["missing"], v["in_order"]), ([], False))

    def test_repeated_command_at_full_speed_is_caught(self):
        sent = beats_for(40)
        sent[10] = sent[9]                              # 原速下同一个命令不该发两拍
        v = self.check(sent, 40)
        self.assertEqual((v["missing"], v["in_order"], v["max_repeat"]), ([10], False, 2))

    def test_too_many_repeats_at_half_speed_is_caught(self):
        sent = beats_for(40, vel=0.5)
        sent[10] = sent[9]                              # 第 5 个命令发了 3 拍
        v = self.check(sent, 40, vel=0.5)
        self.assertEqual((v["max_repeat"], v["in_order"]), (3, False))

    def test_empty_log(self):
        v = self.check([], 40)
        self.assertEqual((v["missing"], v["in_order"], v["max_repeat"]), (list(range(40)), True, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
