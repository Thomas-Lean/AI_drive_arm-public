#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_train_run — train.sh 的启动器 train_run.py 的离线测试：不训练、不用 GPU、不连臂。

    python3 tools/act/test_train_run.py

盯着几处解析：lerobot 的步日志从第 1000 步起把步数写成「step:1K」「step:1.1K」、样本数写成「smpl:8K」（
之前读成了第 1 步，2000 步的训练被汇总成「最后一条是第 2 步、每步 3.9 s」）；「--」之后的参数原样透传；ALL_PROXY 的
socks → http；终端回显过滤；--resummarize 把旧目录里的步数补正。只要 numpy（画曲线那一项要 matplotlib，没装会跳过）。
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent / "recorder")):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_run as tr  # noqa: E402

MPL = importlib.util.find_spec("matplotlib") is not None
MOCK = next((HERE.parents[1] / "tests" / "runs").glob("2026-11-27-P2.3-Mock*/mock-110314/dataset"), None)
STEP_TAIL = ("ep:29 epch:29.17 loss:1.586 grdn:64.582 lr:1.0e-05 data_s:0.002 prep_s:0.000 updt_s:0.400 "
             "step_s:0.402 smp/s:20 l1_loss:0.140 kld_loss:0.113")


def quiet():
    """把 stdout 和 stderr 都收起来（被测函数会打印）。→ (上下文, out, err)。"""
    out, err = io.StringIO(), io.StringIO()
    stack = contextlib.ExitStack()
    stack.enter_context(contextlib.redirect_stdout(out))
    stack.enter_context(contextlib.redirect_stderr(err))
    return stack, out, err


class TestParseStepLine(unittest.TestCase):
    def test_plain_line(self):
        rec = tr.parse_step_line("INFO 2026-11-27 14:25:07 ot_train.py:894 step:1 smpl:1 ep:0 epch:0.00 loss:62.301 "
                                 "grdn:347.103 lr:1.0e-05 data_s:0.029 prep_s:0.006 updt_s:1.738 step_s:1.773 smp/s:1 "
                                 "l1_loss:0.776 kld_loss:6.152")
        self.assertEqual(rec["step"], 1)
        self.assertNotIn("step_logged", rec)
        self.assertEqual((rec["loss"], rec["grdn"], rec["lr"], rec["step_s"], rec["smp/s"]),
                         (62.301, 347.103, 1e-05, 1.773, 1.0))
        self.assertNotIn("ot_train.py", rec)                   # step: 之前的「ot_train.py:894」不算指标

    def test_k_suffix_regression(self):
        """回归：第 1000 步以后 lerobot 写「step:1K smpl:8K」。步数拿不到精确值 → None；
        样本数按后缀换算。原先把 step:1K 读成第 1 步、smpl:8K 读成 8。"""
        rec = tr.parse_step_line(f"INFO 2026-11-27 16:31:40 ot_train.py:894 step:1K smpl:8K {STEP_TAIL}")
        self.assertIsNone(rec["step"])
        self.assertEqual((rec["step_logged"], rec["smpl"]), (1000, 8000.0))
        rec = tr.parse_step_line(f"INFO 2026-11-27 16:31:41 ot_train.py:894 step:2K smpl:16K {STEP_TAIL}")
        self.assertEqual((rec["step_logged"], rec["smpl"]), (2000, 16000.0))
        rec = tr.parse_step_line(f"INFO 2026 x.py:894 step:1.5K smpl:12.3K {STEP_TAIL}")
        self.assertEqual((rec["step_logged"], rec["smpl"]), (1500, 12300.0))

    def test_non_step_lines(self):
        for line in ("INFO 2026-11-27 16:31:40 ot_train.py:936 Checkpoint policy after step 2000",
                     "Training:  10%|█         | 200/2000 [01:21<12:05,  2.48step/s]",
                     "INFO 2026-11-27 16:18:06 ot_train.py:791 cfg.steps=2000 (2000)", "",
                     "WARNING:root:No accelerated backend"):
            with self.subTest(line=line[:50]):
                self.assertIsNone(tr.parse_step_line(line))

    def test_exact_step_by_sequence(self):
        self.assertEqual(tr.exact_step({"step": 210}, 20, 10), 210)                 # 写得上精确步数：用它
        self.assertEqual([tr.exact_step({"step": None}, i, 10) for i in (99, 100, 150, 199)],
                         [1000, 1010, 1510, 2000])                                  # 第 n 条 = n × log_freq

    def test_log_freq_of(self):
        self.assertEqual(tr.log_freq_of(["lerobot-train", "--log_freq=10", "--steps=2000"]), 10)
        self.assertEqual(tr.log_freq_of(["lerobot-train"]), 200)                    # lerobot 的默认值


class TestRepair(unittest.TestCase):
    def test_repair_with_train_log(self):
        parsed = [{"step": 10}, {"step": 20}, {"step": None, "step_logged": 1000}, {"step": None, "step_logged": 2000}]
        records = [{"step": 10, "t_s": 1.0}, {"step": 20, "t_s": 2.0}, {"step": 1, "t_s": 3.0}, {"step": 2, "t_s": 4.0}]
        self.assertEqual(tr.repair_steps(records, parsed, 10), 2)                   # 只改读错的那两条
        self.assertEqual([r["step"] for r in records], [10, 20, 30, 40])
        self.assertEqual([r["t_s"] for r in records], [1.0, 2.0, 3.0, 4.0])          # 别的数不动

    def test_repair_without_train_log(self):
        records = [{"step": 10}, {"step": 20}, {"step": 1}, {"step": 2}]
        self.assertEqual(tr.repair_steps(records, [], 10), 2)
        self.assertEqual([r["step"] for r in records], [10, 20, 30, 40])

    def test_mismatched_counts_refuse(self):
        with self.assertRaises(SystemExit):
            tr.repair_steps([{"step": 1}], [{"step": 1}, {"step": 2}], 10)


class TestHelpers(unittest.TestCase):
    def test_fix_proxy(self):
        env = {"ALL_PROXY": "socks://127.0.0.1:7897/", "all_proxy": "socks5://127.0.0.1:7897", "HTTP_PROXY": "http://x:1"}
        self.assertEqual(len(tr.fix_proxy(env)), 2)
        self.assertEqual((env["ALL_PROXY"], env["all_proxy"], env["HTTP_PROXY"]),
                         ("http://127.0.0.1:7897/", "http://127.0.0.1:7897", "http://x:1"))
        env = {"ALL_PROXY": "http://127.0.0.1:7897"}
        self.assertEqual(tr.fix_proxy(env), [])                                     # 已经是 http：不动

    def test_split_extra(self):
        self.assertEqual(tr.split_extra(["a", "b", "--probe", "--", "--policy.x=1", "--steps", "5"]),
                         (["a", "b", "--probe"], ["--policy.x=1", "--steps", "5"]))
        self.assertEqual(tr.split_extra(["a", "b"]), (["a", "b"], []))

    def test_per_step_wall_and_stats(self):
        records = [{"step": 10, "t_s": 4.0}, {"step": 20, "t_s": 8.0}, {"step": 30, "t_s": 12.0}, {"step": 40, "t_s": 16.0}]
        self.assertEqual(tr.per_step_wall(records, 10), [0.4, 0.4, 0.4])           # 每条隔 10 步：间隔 ÷ 10
        self.assertAlmostEqual(tr.per_step_wall([{"step": 1, "t_s": 1.0}, {"step": 2, "t_s": 1.4}], 1)[0], 0.4)
        s = tr.stats([0.4, 0.5, 0.6, 0.7, 1.0])
        self.assertEqual((s["n"], s["p50"], s["max"]), (5, 0.6, 1.0))
        self.assertAlmostEqual(s["mean"], 0.64)
        self.assertEqual(tr.stats([]), {"n": 0, "p50": None, "p90": None, "max": None, "mean": None})

    def test_echo_filter(self):
        echo = tr.Echo()
        dump = ["INFO 2026 ot_train.py:565 {'accelerator': {'a': 1,", "                 'x': True},", " 'y': 2}",
                "INFO next line", "Training:  1%|x", "", "WARNING:foo", "'torchcodec' is installed"]
        self.assertEqual([echo(line) for line in dump], [False, False, False, True, False, False, True, True])

    @unittest.skipUnless(MOCK is not None, "仓库里没有已入库的 Mock 数据集")
    def test_dataset_info_reads_meta(self):
        info = tr.dataset_info(MOCK)
        self.assertEqual((info["episodes"], info["frames"], info["fps"]), (1, 277, 20))
        self.assertEqual(info["images"], {"wrist": (480, 848), "side": (480, 848)})
        self.assertEqual((info["state_shape"], info["action_shape"]), ((7,), (7,)))

    def test_resummarize_option_does_not_need_positionals(self):
        with tempfile.TemporaryDirectory() as tmp:
            stack, out, err = quiet()
            with stack:
                with self.assertRaises(SystemExit) as ctx:
                    tr.main(["--resummarize", tmp])
            self.assertIn("不是 train.sh 的输出目录", str(ctx.exception))
            self.assertEqual(err.getvalue(), "")                    # 原因在异常消息里，由 sys.exit 打到 stderr
        stack, out, err = quiet()
        with stack:
            self.assertEqual(tr.main([]), 2)                          # 什么都不给：用法错误
        self.assertIn("要给 <数据集目录> <输出目录>", err.getvalue())


class TestResummarize(unittest.TestCase):
    @staticmethod
    def make_dir(tmp: Path, log_freq: int = 100, n_log: int = 20) -> Path:
        """造一个旧版解析留下的训练目录（log_freq=100，20 条 = 2000 步）：前 9 条步数对，第 1000 步以后的
        「step:1K」「step:1.1K」被读成第 1 步。每步 0.4 s，所以旧版算出来每「步」40 s。"""
        out = tmp / "run"
        out.mkdir()
        records, lines = [], []
        for i in range(n_log):
            step = (i + 1) * log_freq
            loss = round(10.0 - i * 0.4, 3)
            if step < 1000:
                text = f"step:{step} smpl:{step * 8}"
                wrong_step = step
            else:
                shown = f"{step / 1000:g}K"                            # 1K、1.1K、…、2K
                text = f"step:{shown} smpl:{step * 8 // 1000}K"
                wrong_step = int(re.match(r"\d+", shown).group())     # 旧解析只认数字：1K → 1，1.1K → 1，2K → 2
            records.append({"step": wrong_step, "loss": loss, "step_s": 0.4, "t_s": round(12.0 + step * 0.4, 3)})
            lines.append(f"INFO 2026 x.py:894 {text} loss:{loss} step_s:0.4")
        (out / "train.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        (out / "train_summary.json").write_text(json.dumps({
            "dataset": {"episodes": 1, "frames": 277, "fps": 20}, "dataset_root": str(tmp / "ds"),
            "output_dir": str(out), "lerobot_output_dir": str(out / "lerobot-train"), "command": ["lerobot-train", "x"],
            "probe": False, "steps_planned": n_log * log_freq, "log_freq": log_freq, "rc": 0, "wall_s": 800.0,
            "gpu_peak_mib_nvidia_smi": 5000, "gpu_samples": 10}), encoding="utf-8")
        return out

    def check(self, out: Path) -> dict:
        rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["step"] for r in rows], list(range(100, 2001, 100)))       # 100, 200, …, 2000
        self.assertAlmostEqual(rows[-1]["t_s"], 812.0, places=2)                        # 到达时刻不动
        s = json.loads((out / "train_summary.json").read_text(encoding="utf-8"))
        self.assertEqual((s["last_step_logged"], s["steps_logged"], s["log_freq"]), (2000, 20, 100))
        self.assertAlmostEqual(s["step_wall_s"]["p50"], 0.4, places=3)                  # 原先算出来是每步 40 s
        self.assertEqual(s["resummarized"]["fixed_steps"], 11)
        return s

    def test_resummarize_with_train_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_dir(Path(tmp))
            stack, _, _ = quiet()
            with stack:
                self.assertEqual(tr.resummarize(out), 0)
            self.check(out)
            if MPL:
                self.assertTrue((out / "train_curve.png").is_file())

    def test_resummarize_without_train_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_dir(Path(tmp))
            (out / "train.log").unlink()
            stack, _, _ = quiet()
            with stack:
                self.assertEqual(tr.resummarize(out), 0)
            self.check(out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
