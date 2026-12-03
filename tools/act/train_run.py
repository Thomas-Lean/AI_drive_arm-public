#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_run — tools/act/train.sh 的主体：包一层 lerobot-train。

    bash tools/act/train.sh <数据集目录> <输出目录> [--steps N] [--batch B] [--probe] [--workers N]
                            [--log-freq N] [--seed N] [--额外参数 …] [-- 任何 lerobot-train 的参数]

超参一律用 LeRobot 默认（policy=act：chunk_size 100、n_action_steps 100、resnet18、dim_model 512……），
这里只管：开头打印 GPU / 版本 / 数据集规模；绕开 ALL_PROXY=socks:// 的坑；--probe 只训 200 步、打印每步耗时和
显存峰值；训练完把曲线存成 png。输出目录（必须还不存在，不覆盖、不自动续训）里会有：
    train.log          lerobot-train 的全部输出            metrics.jsonl   每条日志行的指标（含到达时刻）
    train_curve.png    损失 / 梯度 / 学习率 / 每步耗时        train_summary.json  汇总（--probe 的估时也在这里）
    lerobot-train/     lerobot-train 自己的输出目录（它要求目录不存在，所以放子目录里）：
        checkpoints/<步数>/pretrained_model/   模型；checkpoints/last 指向最新的一个。拷这一层给上位机推理用
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE.parent / "recorder") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "recorder"))

from lerobot_writer import ACTION_KEY, STATE_KEY, repo_id_for  # noqa: E402  （先导入它：设离线模式）

PROBE_STEPS = 200                 # --probe 训这么多步
WARMUP_STEPS = 10                 # 估每步耗时时去掉开头这么多步（CUDA 预热、数据加载器刚起）
DEFAULT_LOG_FREQ = 200            # lerobot-train 不给 --log_freq 时的默认值（每 200 步一条步日志）
# lerobot 把大数写成带后缀的：第 1000–1999 步的日志里步数都是「step:1K」，样本数是「smpl:8K」。
STEP_RE = re.compile(r"step:(\d+(?:\.\d+)?)([KMG])?(?![\w.])", re.I)
TOKEN_RE = re.compile(r"([\w/.\-]+):(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)([KMG])?(?![\w.])", re.I)
SUFFIX = {"": 1, "K": 1e3, "M": 1e6, "G": 1e9}
# 图里的字用英文：matplotlib 自带的字体没有中文字形（标题、轴标签写成中文会变成方框）
CURVE_KEYS = (("loss", "total loss"), ("l1_loss", "L1 loss"), ("kld_loss", "KL loss"), ("grdn", "grad norm"),
              ("lr", "learning rate"), ("step_s", "step time (s)"))


def parse_step_line(line: str):
    """lerobot-train 的步日志 → {"step": 12, "loss": …, "grdn": …, …}；不是步日志返回 None。
    行形如「INFO 2026-11-27 14:25:07 ot_train.py:894 step:1 smpl:1 ep:0 epch:0.00 loss:62.301 grdn:347.103 lr:1.0e-05
    data_s:0.029 prep_s:0.006 updt_s:1.738 step_s:1.773 smp/s:1 l1_loss:0.776 kld_loss:6.152」：只认 step: 之后的数字项，
    带 K / M / G 后缀的按后缀换算。
    步数本身带了后缀时（第 1000 步以后，「step:1K」「step:2K」）日志里拿不到真实步数：这时 "step" 是 None，
    "step_logged" 记日志上那个近似值，真实步数由 exact_step() 按这是第几条步日志补上。"""
    m = STEP_RE.search(line)
    if not m:
        return None
    out = {}
    if m.group(2):
        out["step"], out["step_logged"] = None, int(float(m.group(1)) * SUFFIX[m.group(2).upper()])
    else:
        out["step"] = int(m.group(1))
    for key, value, suffix in TOKEN_RE.findall(line[m.end():]):
        try:
            out[key] = float(value) * SUFFIX[suffix.upper()]
        except ValueError:
            pass
    return out


def exact_step(rec: dict, n_before: int, log_freq: int) -> int:
    """这条步日志是第几步。日志上写的是精确步数就用它；写了「1K」这种就按第几条算：第 n 条 = n × log_freq
    （lerobot 每隔 log_freq 步记一条，我们按顺序一条不落地读）。"""
    return rec["step"] if rec.get("step") is not None else (n_before + 1) * log_freq


def log_freq_of(cmd: list) -> int:
    """命令行里的 --log_freq；没给就是 lerobot 的默认值。"""
    for arg in cmd:
        if arg.startswith("--log_freq="):
            return int(arg.split("=", 1)[1])
    return DEFAULT_LOG_FREQ


def nvidia_smi(query: str) -> list:
    """nvidia-smi --query-<query> --format=csv,noheader,nounits → [[列, …], …]；没有 nvidia-smi 或查询失败 → []。"""
    try:
        r = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if r.returncode != 0:
        return []
    return [[c.strip() for c in line.split(",")] for line in r.stdout.strip().splitlines() if line.strip()]


def fix_proxy(env: dict) -> list:
    """ALL_PROXY / all_proxy 是 socks:// 时改成 http://（同一个端口：Clash 的 mixed 端口两种协议都收）。
    LeRobot 依赖的 httpx 不认 socks://。只改这次训练子进程的环境，不动 shell 配置。"""
    notes = []
    for name in ("ALL_PROXY", "all_proxy"):
        value = env.get(name, "")
        if value.lower().startswith("socks://") or value.lower().startswith("socks5://"):
            fixed = re.sub(r"^socks5?://", "http://", value, flags=re.I)
            env[name] = fixed
            notes.append(f"{name}={value} → {fixed}")
    return notes


def dataset_info(root: Path) -> dict:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise SystemExit(f"{root} 不是 LeRobot 数据集目录（没有 meta/info.json）")
    meta = json.loads(info_path.read_text(encoding="utf-8"))
    episodes, frames, fps = meta.get("total_episodes", 0), meta.get("total_frames", 0), meta.get("fps", 0)
    if episodes == 0 or frames == 0:
        raise SystemExit(f"{root} 的训练集里一条都没有（作废的条目在 {root / 'rejected'}）")
    out = {"root": root, "episodes": episodes, "frames": frames, "fps": fps, "duration_s": frames / fps if fps else 0.0,
           "images": {k[len("observation.images."):]: tuple(v["shape"][1:]) for k, v in meta["features"].items()
                      if k.startswith("observation.images.")},
           "state_shape": tuple(meta["features"].get(STATE_KEY, {}).get("shape", ())),
           "action_shape": tuple(meta["features"].get(ACTION_KEY, {}).get("shape", ())),
           "lengths": []}
    try:
        import pyarrow.parquet as pq
        lengths = []
        for chunk in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
            lengths += [int(v) for v in pq.read_table(chunk, columns=["length"])["length"].to_pylist()]
        out["lengths"] = sorted(lengths)
    except Exception as e:                                   # 列名变了 / 没有 pyarrow：只是少一行统计
        out["lengths_error"] = f"{type(e).__name__}: {e}"
    return out


def gpu_lines() -> list:
    lines = []
    for name, total, used, driver in nvidia_smi("gpu=name,memory.total,memory.used,driver_version"):
        lines.append(f"GPU：{name}，显存 {int(total) / 1024:.1f} GiB（已用 {int(used) / 1024:.1f} GiB），驱动 {driver}")
    try:
        import torch
        ok = torch.cuda.is_available()
        lines.append(f"torch.cuda.is_available()：{ok}"
                     + (f" → {torch.cuda.get_device_name(0)}" if ok else "（训练走 CPU，会很慢）"))
        lines.append(f"Python {'.'.join(map(str, sys.version_info[:3]))} | torch {torch.__version__}"
                     + (f" | CUDA {torch.version.cuda}" if torch.version.cuda else ""))
        import lerobot
        lines.append(f"lerobot {lerobot.__version__}")
    except ImportError as e:
        lines.append(f"导入 torch / lerobot 失败：{e}（要先激活训练环境：source ~/venvs/lerobot/bin/activate）")
    return lines


class GpuMemSampler(threading.Thread):
    """每 interval 秒问一次 nvidia-smi：这个训练进程占了多少显存，记峰值（驱动看到的数，含 CUDA 上下文）。"""

    def __init__(self, pid: int, interval_s: float):
        super().__init__(daemon=True)
        self.pid, self.interval_s, self.peak_mib, self.samples = str(pid), interval_s, 0, 0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            for row in nvidia_smi("compute-apps=pid,used_memory"):
                if row and row[0] == self.pid and len(row) > 1 and row[1].isdigit():
                    self.peak_mib = max(self.peak_mib, int(row[1]))
            self.samples += 1
            self._halt.wait(self.interval_s)

    def stop(self):
        self._halt.set()
        self.join(timeout=15)


class Echo:
    """决定 lerobot-train 的哪些行回显到终端（train.log 里全都有）：进度条和开头那一大段配置转储不回显。"""

    def __init__(self):
        self.in_dump = False

    def __call__(self, line: str) -> bool:
        if self.in_dump:
            if line.rstrip().endswith("}"):
                self.in_dump = False
            return False
        if line.startswith(("Training:", "Eval:", "Outputs:")) or not line.strip():
            return False
        if ".py:" in line and " {" in line:              # 「INFO … ot_train.py:565 {'accelerator': …」开头的多行转储
            self.in_dump = not line.rstrip().endswith("}")
            return False
        return True


def percentile(values, q) -> float:
    if not values:
        return float("nan")
    arr = sorted(values)
    pos = min(len(arr) - 1, max(0, int(round(q / 100.0 * (len(arr) - 1)))))
    return arr[pos]


def stats(values) -> dict:
    if not values:
        return {"n": 0, "p50": None, "p90": None, "max": None, "mean": None}
    return {"n": len(values), "p50": percentile(values, 50), "p90": percentile(values, 90),
            "max": max(values), "mean": sum(values) / len(values)}


def run_training(cmd, out: Path, env: dict, sampler_interval: float) -> dict:
    """起 lerobot-train，把输出逐行写进 train.log；步日志的指标和到达时刻写进 metrics.jsonl。"""
    records, lines = [], 0
    sampler = None
    echo = Echo()
    log_freq = log_freq_of(cmd)
    t0 = time.monotonic()
    with (out / "train.log").open("w", encoding="utf-8", buffering=1) as log, \
            (out / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as metrics:   # 行缓冲：边训边能 tail -f
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                bufsize=1, env=env)
        sampler = GpuMemSampler(proc.pid, sampler_interval)
        sampler.start()
        interrupted = False
        try:
            for line in proc.stdout:                       # 通用换行：tqdm 的 \r 也当换行
                lines += 1
                now = time.monotonic() - t0
                log.write(line if line.endswith("\n") else line + "\n")
                rec = parse_step_line(line)
                if rec is not None:
                    rec["step"] = exact_step(rec, len(records), log_freq)
                    rec["t_s"] = round(now, 4)
                    records.append(rec)
                    metrics.write(json.dumps(rec) + "\n")
                if echo(line):
                    sys.stdout.write(line)
                    sys.stdout.flush()
            rc = proc.wait()
        except KeyboardInterrupt:                          # 终端里的 Ctrl-C 也送到了子进程；这里兜底，别留孤儿
            interrupted = True
            proc.terminate()
            try:
                rc = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
        log.flush()
    sampler.stop()
    return {"rc": rc, "records": records, "lines": lines, "wall_s": time.monotonic() - t0, "interrupted": interrupted,
            "gpu_peak_mib": sampler.peak_mib, "gpu_samples": sampler.samples}


def per_step_wall(records: list, log_freq: int) -> list:
    """每步墙钟耗时（秒）：相邻两条步日志的到达时刻之差 ÷ 中间的步数。"""
    out = []
    for a, b in zip(records, records[1:]):
        n = max(1, b["step"] - a["step"])
        out.append((b["t_s"] - a["t_s"]) / n)
    return out


def summarize(run: dict, info: dict, args, out: Path, steps_planned: int, log_freq: int) -> dict:
    recs = run["records"]
    wall = per_step_wall(recs, log_freq)
    steady = wall[WARMUP_STEPS:] if len(wall) > WARMUP_STEPS else wall     # 去掉热身
    keys = ("step_s", "data_s", "prep_s", "updt_s")
    by_key = {k: [r[k] for r in recs if k in r] for k in keys}
    gpu_keys = sorted({k for r in recs for k in r if "gpu" in k.lower() or "mem" in k.lower()})
    s = {"dataset": {k: v for k, v in info.items() if k != "root"}, "dataset_root": str(info["root"]),
         "output_dir": str(out), "lerobot_output_dir": str(out / "lerobot-train"),
         "checkpoint": str(out / "lerobot-train" / "checkpoints" / "last" / "pretrained_model"),
         "command": args.command, "probe": args.probe, "steps_planned": steps_planned,
         "log_freq": log_freq, "rc": run["rc"], "interrupted": run["interrupted"], "steps_logged": len(recs),
         "last_step_logged": recs[-1]["step"] if recs else None,
         "wall_s": round(run["wall_s"], 1),
         "first_step_at_s": round(recs[0]["t_s"], 1) if recs else None,     # 这之前是建数据集 / 建模型
         "step_wall_s": stats(steady), "step_wall_s_all": stats(wall),
         "lerobot": {k: stats(v) for k, v in by_key.items()},
         "gpu_peak_mib_nvidia_smi": run["gpu_peak_mib"] or None, "gpu_samples": run["gpu_samples"],
         "gpu_mem_from_log_gb": {k: max(r[k] for r in recs if k in r) for k in gpu_keys},
         "loss": {"first": recs[0].get("loss"), "last": recs[-1].get("loss")} if recs else {}}
    mean = s["step_wall_s"]["mean"] or (s["lerobot"]["step_s"]["mean"])
    if mean:
        s["estimate"] = {"mean_step_s": round(mean, 4),
                         "hours": {f"{n}_steps": round(mean * n / 3600.0, 2) for n in (20000, 50000, 100000)}}
    (out / "train_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return s


def repair_steps(records: list, parsed: list, log_freq: int) -> int:
    """把 metrics.jsonl 里的步数补正，返回改了几条。parsed 是用现在的解析从 train.log 重新读出来的那几行
    （数量要和 records 对得上）；没有 train.log 就给 []，这时只按「第几条 × log_freq」把对不上的改过来。"""
    if parsed and len(parsed) != len(records):
        raise SystemExit(f"train.log 里数出 {len(parsed)} 条步日志，metrics.jsonl 里是 {len(records)} 条，对不上，不重算")
    n_fixed = 0
    for i, rec in enumerate(records):
        want = exact_step(parsed[i], i, log_freq) if parsed else (i + 1) * log_freq
        if rec.get("step") != want:
            rec["step"] = want
            n_fixed += 1
    return n_fixed


def resummarize(out: Path) -> int:
    """不重训，用现在的解析重算一个已有训练目录的 metrics.jsonl / train_summary.json / train_curve.png。
    旧版把第 1000 步以后的「step:1K」读成了第 1 步，估时和曲线横轴都不对；这里按「第几条步日志 ×
    log_freq」把步数补回来（train.log 还在的话以它为准），其余数（到达时刻、损失……）不变。"""
    out = out.expanduser().resolve()
    summary_path = out / "train_summary.json"
    if not summary_path.is_file() or not (out / "metrics.jsonl").is_file():
        raise SystemExit(f"{out} 里没有 train_summary.json / metrics.jsonl，不是 train.sh 的输出目录")
    old = json.loads(summary_path.read_text(encoding="utf-8"))
    log_freq = int(old["log_freq"])
    with (out / "metrics.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    parsed = []
    if (out / "train.log").is_file():
        with (out / "train.log").open(encoding="utf-8", errors="replace") as f:
            parsed = [rec for rec in (parse_step_line(line) for line in f) if rec is not None]
    n_fixed = repair_steps(records, parsed, log_freq)
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    info = dict(old["dataset"])
    info["root"] = old["dataset_root"]
    run = {"rc": old["rc"], "interrupted": old.get("interrupted", False), "records": records, "wall_s": old["wall_s"],
           "gpu_peak_mib": old.get("gpu_peak_mib_nvidia_smi") or 0, "gpu_samples": old.get("gpu_samples", 0)}
    fake = argparse.Namespace(command=old["command"], probe=old["probe"])
    s = summarize(run, info, fake, out, old["steps_planned"], log_freq)
    s["resummarized"] = {"fixed_steps": n_fixed, "note": "步数按「第几条步日志 × log_freq」补正；旧版把 step:1K 读成第 1 步"}
    summary_path.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    curve = plot(records, out, f"{Path(old['dataset_root']).name} -> {out.name}" + (" (--probe)" if old["probe"] else ""))
    print(f"重算 {out}：{len(records)} 条步日志，补正了 {n_fixed} 条的步数")
    print_report(s, run, info, curve)
    return 0


def plot(records: list, out: Path, title: str) -> Path | None:
    if not records:
        print("没有步日志可画（训练没跑出一步，或 --log-freq 比步数还大）", file=sys.stderr)
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("没装 matplotlib，跳过曲线（pip install matplotlib）", file=sys.stderr)
        return None
    steps = [r["step"] for r in records]
    panels = [(key, label) for key, label in CURVE_KEYS if any(key in r for r in records)]
    gpu = [k for k in records[-1] if "gpu" in k.lower() or "mem" in k.lower()]
    panels += [(k, f"{k} (from lerobot log)") for k in gpu[:2]]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.6 * len(panels)), sharex=True, constrained_layout=True)
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (key, label) in zip(axes, panels):
        xs = [r["step"] for r in records if key in r]
        ys = [r[key] for r in records if key in r]
        ax.plot(xs, ys, linewidth=1.0)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("step")
    axes[0].set_xlim(0, max(steps) * 1.02 if steps else 1)
    fig.suptitle(title, fontsize=10)
    path = out / "train_curve.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def print_report(s: dict, run: dict, info: dict, curve) -> None:
    print("\n== 训练结果 ==")
    print(f"lerobot-train 退出码 {s['rc']}" + ("（被 Ctrl-C 中断）" if s["interrupted"] else "") + f"；总用时 {s['wall_s']:.0f} s"
          + (f"（第一条步日志出现在第 {s['first_step_at_s']} s，之前是建数据集 / 建模型）" if s["first_step_at_s"] is not None else ""))
    print(f"步日志 {s['steps_logged']} 条，最后一条是第 {s['last_step_logged']} 步；"
          f"损失 {s['loss'].get('first')} → {s['loss'].get('last')}")
    if s["steps_logged"] > 1:
        w, lr = s["step_wall_s"], s["lerobot"]
        skipped = (s["step_wall_s_all"]["n"] - w["n"]) * s["log_freq"]     # 去掉的是前 10 条日志，每条隔 log_freq 步
        print(f"每步墙钟耗时（{f'去掉前 {skipped} 步' if skipped else '步数少，没去热身'}）：p50 {w['p50']:.3f} s，"
              f"p90 {w['p90']:.3f} s，最大 {w['max']:.3f} s，平均 {w['mean']:.3f} s → {1.0 / w['mean']:.2f} 步/秒")
        parts = "，".join(f"{k} p50 {lr[k]['p50']:.3f} s" for k in ("step_s", "data_s", "updt_s") if lr[k]["n"])
        if parts:
            print(f"LeRobot 自己量的（p50）：{parts}")
        if s.get("estimate"):
            est = s["estimate"]
            print(f"按平均每步 {est['mean_step_s']:.3f} s 估：" + "；".join(f"{k.replace('_steps', ' 步')} {v:.1f} h"
                                                                   for k, v in est["hours"].items()))
    peak = s["gpu_peak_mib_nvidia_smi"]
    print("显存峰值：" + (f"nvidia-smi 看到训练进程 {peak} MiB（{peak / 1024:.2f} GiB，含 CUDA 上下文；采样 {s['gpu_samples']} 次）"
                        if peak else "nvidia-smi 没看到训练进程占显存（训练走 CPU，或采样失败）")
          + (f"；lerobot 日志 {s['gpu_mem_from_log_gb']} GB" if s["gpu_mem_from_log_gb"] else ""))
    if curve is not None:
        print(f"训练曲线 → {curve}")
    if s["rc"] == 0 and (Path(s["lerobot_output_dir"]) / "checkpoints" / "last").exists():
        print(f"模型 → {s['checkpoint']}（拷这一层给 上位机：run_policy.py <这一层>）")


def print_probe_steps(records: list, log_freq: int) -> None:
    """--probe：每一步的耗时都打出来（墙钟；6 个一行）。"""
    wall = per_step_wall(records, log_freq)
    if not wall:
        return
    print("\n== 每步耗时（秒，墙钟；按步日志到达时刻算）==")
    row = []
    for i, dt in enumerate(wall):
        row.append(f"{records[i + 1]['step']:>4}:{dt:6.3f}")
        if len(row) == 6:
            print("  ".join(row))
            row = []
    if row:
        print("  ".join(row))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, nargs="?", default=None, help="数据集目录（录制器的输出，含 meta/info.json）")
    ap.add_argument("output", type=Path, nargs="?", default=None,
                    help="输出目录（必须还不存在）；--probe 时实际写到 <它>-probe-<月日-时分秒>/")
    ap.add_argument("--steps", type=int, default=None, help="训练步数（默认 LeRobot 的 100000；--probe 默认 200）")
    ap.add_argument("--batch", type=int, default=None, help="batch size（默认 LeRobot 的 8）")
    ap.add_argument("--probe", action="store_true", help=f"只训 {PROBE_STEPS} 步，打印每步耗时和显存峰值，用来估总时长")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader 进程数（默认 LeRobot 的 4；CPU 上用 0）")
    ap.add_argument("--log-freq", type=int, default=None,
                    help="每几步打一条步日志（默认 LeRobot 的 200；--probe 默认 1）。曲线和估时都从步日志来")
    ap.add_argument("--seed", type=int, default=None, help="随机种子（默认 LeRobot 的 1000）")
    ap.add_argument("--sampler-interval", type=float, default=None,
                    help="nvidia-smi 显存采样间隔秒（默认 --probe 0.25，否则 2）")
    ap.add_argument("--resummarize", type=Path, default=None, metavar="输出目录",
                    help="不重训：用现在的解析重算这个训练输出目录的 metrics.jsonl / 汇总 / 曲线")
    return ap.parse_args(argv)


def split_extra(argv: list) -> tuple:
    """第一个 `--` 之前是本脚本的参数，之后原样交给 lerobot-train（自己切：argparse 把两者混在一起认不清）。"""
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    head, extra = split_extra(argv)
    args = parse_args(head)
    args.extra = extra
    if args.resummarize is not None:
        return resummarize(args.resummarize)
    if args.dataset is None or args.output is None:
        print("要给 <数据集目录> <输出目录>（或用 --resummarize <输出目录>）", file=sys.stderr)
        return 2
    ds = Path(args.dataset).expanduser().resolve()
    try:
        info = dataset_info(ds)
    except (OSError, ValueError) as e:
        print(f"读不了数据集：{e}", file=sys.stderr)
        return 2
    entry = Path(sys.executable).with_name("lerobot-train")
    if not entry.exists():
        print(f"这个环境里没有 lerobot-train 命令（{entry}）：先激活训练环境（source ~/venvs/lerobot/bin/activate）",
              file=sys.stderr)
        return 2
    out = Path(args.output).expanduser().resolve()
    if args.probe:
        out = out.with_name(f"{out.name}-probe-{time.strftime('%m%d-%H%M%S')}")
    if out.exists():
        print(f"输出目录 {out} 已经存在：lerobot-train 不覆盖已有目录。换个名字，或确认不要了先删掉它",
              file=sys.stderr)
        return 2
    steps = args.steps if args.steps is not None else (PROBE_STEPS if args.probe else None)
    log_freq = args.log_freq if args.log_freq is not None else (1 if args.probe else None)
    if steps is not None and steps < 1 or (log_freq is not None and log_freq < 1):
        print("--steps 和 --log-freq 都要 ≥ 1", file=sys.stderr)
        return 2

    print("== 环境 ==")
    for line in gpu_lines():
        print("  " + line)
    print("== 数据集 ==")
    lengths = info["lengths"]
    length_text = (f"；每条 {lengths[0] / info['fps']:.1f}–{lengths[-1] / info['fps']:.1f} s（中位 "
                   f"{lengths[len(lengths) // 2] / info['fps']:.1f} s）" if lengths and info["fps"] else "")
    print(f"  {info['root']}：{info['episodes']} 条，{info['frames']} 帧，fps {info['fps']}，"
          f"共 {info['duration_s']:.0f} s{length_text}")
    print("  画面：" + "、".join(f"{name} {w}×{h}" for name, (h, w) in info["images"].items())
          + f"（宽×高）；{STATE_KEY} {list(info['state_shape'])}；{ACTION_KEY} {list(info['action_shape'])}")
    if len(info["images"]) < 2:
        print("  注意：数据集里不足两路相机", file=sys.stderr)

    # repo_id 只是本地数据集的标签（不上 Hub）。目录就叫 dataset 时（Mock 链路录的）用上一层的名字，好看些
    repo_id = repo_id_for(ds if ds.name != "dataset" else ds.parent)
    cmd = [str(entry), f"--dataset.repo_id={repo_id}", f"--dataset.root={ds}",
           "--policy.type=act", "--policy.push_to_hub=false",      # 默认是开着的：不关会要 repo_id 往 Hub 推
           f"--output_dir={out / 'lerobot-train'}", f"--job_name={out.name}"]
    for flag, value in (("--steps", steps), ("--batch_size", args.batch), ("--num_workers", args.workers),
                        ("--log_freq", log_freq), ("--seed", args.seed)):
        if value is not None:
            cmd.append(f"{flag}={value}")
    cmd += list(args.extra)
    args.command = cmd

    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("HF_DATASETS_OFFLINE", "1")
    notes = fix_proxy(env)
    print("== 代理 ==")
    print("  " + ("；".join(notes) + "（只改这次训练的环境）" if notes else "ALL_PROXY 不用动"))
    print("== 命令 ==")
    print("  " + " ".join(cmd))
    print(f"输出目录：{out}\n", flush=True)

    out.mkdir(parents=True)                    # 前面查过它不存在：这里建出来放日志；模型在它下面的 lerobot-train/
    interval = args.sampler_interval if args.sampler_interval is not None else (0.25 if args.probe else 2.0)
    run = run_training(cmd, out, env, interval)
    s = summarize(run, info, args, out, steps or 100000, log_freq or 200)
    curve = plot(run["records"], out, f"{ds.name} -> {out.name}" + (" (--probe)" if args.probe else ""))
    print_report(s, run, info, curve)
    if args.probe:
        print_probe_steps(run["records"], log_freq or 1)
    print(f"汇总 → {out / 'train_summary.json'}")
    if run["interrupted"]:
        return 130
    return 0 if run["rc"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
