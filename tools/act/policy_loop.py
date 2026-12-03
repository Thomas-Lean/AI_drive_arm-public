# -*- coding: utf-8 -*-
"""policy_loop — run_policy.py 的主循环、两道闸和准备位检查。

只依赖 numpy：不导入 d1t_sdk、torch、LeRobot，所以离线测试（test_policy_loop.py）用假臂、假相机、
假策略就能把整条链跑一遍。真臂、真相机、真策略在 run_policy.py 里接上。

主循环（run_loop）的节拍和 replay.py 回放一模一样：
    wait_frame()（跟 ArmState 帧，20 Hz）→ sample() 取实测角 → 取两路最新画面 → 策略给命令 →
    过两道闸 → stream_joints() 发出去 → 记一行日志。
动作的时间含义：数据集 action[j] = 看到第 j 帧之后发出的命令 = q_target[j+2]。这里看到第 j 帧算出
命令、当拍发出去，SDK 下一帧把它送出、控制器再下一拍执行——和录制时同一条延迟链，所以不加偏移。

两道闸都在「发出去之前」拦，拦下就 stream_stop（臂 HOLD 在上一条命令上），越界的那条不发：
  跳变闸    任一关节这一拍的命令和上一拍相比变化超过 max_step_deg 就停；
  软限位闸  任一关节命令超出 [示范最小值 − margin, 示范最大值 + margin]（再夹进关节硬限位）就停。
阈值怎么定见 README「两道闸」；基准数用 data_stats.py 从数据集里算。
"""
from __future__ import annotations

import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
ARM_MODEL_PATH = REPO_ROOT / "sdk" / "arm_model" / "d1t.json"   # 臂参数的唯一来源（同 d1t_sdk）

BEAT_S = 0.05                                   # 控制器周期 20 Hz
JOINTS = [f"J{i}" for i in range(7)]
GRIPPER = 6                                     # J6 = 夹爪（舵机角）
READY_Q_DEG = (0.0, -40.0, 60.0, 0.0, 30.0, 0.0)   # 准备位 = 遥操作起步位（数据定义 #6；同 pico_teleop/goto.py）
READY_TOL_DEG = 5.0                             # 起步时 J0–J5 离准备位、J6 离全开各不超过这么多
DEFAULT_MAX_STEP_DEG = 10.0                     # 跳变闸：示范里单拍最大变化 5.00°（控制器限速钳位）的 2 倍
DEFAULT_SOFT_MARGIN_DEG = 10.0                  # 软限位：示范范围各外扩这么多
DEFAULT_LIMIT_TOL_DEG = 3.0                     # 软限位 = 硬限位的那一侧，命令最多允许超这么多，夹回硬限位
DEFAULT_HOLD_S = 2.0                            # 命令保持不动多久算一条结束（示范的结束标准：保持 2 s）
DEFAULT_HOLD_DEG = 0.5                          # 「不动」= 窗口内每个关节命令的极差小于这个
DEFAULT_MIN_S = 3.0                             # 开跑不满这么久不判保持
DEFAULT_MAX_INFER_MS = 150.0                    # 单次推理超过这么久就停：这期间臂按上一条命令盲走了 3 拍
BEAT_MS = BEAT_S * 1000.0                       # 一拍 50 ms
GAP_MS = 1.5 * BEAT_MS                          # 相邻两拍间隔超过它 = 中间漏了拍（同 recorder.GAP_NS 的口径）

# 控制器状态（ArmState_.ctrl_state），同 d1t_sdk._common（上位机上有测试核对两处一致）。
CTRL_INIT, CTRL_IDLE, CTRL_STREAMING, CTRL_HOLD, CTRL_RELEASED, CTRL_ESTOP, CTRL_FAULT = range(7)
CTRL_NAMES = {0: "INIT", 1: "IDLE", 2: "STREAMING", 3: "HOLD", 4: "RELEASED", 5: "ESTOP", 6: "FAULT"}
STOP_STATES = (CTRL_ESTOP, CTRL_FAULT)          # 控制器自己停了：不再发命令，也不必 stream_stop

REASON_TEXT = {
    "max_s": "到 --max-s", "hold": "命令保持不动达到 --hold-s（示范的结束标准）",
    "jump": "跳变闸拦下：单拍命令变化超过上限", "limit": "软限位闸拦下：命令超出软限位",
    "nan": "策略输出的命令不是 7 个有限数字", "slow": "推理超时",
    "ctrl": "控制器 ESTOP / FAULT", "error": "出错", "interrupt": "Ctrl-C",
}
NORMAL_END = ("max_s", "hold")                  # 算正常结束的两种


def fmt7(v) -> str:
    return "[" + " ".join(f"{float(x):6.2f}" if x is not None and np.isfinite(x) else "  nan " for x in v) + "]"


# ---- 臂参数（读 d1t.json；换臂改 JSON，不改这里）----
def load_arm_model(path=ARM_MODEL_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def hard_limits(path=ARM_MODEL_PATH) -> list:
    """7 个关节的硬限位 [(lo, hi), …]，度：J0–J5 是 URDF 角（舵机限位乘方向标定，同 d1t_sdk 的 urdf_limits()），
    J6 是舵机角。数值读 sdk/arm_model/d1t.json（和控制器 config.hpp 一致）。"""
    model = load_arm_model(path)
    signs = model["calib"]["sign"]
    out = []
    for i, (lo, hi) in enumerate(model["servo_limits_deg"]):
        if i < 6 and signs[i] < 0:
            lo, hi = -hi, -lo
        out.append((float(min(lo, hi)), float(max(lo, hi))))
    return out


def grip_open_deg(path=ARM_MODEL_PATH) -> float:
    """夹爪全开时的 J6 舵机角：标定表里开口最大（70 mm）的那一档 = 64.2°（同 d1t_sdk 的 gripper_mm_to_deg(70)）。"""
    table = load_arm_model(path)["gripper_table_deg_mm"]
    return float(max(table, key=lambda row: row[1])[0])


# ---- 两道闸 ----
class RunStopped(Exception):
    """主循环判定要停。reason 见 REASON_TEXT。"""

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or REASON_TEXT.get(reason, reason))
        self.reason = reason


class GateTrip(RunStopped):
    """闸拦下了。reason ∈ {"jump", "limit", "nan", "slow"}；offenders = [(关节名, 说明)]。"""

    def __init__(self, reason: str, message: str, offenders=()):
        super().__init__(reason, message)
        self.offenders = list(offenders)


def soft_limits_from_range(action_lo, action_hi, margin_deg=DEFAULT_SOFT_MARGIN_DEG) -> list:
    """示范里命令角的取值范围（checkpoint 统计量里的 action.min / action.max）各外扩 margin_deg，再夹进硬限位。
    范围缺失或有 NaN 的关节退回硬限位。"""
    out = []
    for i, (hlo, hhi) in enumerate(hard_limits()):
        lo, hi = float(action_lo[i]), float(action_hi[i])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            out.append((hlo, hhi))
            continue
        out.append((max(hlo, lo - margin_deg), min(hhi, hi + margin_deg)))
    return out


class SafetyGates:
    """两道闸。soft_limits 缺省 = 硬限位（没有示范范围可用时的退路）。"""

    def __init__(self, max_step_deg=DEFAULT_MAX_STEP_DEG, soft_limits=None, limit_tol_deg=DEFAULT_LIMIT_TOL_DEG):
        self.max_step_deg = float(max_step_deg)
        if not (self.max_step_deg > 0):
            raise ValueError(f"--max-step-deg 要大于 0，收到 {max_step_deg}")
        self.limit_tol_deg = float(limit_tol_deg)
        if not (self.limit_tol_deg >= 0):
            raise ValueError(f"--limit-tol 要 ≥ 0，收到 {limit_tol_deg}")
        self.hard_limits = hard_limits()
        self.soft_limits = [(float(lo), float(hi)) for lo, hi in (soft_limits or self.hard_limits)]
        if len(self.soft_limits) != 7:
            raise ValueError("软限位要 7 个关节各一组 (lo, hi)")
        for i, ((lo, hi), (hlo, hhi)) in enumerate(zip(self.soft_limits, self.hard_limits)):
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"J{i} 的软限位 ({lo}, {hi}) 不合法")
            if lo < hlo - 1e-6 or hi > hhi + 1e-6:
                raise ValueError(f"J{i} 的软限位 ({lo}, {hi}) 超出硬限位 [{hlo}, {hhi}]")

    def describe(self) -> str:
        return (f"跳变闸：单拍命令变化 > {self.max_step_deg:g}° 就停\n"
                + "软限位闸：" + " ".join(f"J{i}[{lo:g},{hi:g}]" for i, (lo, hi) in enumerate(self.soft_limits))
                + f"；超了就停，除非是落在硬限位上的那一侧：夹爪全开侧一律夹回，其它超 {self.limit_tol_deg:g}° 以内夹回")

    def check(self, prev_cmd, cmd) -> np.ndarray:
        """发出去之前检查 cmd（7 维，度），返回真正要发出去的命令。prev_cmd = 上一拍发出的命令。
        有问题抛 GateTrip。命令超出软限位时：
        - 夹爪 J6 的全开侧落在硬限位上 → 一律夹回（「比全开更开」机构上做不到，没有危险）；
        - 其它落在硬限位上的那一侧（示范范围贴着限位的 J3 / J4 / J5）→ 超过不到 limit_tol_deg 的夹回：回归输出在
          边界上有一点噪声是正常的，机构本来就到不了更外面；超了说明模型跑飞了，拦；
        - 软限位在硬限位里面的（比示范范围再出去 10° 的那种）→ 超了就拦。"""
        prev = np.asarray(prev_cmd, np.float64)
        raw = np.asarray(cmd, np.float64)
        if raw.shape != (7,) or not np.isfinite(raw).all():
            bad = [JOINTS[i] for i, v in enumerate(raw) if not np.isfinite(v)] if raw.shape == (7,) else []
            raise GateTrip("nan", "策略输出的命令不是 7 个有限数字" + (f"：{'、'.join(bad)}" if bad
                                                                          else f"（形状 {raw.shape}）"),
                           [(j, "NaN/Inf") for j in bad])
        out = raw.copy()
        over = []
        for i, ((lo, hi), (hlo, hhi)) in enumerate(zip(self.soft_limits, self.hard_limits)):
            at_hard = (lo <= hlo + 1e-6, hi >= hhi - 1e-6)     # (软限位下界 = 硬限位, 上界 = 硬限位)
            if lo <= raw[i] <= hi:
                continue
            if raw[i] < lo:
                ok = at_hard[0] and raw[i] >= hlo - self.limit_tol_deg
                out[i] = hlo
            else:
                # 上界超了。J6（夹爪）的全开侧在硬限位上时一律夹回：「比全开更开」机构上做不到，每条示范也都是全开着
                # 起步的，模型在这里偏几度只是回归噪声。
                # 其它关节只在容忍度之内夹回，超了说明模型跑飞了，停。
                ok = at_hard[1] and (i == GRIPPER or raw[i] <= hhi + self.limit_tol_deg)
                out[i] = hhi
            if not ok:
                out[i] = raw[i]
                over.append((JOINTS[i], f"命令 {raw[i]:.2f}°，软限位 [{lo:g}, {hi:g}]"))
        step = np.abs(out - prev)                        # 按真正要发出去的命令判跳变（夹回之后）
        jumped = [(JOINTS[i], f"变化 {step[i]:.2f}°") for i in range(7) if step[i] > self.max_step_deg]
        if jumped:                                       # 跳变和越限都有时先报跳变：那一条命令哪儿都没到，最危险
            raise GateTrip("jump", f"单拍命令变化超过 {self.max_step_deg:g}°："
                           + "、".join(f"{j} {t}" for j, t in jumped), jumped)
        if over:
            raise GateTrip("limit", "命令超出软限位：" + "、".join(f"{j} {t}" for j, t in over), over)
        return out

    def clamped_joints(self, raw, sent) -> list:
        """这一拍哪些关节被夹回了硬限位（记进日志用）。"""
        raw, sent = np.asarray(raw, np.float64), np.asarray(sent, np.float64)
        return [JOINTS[i] for i in range(7) if raw.shape == (7,) and raw[i] != sent[i]]


# ---- 起步前的检查（只读）----
def motion_blocker(ctrl_state: int) -> str | None:
    """控制器状态能不能起步：不能动时返回原因，能动返回 None。
    失力（RELEASED）不算能起步：姿态是靠人手托着或桌子架着的，一上电就跳。先手动摆位、锁住。"""
    name = CTRL_NAMES.get(ctrl_state, str(ctrl_state))
    if ctrl_state in STOP_STATES:
        return f"控制器处于 {name}，不能动（软急停恢复要先 reset()）"
    if ctrl_state == CTRL_INIT:
        return "控制器 INIT（启动中），不能动"
    if ctrl_state == CTRL_RELEASED:
        return "臂处于失力（RELEASED）：先手动摆到准备位附近并锁住（HOLD），再跑"
    return None


def ready_error(meas7, tol_deg=READY_TOL_DEG, grip_min_deg=None) -> str | None:
    """臂在准备位、夹爪全开附近 → None；否则返回差在哪（数据定义 #6）。J0–J5 看实测角，J6 看实测舵机角 ≥ 全开 − tol。"""
    meas = np.asarray(meas7, np.float64)
    if meas.shape != (7,) or not np.isfinite(meas).all():
        return "实测角里有 NaN（该轴失力或还没收到状态），先确认臂已锁住"
    off = [(JOINTS[i], meas[i] - READY_Q_DEG[i]) for i in range(6) if abs(meas[i] - READY_Q_DEG[i]) > tol_deg]
    if off:
        return f"J0–J5 离准备位超过 {tol_deg:g}°：" + "、".join(f"{j} {d:+.1f}°" for j, d in off)
    if grip_min_deg is None:
        grip_min_deg = grip_open_deg() - tol_deg
    if meas[6] < grip_min_deg:
        return f"夹爪没有全开：J6 实测 {meas[6]:.1f}° < {grip_min_deg:.1f}°（全开 {grip_open_deg():.1f}°）"
    return None


def finite7(cmd7, meas7) -> np.ndarray:
    """起步时的「上一条命令」：控制器上报的命令角，哪一轴是 NaN 就用那一轴的实测角。"""
    cmd, meas = np.asarray(cmd7, np.float64), np.asarray(meas7, np.float64)
    return np.where(np.isfinite(cmd), cmd, meas)


# ---- 主循环 ----
def run_loop(arm, arm_source, cameras: dict, infer, gates: SafetyGates, max_s: float,
             hold_s=DEFAULT_HOLD_S, hold_deg=DEFAULT_HOLD_DEG, min_s=DEFAULT_MIN_S,
             max_infer_ms=DEFAULT_MAX_INFER_MS, log_f=None, report=None, report_every_s=1.0) -> dict:
    """跑一条：stream_start → 逐拍（跟 ArmState 帧）→ stream_stop。返回结果字典（summary 见 summarize）。

    arm        有 stream_start / stream_joints / stream_stop / state()（D1Arm，或测试里的假臂）
    arm_source sources.ArmSource：wait_frame() / sample()
    cameras    {相机名: CameraSource}，只用 latest()（最新一帧：推理等不了事后配对）
    infer      callable(images={相机名: uint8[高,宽,3] RGB}, state7) -> (action7, infer_ms 或 None)。
               第二项 None = 这一拍是从动作块队列里取的、没跑网络。有 queued 属性（剩余动作数）就记进日志。
    report     每秒调一次 report(文字) 打进度；None 不打。
    返回 {"reason", "exit_code", "trip", "error", "summary", "rows", "final"}。
    """
    result = {"reason": "error", "exit_code": 1, "trip": None, "error": None, "rows": [], "final": None}
    rows = result["rows"]
    last_cmd = np.zeros(7)
    hold = (collections.deque(maxlen=max(1, round(hold_s / BEAT_S)))
            if hold_s and hold_s > 0 else None)
    k, t0, t_prev, report_at = 0, None, None, 0.0
    streaming = False

    try:
        arm.stream_start()
        streaming = True
        st0 = arm.state()
        last_cmd = finite7(st0["cmd_deg"], st0["meas_deg"])
        if not np.isfinite(last_cmd).all():
            raise RunStopped("error", "起步时实测角里有 NaN（该轴失力或还没收到状态）")
        infer.reset()
        while True:
            arm_source.wait_frame(1.0)
            t_beat = time.monotonic()            # 整拍用时从这里算：等下一帧的时间不算（那是节拍本身）
            state7, _q_target7, t_arm = arm_source.sample()
            if t0 is None:
                t0 = t_arm
            elapsed = (t_arm - t0) / 1e9
            if elapsed >= max_s:
                raise RunStopped("max_s")
            if arm.state()["ctrl_state"] in STOP_STATES:
                raise RunStopped("ctrl")
            images, age_ms = {}, {}
            for name, cam in cameras.items():
                rgb, t_cam = cam.latest()
                if rgb is None:
                    raise RuntimeError(f"{name} 这一路还没有画面")
                images[name], age_ms[name] = rgb, (t_arm - t_cam) / 1e6
            action, infer_ms = infer(images, state7)
            raw = np.asarray(action, np.float64).reshape(7)
            if infer_ms is not None and infer_ms > max_infer_ms:
                raise GateTrip("slow", f"单次推理 {infer_ms:.1f} ms，超过 {max_infer_ms:g} ms 的上限"
                               "（这期间臂按上一条命令盲走）")
            cmd = gates.check(last_cmd, raw)               # 两道闸：越界的命令不发；贴着硬限位超一点的夹回去
            clamped = gates.clamped_joints(raw, cmd)
            dt_ms = (t_arm - t_prev) / 1e6 if t_prev is not None else None
            arm.stream_joints([float(v) for v in cmd[:6]], j6_deg=float(cmd[6]))
            step = np.abs(cmd - last_cmd)
            rows.append({"k": k, "t": round(elapsed, 4), "dt_ms": None if dt_ms is None else round(dt_ms, 3),
                         "infer_ms": None if infer_ms is None else round(float(infer_ms), 3),
                         "work_ms": round((time.monotonic() - t_beat) * 1000.0, 3),     # 帧到了之后到发完命令
                         "queued": getattr(infer, "queued", None),
                         "cmd": [round(float(v), 4) for v in cmd], "meas": [round(float(v), 4) for v in state7],
                         "step": [round(float(v), 4) for v in step], "clamped": clamped,
                         "age_ms": {n: round(v, 2) for n, v in age_ms.items()}, "t_arm_ns": int(t_arm)})
            if log_f is not None:
                log_f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            last_cmd, t_prev, k = cmd, t_arm, k + 1
            if hold is not None:
                hold.append(cmd.copy())
                if len(hold) == hold.maxlen and elapsed >= min_s and np.ptp(np.asarray(hold), axis=0).max() < hold_deg:
                    raise RunStopped("hold")
            if report is not None and elapsed >= report_at:
                report(f"第 {k} 拍 {elapsed:5.1f} s  命令 {fmt7(cmd)}  推理 "
                       + (f"{infer_ms:5.1f} ms" if infer_ms is not None else "  队列"))
                report_at = elapsed + report_every_s
    except RunStopped as e:
        result["reason"] = e.reason
        result["exit_code"] = 0 if e.reason in NORMAL_END else 1
        if e.reason == "error":
            result["error"] = str(e)
        if isinstance(e, GateTrip):
            result["trip"] = {"reason": e.reason, "message": str(e), "offenders": e.offenders}
    except KeyboardInterrupt:
        result["reason"], result["exit_code"] = "interrupt", 130
    except (RuntimeError, ValueError, OSError) as e:
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        if streaming:
            try:
                if arm.state()["ctrl_state"] not in STOP_STATES:
                    arm.stream_stop()
                    streaming = False
                    text = "已 stream_stop（臂 HOLD 在最后一条命令上）"
                    if report is not None:
                        report(text)
                    else:
                        print(text, flush=True)
            except RuntimeError as e:                      # D1ArmError 是 RuntimeError 的子类
                print(f"收尾 stream_stop 失败（看门狗约 0.3 s 也会停臂）：{e}", file=sys.stderr, flush=True)
        if not streaming and result["reason"] != "ctrl":
            try:
                for _ in range(5):                         # 等舵机走到最后的目标（同 replay.py）
                    arm_source.wait_frame(1.0)
                result["final"] = list(arm.state()["meas_deg"])
            except RuntimeError:
                pass
    result["summary"] = summarize(rows)
    return result


# ---- 汇总（从逐拍记录全量算，不看终端打印）----
def percentiles(values) -> dict:
    """{"n", "p50", "p90", "p99", "max"}；values 是毫秒列表，没有样本时各项都是 None。"""
    if not values:
        return {"n": 0, "p50": None, "p90": None, "p99": None, "max": None}
    arr = np.asarray(values, np.float64)
    return {"n": int(len(arr)), "p50": float(np.percentile(arr, 50)), "p90": float(np.percentile(arr, 90)),
            "p99": float(np.percentile(arr, 99)), "max": float(arr.max())}


def summarize(rows: list) -> dict:
    """逐拍记录 → 拍数、拍间隔、推理耗时、单拍最大变化、画面年龄。rows 是 run_loop 的 rows 或从日志读回的行。"""
    out = {"beats": len(rows)}
    if not rows:
        out.update({"duration_s": 0.0, "expected_beats": 0, "gaps": 0, "max_dt_ms": None, "n_infer": 0,
                    "infer_ms": percentiles([]), "work_ms": percentiles([]), "late_infer": 0, "late_beats": 0,
                    "max_step": [0.0] * 7, "age_ms_max": {}, "clamped": {"beats": 0, "joints": {}}})
        return out
    duration = rows[-1]["t"] - rows[0]["t"]
    dts = [r["dt_ms"] for r in rows[1:] if r.get("dt_ms") is not None]
    infers = [r["infer_ms"] for r in rows if r.get("infer_ms") is not None]
    works = [r["work_ms"] for r in rows if r.get("work_ms") is not None]
    out["duration_s"] = round(duration, 3)
    out["expected_beats"] = int(round(duration / BEAT_S)) + 1      # 首尾两拍都算：1.95 s 的记录 = 40 拍
    out["gaps"] = int(sum(1 for d in dts if d > GAP_MS))
    out["max_dt_ms"] = round(max(dts), 3) if dts else None
    out["n_infer"] = len(infers)
    out["infer_ms"] = percentiles(infers)
    out["work_ms"] = percentiles(works)
    out["late_infer"] = int(sum(1 for v in infers if v > BEAT_MS))
    out["late_beats"] = int(sum(1 for v in works if v > BEAT_MS))
    out["max_step"] = [round(max(r["step"][i] for r in rows), 4) for i in range(7)]
    ages = {}
    for name in rows[0].get("age_ms", {}):
        vals = [r["age_ms"][name] for r in rows if name in r.get("age_ms", {})]
        ages[name] = round(max(vals), 2) if vals else None
    out["age_ms_max"] = ages
    clamped_rows = [r["clamped"] for r in rows if r.get("clamped")]
    joints = {}
    for names in clamped_rows:
        for name in names:
            joints[name] = joints.get(name, 0) + 1
    out["clamped"] = {"beats": len(clamped_rows), "joints": joints}
    return out


def _ms(v) -> str:
    return "—" if v is None else f"{v:.1f}"


def format_summary(result: dict) -> str:
    """终端上打印的结果块（result 是 run_loop 的返回值；reason 为 None 表示是从逐帧日志重算的）。"""
    s = result["summary"]
    reason = result.get("reason")
    if reason is None:
        lines = [f"拍数 {s['beats']}，用时 {s['duration_s']:.1f} s（从逐帧日志重算；结束方式看 summary.json）"]
    else:
        ok = reason in NORMAL_END
        lines = [f"结束方式：{'正常' if ok else '停下'}——{REASON_TEXT.get(reason, reason)}"]
    if result.get("trip"):
        lines.append(f"  拦下：{result['trip']['message']}（越界的命令没有发出去）")
    if result.get("error"):
        lines.append(f"  出错：{result['error']}")
    if result.get("final") is not None:
        lines.append(f"终态：实测 {fmt7(result['final'])}")
    missing = s["expected_beats"] - s["beats"]
    if reason is None:
        lines.append(f"相邻两拍间隔最大 {_ms(s['max_dt_ms'])} ms，超过 {GAP_MS:.0f} ms 的断档 {s['gaps']} 个"
                     + (f"（按时间应有 {s['expected_beats']} 拍，少了 {missing} 拍）" if missing > 0 else "（拍数不断）"))
    else:
        lines.append(f"拍数 {s['beats']}，用时 {s['duration_s']:.1f} s；相邻两拍间隔最大 {_ms(s['max_dt_ms'])} ms，"
                     f"超过 {GAP_MS:.0f} ms 的断档 {s['gaps']} 个"
                     + (f"（按时间应有 {s['expected_beats']} 拍，少了 {missing} 拍）" if missing > 0 else "（拍数不断）"))
    inf = s["infer_ms"]
    if s["n_infer"]:
        lines.append(f"推理 {s['n_infer']} 次：单次耗时 p50 {_ms(inf['p50'])} ms，p90 {_ms(inf['p90'])} ms，"
                     f"p99 {_ms(inf['p99'])} ms，最大 {_ms(inf['max'])} ms；"
                     f"单次超过 50 ms 的 {s['late_infer']} 次，整拍用时超过 50 ms 的 {s['late_beats']} 拍")
    else:
        lines.append("没有推理记录")
    lines.append("单拍命令变化的最大值（°）：" + " ".join(f"{n} {v:.2f}" for n, v in zip(JOINTS, s["max_step"])))
    if s.get("clamped") and s["clamped"]["beats"]:
        c = s["clamped"]
        lines.append(f"夹回硬限位：{c['beats']} 拍（"
                     + " ".join(f"{n} {v}" for n, v in c["joints"].items()) + "）；贴着硬限位的那一侧超了不到容忍度")
    if s["age_ms_max"]:
        lines.append("画面最大年龄：" + "  ".join(f"{n} {_ms(v)} ms" for n, v in s["age_ms_max"].items()))
    return "\n".join(lines)
