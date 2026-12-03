# -*- coding: utf-8 -*-
"""handover — 通用原地递交模块 v5（）：动态找瓶 → 原地等接水（拉一下 A / 盖住 B / 回车）→ 松爪直线后撤。

不依赖 ACT 或任何策略：只要臂夹着竖直的瓶子停住，调用 handover_at_rest() 即可完成「递给人 / 没人放回」。
只依赖标准库、numpy、policy_loop；d1t_sdk 的 Kinematics 在规划时延迟导入，cv2 在保存瓶子截图时延迟导入。

后撤轴选择（按 FK 判定）：
  sdk/arm_model/d1t.json 定义 TCP 相对 link6 为 xyz=[-0.00562, 0, 0.0706] m、rpy=[0, -π/2, 0]，
  使 link6 +Z（两夹爪指伸出方向）对齐到 TCP +X 轴（col 0，点积 0.997）。
  因此抓取接近方向 = TCP +X（rot[:, 0]），松爪后撤方向 = TCP -X（-rot[:, 0]），
  沿该方向笛卡尔直线后撤 retreat_m（默认 0.08 m）并保持当前姿态；预校验不过则原地直接回准备位并记原因。

流程：
  1. 有侧相机和检测器时：立即抓一帧，YOLOE 检 "bottle"（conf ≥ bottle_conf，默认 0.4），
     取最高分框作本次 bottle_box，原图和画框图/坐标存进日志目录；检不到 → 不等人，直接 put_back（bottle_not_found）。
     无侧相机或检测器时：跳过找瓶，仅启用条件 A + 回车。
  2. 终端打印「请接水」，最多等 wait_timeout_s（默认 30 s），任一条件满足即松爪：
     - A（pull，人主动拉瓶）：监测关节（默认 J6，可配多关节）current_ma 或 meas−cmd 相对停住后
       pull_baseline_s（默认 1.0 s）基线的跳变超阈值且持续 ≥ pull_hold_s。
       阈值待实机定标，本版默认 pull_enabled=False（log_only：逐拍记录特征但不触发），配置可开。
     - B（person_cover，手在瓶底等）：仅在有侧相机时启用。cls="person"（conf ≥ person_conf，默认 0.5）
       框盖住本次 bottle_box 的比例 ≥ person_min_cover（默认 0.5），连续 ≥ cover_hold_s（默认 0.5 s）。
     - 回车兜底（manual_check）：任何时候有效，EOF 绝不触发。
     - 检测掉线（超过 stale_s 未更新）= B 不满足，绝不松爪。
  3. 松爪 → 等 post_release_wait_s（默认 1.0 s）→ 沿 TCP -X 笛卡尔直线后撤 retreat_m（保姿态，复用
     plan_cart_segment；预校验不过则改为原地直接回准备位并记原因）→ 回准备位。
  4. 超时无触发 → 绝不松爪，调 put_back_fn 放回。任何异常 / Ctrl-C / ESTOP 绝不松爪。
"""
from __future__ import annotations

import json
import math
import select
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import policy_loop as pl

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "handover_config.json"
DEFAULT_CLASSES = ("hand", "person", "bottle")
DEFAULT_BOTTLE_CONF = 0.40
DEFAULT_BOTTLE_DETECT_TIMEOUT_S = 2.0
DEFAULT_WAIT_TIMEOUT_S = 30.0
DEFAULT_PERSON_CONF = 0.50
DEFAULT_PERSON_MIN_COVER = 0.50
DEFAULT_COVER_HOLD_S = 0.5
DEFAULT_STALE_S = 0.5

DEFAULT_PULL_ENABLED = False             # 本版 A 默认 log_only：逐拍记录特征、不触发
DEFAULT_PULL_BASELINE_S = 1.0
DEFAULT_PULL_JOINTS = (6,)               # 默认 J6，可配多关节
DEFAULT_PULL_CURRENT_MA_THRESH = 150.0   # 相对基线 |current_ma - base| 跳变阈值（待实测定标）
DEFAULT_PULL_ERR_DEG_THRESH = 2.0        # 相对基线 |(meas - cmd) - base| 跳变阈值（待实测定标）
DEFAULT_PULL_HOLD_S = 0.25

DEFAULT_POST_RELEASE_WAIT_S = 1.0
DEFAULT_RETREAT_M = 0.08                 # 沿 TCP -X（抓取接近反方向）后撤距离
DEFAULT_RETREAT_VEL_MS = 0.08
DEFAULT_IK_POS_TOL_M = 0.002
DEFAULT_IK_ROT_TOL_DEG = 1.0
DEFAULT_MAX_J5_DELTA_DEG = 30.0
DEFAULT_RETREAT_AXIS = "-tcp_x"

VALID_RELEASE_TRIGGERS = ("pull", "person_cover", "manual_enter")

_KIN = None


def kinematics():
    """SDK 的 Kinematics（默认 TCP，读 sdk/arm_model/d1t.json），进程内缓存一份。"""
    global _KIN
    if _KIN is None:
        from d1t_sdk._kinematics import Kinematics

        _KIN = Kinematics()
    return _KIN


def fk_pose_deg(q6_deg) -> np.ndarray:
    """6 维 URDF 角（度）→ 4×4 TCP 位姿。"""
    deg2rad = math.pi / 180.0
    return kinematics().fk([float(v) * deg2rad for v in q6_deg])


# 夹着竖直瓶子时，瓶子在侧相机画面（848×480）里的框：[x, y, z, 1] @ 矩阵 = [x1, y1, x2, y2]，
# (x, y, z) 是 TCP 沿伸出方向再往前 4 cm 的点（米）。矩阵由 fit_bottle_box.py 标定；侧相机挪过位置要重新标定。
SIDE_BOTTLE_FILE = Path(__file__).resolve().parent / "side_bottle_box.json"


def bottle_feature(q6_deg) -> np.ndarray:
    pose = fk_pose_deg(q6_deg)
    return np.append(pose[:3, 3] + 0.04 * pose[:3, 0], 1.0)


def load_bottle_box_fn(path: Path = SIDE_BOTTLE_FILE):
    """返回「关节角 → 瓶子框」函数；没有标定文件返回 None（改用 YOLOE 找瓶子）。"""
    if not path.is_file():
        return None
    proj = np.array(json.loads(path.read_text(encoding="utf-8"))["proj"], dtype=float)
    return lambda q6_deg: tuple(int(round(v)) for v in bottle_feature(q6_deg) @ proj)


class PlanRejected(Exception):
    """笛卡尔路径预规划失败：一拍都不会发。reason 写进 summary。"""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail or reason


@dataclass(frozen=True)
class HandoverConfig:
    bottle_conf: float = DEFAULT_BOTTLE_CONF
    bottle_detect_timeout_s: float = DEFAULT_BOTTLE_DETECT_TIMEOUT_S
    wait_timeout_s: float = DEFAULT_WAIT_TIMEOUT_S
    person_conf: float = DEFAULT_PERSON_CONF
    person_min_cover: float = DEFAULT_PERSON_MIN_COVER
    cover_hold_s: float = DEFAULT_COVER_HOLD_S
    stale_s: float = DEFAULT_STALE_S

    pull_enabled: bool = DEFAULT_PULL_ENABLED
    pull_baseline_s: float = DEFAULT_PULL_BASELINE_S
    pull_joints: tuple[int, ...] = DEFAULT_PULL_JOINTS
    pull_current_ma_thresh: float = DEFAULT_PULL_CURRENT_MA_THRESH
    pull_err_deg_thresh: float = DEFAULT_PULL_ERR_DEG_THRESH
    pull_hold_s: float = DEFAULT_PULL_HOLD_S

    post_release_wait_s: float = DEFAULT_POST_RELEASE_WAIT_S
    retreat_m: float = DEFAULT_RETREAT_M
    retreat_vel_ms: float = DEFAULT_RETREAT_VEL_MS
    ik_pos_tol_m: float = DEFAULT_IK_POS_TOL_M
    ik_rot_tol_deg: float = DEFAULT_IK_ROT_TOL_DEG
    max_j5_delta_deg: float = DEFAULT_MAX_J5_DELTA_DEG
    classes: tuple[str, ...] = DEFAULT_CLASSES


def _pos_float(name: str, val, lo: float = 0.0, hi: float | None = None, lo_closed: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} 必须是有限数字，收到 {val!r}")
    v = float(val)
    if (v < lo if lo_closed else v <= lo) or (hi is not None and v > hi):
        raise ValueError(f"{name}={v} 超出允许范围")
    return v


def _validate_joints(raw) -> tuple[int, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("pull_joints 必须是非空关节下标列表（0–6）")
    out = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or not (0 <= item <= 6):
            raise ValueError(f"pull_joints 包含非法关节下标：{item!r}（须为 0–6 整数）")
        out.append(item)
    return tuple(dict.fromkeys(out))


def _validate_classes(raw) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("classes 必须是非空字符串列表")
    out = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"classes 包含非法词：{item!r}")
        out.append(item.strip())
    return tuple(dict.fromkeys(out))


def parse_config(data: dict) -> HandoverConfig:
    """校验配置字典 → HandoverConfig。所有字段均可省，使用默认值。"""
    if not isinstance(data, dict):
        raise ValueError("递交配置顶层必须是 JSON 对象")
    pull_enabled = data.get("pull_enabled", DEFAULT_PULL_ENABLED)
    if not isinstance(pull_enabled, bool):
        raise ValueError(f"pull_enabled 必须是布尔值，收到 {pull_enabled!r}")

    return HandoverConfig(
        bottle_conf=_pos_float("bottle_conf", data.get("bottle_conf", DEFAULT_BOTTLE_CONF), 0.0, 1.0),
        bottle_detect_timeout_s=_pos_float("bottle_detect_timeout_s",
                                           data.get("bottle_detect_timeout_s", DEFAULT_BOTTLE_DETECT_TIMEOUT_S), 0.0),
        wait_timeout_s=_pos_float("wait_timeout_s", data.get("wait_timeout_s", DEFAULT_WAIT_TIMEOUT_S), 0.0),
        person_conf=_pos_float("person_conf", data.get("person_conf", DEFAULT_PERSON_CONF), 0.0, 1.0),
        person_min_cover=_pos_float("person_min_cover", data.get("person_min_cover", DEFAULT_PERSON_MIN_COVER), 0.0, 1.0),
        cover_hold_s=_pos_float("cover_hold_s", data.get("cover_hold_s", DEFAULT_COVER_HOLD_S), 0.0),
        stale_s=_pos_float("stale_s", data.get("stale_s", DEFAULT_STALE_S), 0.0),
        pull_enabled=pull_enabled,
        pull_baseline_s=_pos_float("pull_baseline_s", data.get("pull_baseline_s", DEFAULT_PULL_BASELINE_S), 0.0, lo_closed=True),
        pull_joints=_validate_joints(data.get("pull_joints", list(DEFAULT_PULL_JOINTS))),
        pull_current_ma_thresh=_pos_float("pull_current_ma_thresh",
                                          data.get("pull_current_ma_thresh", DEFAULT_PULL_CURRENT_MA_THRESH), 0.0),
        pull_err_deg_thresh=_pos_float("pull_err_deg_thresh",
                                       data.get("pull_err_deg_thresh", DEFAULT_PULL_ERR_DEG_THRESH), 0.0),
        pull_hold_s=_pos_float("pull_hold_s", data.get("pull_hold_s", DEFAULT_PULL_HOLD_S), 0.0),
        post_release_wait_s=_pos_float("post_release_wait_s",
                                       data.get("post_release_wait_s", DEFAULT_POST_RELEASE_WAIT_S), 0.0, lo_closed=True),
        retreat_m=_pos_float("retreat_m", data.get("retreat_m", DEFAULT_RETREAT_M), 0.0, 0.3, lo_closed=True),
        retreat_vel_ms=_pos_float("retreat_vel_ms", data.get("retreat_vel_ms", DEFAULT_RETREAT_VEL_MS), 0.0, 0.5),
        ik_pos_tol_m=_pos_float("ik_pos_tol_m", data.get("ik_pos_tol_m", DEFAULT_IK_POS_TOL_M), 0.0, 0.05),
        ik_rot_tol_deg=_pos_float("ik_rot_tol_deg", data.get("ik_rot_tol_deg", DEFAULT_IK_ROT_TOL_DEG), 0.0, 10.0),
        max_j5_delta_deg=_pos_float("max_j5_delta_deg", data.get("max_j5_delta_deg", DEFAULT_MAX_J5_DELTA_DEG), 0.0, 180.0),
        classes=_validate_classes(data.get("classes", list(DEFAULT_CLASSES))),
    )


def load_config(path: Path | str) -> HandoverConfig:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"找不到递交配置文件：{p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"递交配置 JSON 解析失败（{p}）：{e}") from e
    return parse_config(data)


# ---- 纯函数：瓶子框选取、覆盖比、条件 B 评估、条件 A 拉力特征 ----
def rect_area(r) -> float:
    x1, y1, x2, y2 = r
    return float(max(0, x2 - x1) * max(0, y2 - y1))


def rect_intersection_area(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    return float(iw * ih)


def bbox_cover_ratio(box, bottle_box) -> float:
    area = rect_area(bottle_box)
    if area <= 0.0:
        return 0.0
    return rect_intersection_area(box, bottle_box) / area


def _det_cls(d: dict) -> str:
    return str(d.get("cls", "")).strip()


def select_bottle_box(dets, min_conf: float = DEFAULT_BOTTLE_CONF) -> tuple[tuple[int, int, int, int], float] | None:
    """从 YOLOE 检测结果里挑 cls=='bottle' 且 conf ≥ min_conf 的最高分框 → ((x1,y1,x2,y2), conf) 或 None。"""
    best_box = None
    best_conf = -1.0
    for d in dets or ():
        if _det_cls(d) != "bottle":
            continue
        conf = float(d.get("conf", 0.0))
        if conf < min_conf:
            continue
        b = d.get("bbox")
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        if x2 <= x1 or y2 <= y1:
            continue
        if conf > best_conf:
            best_conf = conf
            best_box = (x1, y1, x2, y2)
    if best_box is None:
        return None
    return best_box, round(best_conf, 4)


def eval_cover_condition(dets, bottle_box, *, person_conf: float = DEFAULT_PERSON_CONF,
                         person_min_cover: float = DEFAULT_PERSON_MIN_COVER) -> tuple[bool, dict]:
    """条件 B：person（conf ≥ person_conf）框盖住 bottle_box 的比例 ≥ person_min_cover。"""
    persons_log = []
    best_cov, best_conf = 0.0, None
    for d in dets or ():
        if _det_cls(d) != "person":
            continue
        conf = float(d.get("conf", 0.0))
        cov = bbox_cover_ratio(d["bbox"], bottle_box)
        inter = rect_intersection_area(d["bbox"], bottle_box)
        if inter >= 0.6 * (rect_area(d["bbox"]) + rect_area(bottle_box) - inter):
            continue                                       # 和瓶子框几乎重合：是把瓶子认成了人，不算
        persons_log.append({"bbox": [int(v) for v in d["bbox"]], "conf": round(conf, 4), "cover": round(cov, 4)})
        if conf >= person_conf:
            if best_conf is None or cov > best_cov or (cov == best_cov and conf > best_conf):
                best_cov, best_conf = cov, conf
    ok = (best_conf is not None) and (best_cov >= person_min_cover)
    return ok, {
        "persons": persons_log,
        "person_max_cover": round(best_cov, 4),
        "person_max_conf": None if best_conf is None else round(float(best_conf), 4),
        "cover_ok": ok,
    }


class HoldTimer:
    """条件连续满足 hold_s 秒才返回 True；中断即清零。基于调用方时间戳，不用 sleep。"""

    def __init__(self, hold_s: float):
        if hold_s <= 0:
            raise ValueError(f"hold_s 必须 > 0，收到 {hold_s}")
        self.hold_s = float(hold_s)
        self._since: float | None = None

    def reset(self) -> None:
        self._since = None

    def elapsed(self, now: float) -> float:
        return 0.0 if self._since is None else max(0.0, float(now) - self._since)

    def update(self, ok: bool, now: float) -> bool:
        if not ok:
            self._since = None
            return False
        t = float(now)
        if self._since is None:
            self._since = t
        return (t - self._since) >= self.hold_s - 1e-9


class PullMonitor:
    """条件 A（人主动拉瓶）特征计算与触发器。

    停住后前 pull_baseline_s 秒采样基线（各监测关节 current_ma 和 meas−cmd 均值）；
    之后每拍计算相对基线的跳变绝对值，超阈值且连续 ≥ pull_hold_s 判定为拉动。
    cfg.pull_enabled=False（默认 log_only）时照常算并记录特征，但 triggered 恒为 False。
    """

    def __init__(self, cfg: HandoverConfig):
        self.cfg = cfg
        self.joints = tuple(cfg.pull_joints)
        self._t0: float | None = None
        self._samples_ma: list[list[float]] = []
        self._samples_err: list[list[float]] = []
        self.baseline_ma: dict[int, float] | None = None
        self.baseline_err: dict[int, float] | None = None
        self._timer = HoldTimer(cfg.pull_hold_s)

    def _extract(self, current_ma, meas_deg, cmd_deg) -> tuple[list[float], list[float]]:
        mas, errs = [], []
        for j in self.joints:
            ma = float(current_ma[j]) if current_ma is not None and len(current_ma) > j else 0.0
            m = float(meas_deg[j]) if meas_deg is not None and len(meas_deg) > j else 0.0
            c = float(cmd_deg[j]) if cmd_deg is not None and len(cmd_deg) > j else m
            err = (m - c) if (math.isfinite(m) and math.isfinite(c)) else 0.0
            mas.append(ma if math.isfinite(ma) else 0.0)
            errs.append(err)
        return mas, errs

    def update(self, now: float, current_ma, meas_deg, cmd_deg) -> dict:
        t = float(now)
        if self._t0 is None:
            self._t0 = t
        mas, errs = self._extract(current_ma, meas_deg, cmd_deg)
        if self.baseline_ma is None:
            self._samples_ma.append(mas)
            self._samples_err.append(errs)
            if (t - self._t0) < self.cfg.pull_baseline_s - 1e-9:
                return {
                    "ready": False,
                    "enabled": bool(self.cfg.pull_enabled),
                    "max_delta_ma": 0.0,
                    "max_delta_err": 0.0,
                    "exceeded": False,
                    "hold_s": 0.0,
                    "triggered": False,
                    "joints": {str(j): {"ma": round(m, 1), "err": round(e, 3)}
                               for j, m, e in zip(self.joints, mas, errs)},
                }
            arr_ma = np.asarray(self._samples_ma, np.float64)
            arr_err = np.asarray(self._samples_err, np.float64)
            self.baseline_ma = {j: float(arr_ma[:, idx].mean()) for idx, j in enumerate(self.joints)}
            self.baseline_err = {j: float(arr_err[:, idx].mean()) for idx, j in enumerate(self.joints)}

        deltas_ma = [abs(m - self.baseline_ma[j]) for j, m in zip(self.joints, mas)]
        deltas_err = [abs(e - self.baseline_err[j]) for j, e in zip(self.joints, errs)]
        max_dma = max(deltas_ma) if deltas_ma else 0.0
        max_derr = max(deltas_err) if deltas_err else 0.0
        exceeded = (max_dma >= self.cfg.pull_current_ma_thresh) or (max_derr >= self.cfg.pull_err_deg_thresh)
        hit = self._timer.update(exceeded, t)
        triggered = bool(self.cfg.pull_enabled and hit)
        return {
            "ready": True,
            "enabled": bool(self.cfg.pull_enabled),
            "max_delta_ma": round(max_dma, 2),
            "max_delta_err": round(max_derr, 3),
            "exceeded": bool(exceeded),
            "hold_s": round(self._timer.elapsed(t), 3),
            "triggered": triggered,
            "joints": {
                str(j): {"ma": round(m, 1), "d_ma": round(dm, 1), "err": round(e, 3), "d_err": round(de, 3)}
                for j, m, dm, e, de in zip(self.joints, mas, deltas_ma, errs, deltas_err)
            },
        }


# ---- 笛卡尔路径规划（复用 v3 plan_cart_segment；v5 用于松爪后沿 TCP -X 直线后撤）----
def plan_cart_segment(q_seed7, pos_from, pos_to, rot, j6_cmd_deg: float, *, vel_ms: float,
                      hz: float = 1.0 / pl.BEAT_S, cfg: HandoverConfig | None = None,
                      max_step_deg: float = pl.DEFAULT_MAX_STEP_DEG) -> tuple[np.ndarray, dict]:
    """从 pos_from 直线插值到 pos_to，姿态恒为 rot（3×3），逐拍 IK（种子 = 上一拍解，不随机重启）。

    任何一拍 IK 失败 / 残差超阈值 / 相邻拍单关节变化 > max_step_deg / 超硬限位 /
    J5 相对起点变化 > cfg.max_j5_delta_deg → 抛 PlanRejected（一拍不发）。
    返回 (path [N+1,7]，info dict)（path[0] 是起点）。
    """
    cfg = cfg or HandoverConfig()
    from d1t_sdk._kinematics import IkParams

    vel = _pos_float("vel_ms", vel_ms, 0.0, 10.0)
    rate = _pos_float("hz", hz, 0.0)
    pos_from = np.asarray(pos_from, np.float64).reshape(3)
    pos_to = np.asarray(pos_to, np.float64).reshape(3)
    rot = np.asarray(rot, np.float64).reshape(3, 3)
    seed_deg = np.asarray(q_seed7, np.float64).reshape(-1)[:6].copy()

    limits_deg = pl.hard_limits()
    deg2rad = math.pi / 180.0
    rad2deg = 180.0 / math.pi
    qmin = np.array([lo * deg2rad for lo, _ in limits_deg[:6]])
    qmax = np.array([hi * deg2rad for _, hi in limits_deg[:6]])
    ik_params = IkParams(random_restarts=False)
    rot_tol_rad = cfg.ik_rot_tol_deg * deg2rad
    kin = kinematics()

    dist = float(np.linalg.norm(pos_to - pos_from))
    step_m = vel / rate
    n = max(1, int(math.ceil(dist / step_m))) if dist > 1e-9 else 1

    beats = [seed_deg.copy()]
    seed_rad = seed_deg * deg2rad
    pos_errs, rot_errs, j5_delta = [], [], []
    for k in range(1, n + 1):
        alpha = k / n
        p_k = pos_from + (pos_to - pos_from) * alpha
        target = np.eye(4)
        target[:3, :3] = rot
        target[:3, 3] = p_k
        res = kin.ik(target, seed_rad, qmin, qmax, ik_params)
        if not res.success:
            raise PlanRejected(
                "ik_no_solution",
                f"第 {k}/{n} 拍 IK 无解（位置误差 {res.pos_err * 1000:.1f} mm，姿态误差 {math.degrees(res.rot_err):.2f}°，"
                f"目标 {np.round(p_k, 3).tolist()}）",
            )
        if res.pos_err > cfg.ik_pos_tol_m:
            raise PlanRejected("ik_residual_pos",
                               f"第 {k}/{n} 拍位置残差 {res.pos_err * 1000:.2f} mm > {cfg.ik_pos_tol_m * 1000:g} mm")
        if res.rot_err > rot_tol_rad:
            raise PlanRejected("ik_residual_rot",
                               f"第 {k}/{n} 拍姿态残差 {math.degrees(res.rot_err):.2f}° > {cfg.ik_rot_tol_deg:g}°")
        q_deg = res.q_rad * rad2deg
        for i, (lo, hi) in enumerate(limits_deg[:6]):
            if not (lo <= q_deg[i] <= hi):
                raise PlanRejected("hard_limit", f"第 {k}/{n} 拍 J{i}={q_deg[i]:.2f}° 超出硬限位 [{lo:g}, {hi:g}]")
        step = np.abs(q_deg - beats[-1])
        j = int(np.argmax(step))
        if step[j] > max_step_deg:
            raise PlanRejected("joint_step",
                               f"第 {k}/{n} 拍相邻拍 J{j} 变化 {step[j]:.2f}° > {max_step_deg:g}°（解支跳变或奇异）")
        j5d = abs(float(q_deg[5]) - float(seed_deg[5]))
        if j5d > cfg.max_j5_delta_deg:
            raise PlanRejected("j5_flip",
                               f"第 {k}/{n} 拍 J5 相对起点变化 {j5d:.1f}° > {cfg.max_j5_delta_deg:g}°（防手腕翻转）")
        beats.append(q_deg)
        seed_rad = res.q_rad
        pos_errs.append(res.pos_err)
        rot_errs.append(math.degrees(res.rot_err))
        j5_delta.append(j5d)

    path = np.hstack([np.asarray(beats), np.full((len(beats), 1), float(j6_cmd_deg))])
    info = {
        "beats": int(len(beats) - 1),
        "dist_m": round(dist, 4),
        "vel_ms": vel,
        "pos_err_max_m": round(max(pos_errs), 5) if pos_errs else 0.0,
        "rot_err_max_deg": round(max(rot_errs), 3) if rot_errs else 0.0,
        "j5_delta_max_deg": round(max(j5_delta), 2) if j5_delta else 0.0,
    }
    return path, info


def plan_retreat_path(q_open7, cfg: HandoverConfig, *,
                      max_step_deg: float = pl.DEFAULT_MAX_STEP_DEG) -> tuple[np.ndarray, dict]:
    """松爪后沿抓取接近反方向（TCP -X 轴 = -rot[:, 0]）直线后撤 cfg.retreat_m，保持当前姿态。

    按 sdk/arm_model/d1t.json 的 TCP 定义（xyz=[-0.00562, 0, 0.0706], rpy=[0, -π/2, 0]），
    夹爪沿 link6 +Z 伸出，旋转后对应 TCP +X 轴；反方向 -TCP_X 即沿夹爪伸出轴直线退离瓶身。
    返回 (path[1:] [N,7], info)。规划失败抛 PlanRejected（一拍不发）。
    """
    q7 = np.asarray(q_open7, np.float64).reshape(7)
    pose = fk_pose_deg(q7[:6])
    pos0 = pose[:3, 3]
    rot = pose[:3, :3]
    retreat_dir = -rot[:, 0]
    norm = float(np.linalg.norm(retreat_dir))
    if norm < 1e-9:
        raise PlanRejected("bad_rot", "FK 旋转矩阵异常")
    retreat_dir = retreat_dir / norm
    pos1 = pos0 + retreat_dir * float(cfg.retreat_m)
    full_path, info = plan_cart_segment(
        q7, pos0, pos1, rot, float(q7[6]),
        vel_ms=cfg.retreat_vel_ms, cfg=cfg, max_step_deg=max_step_deg,
    )
    info.update({
        "axis": DEFAULT_RETREAT_AXIS,
        "retreat_dir_base": [round(float(v), 4) for v in retreat_dir],
        "pos_from_m": [round(float(v), 4) for v in pos0],
        "pos_to_m": [round(float(v), 4) for v in pos1],
    })
    return full_path[1:], info


# ---- 检测器异步封装（含同步单帧检测 detect_once 与首拍宽限）+ 假检测器 ----
class AsyncHandDetector:
    """包装 HandDetectorClient：后台线程持续把最新侧相机帧 + hud 发给检测服务，主循环 poll() 零阻塞。"""

    def __init__(self, client, stale_s: float = DEFAULT_STALE_S):
        self.client = client
        self.stale_s = float(stale_s)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending = None
        self._dets: list[dict] = []
        self._infer_ms: float | None = None
        self._last_ok_t: float | None = None
        self._start_t: float | None = None
        self._last_err: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._client_lock = threading.Lock()

    def start(self) -> None:
        if self._thread is None:
            self._start_t = time.monotonic()
            self._thread = threading.Thread(target=self._loop, name="hand-detector-client", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._client_lock:
            self.client.close()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def detect_once(self, rgb, now: float | None = None, hud: dict | None = None) -> tuple[list[dict], float]:
        """同步请求一次检测（用于阶段 ① 拍照找瓶子，避免异步首拍竞态）。"""
        with self._client_lock:
            dets, infer_ms = self.client.detect(rgb, hud=hud)
        ok_t = time.monotonic() if now is None else float(now)
        with self._lock:
            self._dets = dets
            self._infer_ms = infer_ms
            self._last_ok_t = ok_t
            self._last_err = None
        return dets, infer_ms

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._cv:
                self._cv.wait_for(lambda: self._pending is not None or self._stop.is_set(), timeout=0.1)
                if self._stop.is_set():
                    break
                pending = self._pending
                self._pending = None
            if pending is None:
                continue
            rgb, hud = pending
            try:
                with self._client_lock:
                    dets, infer_ms = self.client.detect(rgb, hud=hud)
                ok_t = time.monotonic()
                with self._lock:
                    self._dets = dets
                    self._infer_ms = infer_ms
                    self._last_ok_t = ok_t
                    self._last_err = None
            except Exception as e:
                with self._lock:
                    self._last_err = f"{type(e).__name__}: {e}"
                self._stop.wait(0.05)

    def poll(self, rgb, now: float, hud: dict | None = None) -> dict:
        with self._cv:
            if rgb is not None:
                self._pending = (rgb, hud)
                self._cv.notify()
            last_ok = self._last_ok_t
            start = self._start_t if self._start_t is not None else float(now)
            stale = (last_ok is None and (float(now) - start) > self.stale_s) or \
                    (last_ok is not None and (float(now) - last_ok) > self.stale_s)
            if stale:
                return {"hands": [], "infer_ms": self._infer_ms, "stale": True, "error": self._last_err}
            return {"hands": list(self._dets), "infer_ms": self._infer_ms, "stale": False, "error": None}


class FakeDetector:
    """离线测试用假检测器：script(call_idx, elapsed_s, rgb) 返回框列表，或 None 模拟不回复。"""

    def __init__(self, script, stale_s: float = DEFAULT_STALE_S, infer_ms: float = 8.0,
                 once_dets=None):
        self.script = script
        self.stale_s = float(stale_s)
        self.infer_ms = float(infer_ms)
        self.once_dets = once_dets
        self.calls = 0
        self._t0: float | None = None
        self._last_ok_t: float | None = None
        self._dets: list[dict] = []
        self.last_hud: dict | None = None

    def detect_once(self, rgb, now: float | None = None, hud: dict | None = None) -> tuple[list[dict], float]:
        self.last_hud = hud
        if self.once_dets is not None:
            res = self.once_dets(rgb) if callable(self.once_dets) else self.once_dets
            if res is None:
                raise RuntimeError("fake_no_reply")
            return list(res), self.infer_ms
        t = 0.0 if now is None else float(now)
        res = self.script(self.calls, 0.0, rgb) if callable(self.script) else self.script
        self.calls += 1
        if res is None:
            raise RuntimeError("fake_no_reply")
        self._dets = list(res)
        self._last_ok_t = t
        return list(res), self.infer_ms

    def poll(self, rgb, now: float, hud: dict | None = None) -> dict:
        self.last_hud = hud
        t = float(now)
        if self._t0 is None:
            self._t0 = t
        res = self.script(self.calls, t - self._t0, rgb) if callable(self.script) else self.script
        self.calls += 1
        if res is not None:
            self._dets = list(res)
            self._last_ok_t = t
        stale = (self._last_ok_t is None and (t - self._t0) > self.stale_s) or \
                (self._last_ok_t is not None and (t - self._last_ok_t) > self.stale_s)
        if stale:
            return {"hands": [], "infer_ms": None, "stale": True, "error": "fake_no_reply"}
        return {"hands": list(self._dets), "infer_ms": self.infer_ms, "stale": False, "error": None}


# ---- 手动回车松爪兜底（非阻塞，EOF 绝不触发）----
def make_stdin_enter_checker(enabled: bool = True):
    closed = [not enabled]

    def check() -> bool:
        if closed[0]:
            return False
        try:
            if not sys.stdin.isatty():
                closed[0] = True
                return False
            r, _, _ = select.select([sys.stdin], [], [], 0.0)
            if not r:
                return False
            line = sys.stdin.readline()
            if line == "":
                closed[0] = True
                return False
            return True
        except (OSError, ValueError):
            closed[0] = True
            return False

    return check


# ---- 默认松爪与回准备位（让非 run_policy 调用方可直接零配置调用 handover_at_rest）----
def _wait_arrived(arm, check_fn, settle_s: float) -> str:
    deadline = time.monotonic() + settle_s
    while True:
        st = arm.state()
        block = pl.motion_blocker(st["ctrl_state"])
        if block:
            raise RuntimeError(block)
        err = check_fn(st["meas_deg"])
        if not err:
            return ""
        if time.monotonic() >= deadline:
            return err
        arm.wait_frame(1.0)


def _default_open_gripper(arm, out: dict, tol_deg: float = pl.READY_TOL_DEG, settle_s: float = 3.0) -> None:
    open_deg = pl.grip_open_deg()
    out["target_deg"] = open_deg
    arm.gripper(70)
    err = _wait_arrived(arm, lambda m: "" if abs(m[6] - open_deg) <= tol_deg else f"夹爪 {m[6]:.1f}°≠{open_deg:.1f}°",
                        settle_s)
    now = arm.state()["meas_deg"]
    out["meas_deg"] = round(float(now[6]), 2)
    out["arrived"] = err == ""
    if err:
        raise RuntimeError(f"夹爪没有张开到位：{err}。臂 HOLD 在当前命令上")


def _default_goto_ready(arm, out: dict, vel_dps: float = 82.0, tol_deg: float = pl.READY_TOL_DEG,
                        settle_s: float = 3.0) -> None:
    now = np.asarray(arm.state()["meas_deg"], np.float64)
    if np.abs(now[:6] - np.asarray(pl.READY_Q_DEG)).max() > 0.5:
        arm.move_joints(list(pl.READY_Q_DEG), vel_dps=vel_dps)
    err = _wait_arrived(
        arm,
        lambda m: "" if float(np.abs(np.asarray(m[:6]) - np.asarray(pl.READY_Q_DEG)).max()) <= tol_deg else "未到准备位",
        settle_s,
    )
    now = arm.state()["meas_deg"]
    out["meas_deg"] = [round(float(v), 2) for v in now[:6]]
    out["arrived"] = err == ""
    if err:
        raise RuntimeError(f"没有回到准备位：{err}。臂 HOLD 在当前命令上")


def _write_log_row(log_f, log_ctx: dict | None, t_arm_ns: int, work_ms: float, cmd7, meas7, step7,
                   phase: str, extra: dict | None = None) -> None:
    if log_f is None:
        return
    if log_ctx is None:
        log_ctx = {}
    t_prev_ns = log_ctx.get("t_prev_ns")
    t0_ns = log_ctx.get("t0_ns")
    if t0_ns is None:
        t0_ns = t_arm_ns
        log_ctx["t0_ns"] = t0_ns
    dt_ms = None if t_prev_ns is None else round((t_arm_ns - t_prev_ns) / 1e6, 3)
    k = int(log_ctx.get("k", 0))
    row = {
        "k": k, "t": round((t_arm_ns - t0_ns) / 1e9, 4), "dt_ms": dt_ms,
        "infer_ms": None, "work_ms": round(float(work_ms), 3),
        "queued": None, "cmd": [round(float(v), 4) for v in cmd7],
        "meas": [round(float(v), 4) for v in meas7],
        "step": [round(float(v), 4) for v in step7], "clamped": [],
        "age_ms": {}, "t_arm_ns": int(t_arm_ns), "phase": phase,
    }
    if extra:
        row.update(extra)
    log_f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log_ctx["k"] = k + 1
    log_ctx["t_prev_ns"] = t_arm_ns


def _save_bottle_evidence(log_dir: Path | None, rgb, bottle_box, bottle_conf: float | None,
                          dets: list[dict], out: dict) -> None:
    if log_dir is None or rgb is None:
        return
    try:
        import cv2

        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%H%M%S")
        bgr = np.ascontiguousarray(np.asarray(rgb, np.uint8)[..., ::-1])
        raw_path = log_dir / f"bottle-{stamp}.png"
        cv2.imwrite(str(raw_path), bgr)
        out["bottle_image"] = str(raw_path)

        vis = bgr.copy()
        if bottle_box is not None:
            x1, y1, x2, y2 = (int(v) for v in bottle_box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 220, 0), 2)
            label = f"bottle {bottle_conf:.2f}" if bottle_conf is not None else "bottle"
            cv2.putText(vis, label, (x1 + 4, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 220, 0), 2, cv2.LINE_AA)
            box_path = log_dir / f"bottle-{stamp}-box.png"
            cv2.imwrite(str(box_path), vis)
            out["bottle_box_image"] = str(box_path)

        meta_path = log_dir / f"bottle-{stamp}.json"
        meta_path.write_text(json.dumps({
            "bottle_box": list(bottle_box) if bottle_box is not None else None,
            "bottle_conf": bottle_conf,
            "dets": dets,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        out["bottle_box_file"] = str(meta_path)
    except Exception as e:
        out["bottle_save_error"] = f"{type(e).__name__}: {e}"


def move_segment(arm, arm_source, path: np.ndarray, *, max_step_deg: float = pl.DEFAULT_MAX_STEP_DEG,
                 side_cam=None, detector=None, hud: dict | None = None,
                 log_f=None, log_ctx: dict | None = None,
                 phase: str = "handover_retreat") -> list[list[float]]:
    """流式走完一段已预规划的 7 维路径（控制器硬限位 + 跳变闸兜底）。"""
    gates = pl.SafetyGates(max_step_deg=max_step_deg, soft_limits=pl.hard_limits(), limit_tol_deg=0.0)
    sent: list[list[float]] = []
    streaming = False
    try:
        arm.stream_start()
        streaming = True
        st0 = arm.state()
        last_cmd = pl.finite7(st0["cmd_deg"], st0["meas_deg"])
        if not np.isfinite(last_cmd).all():
            raise RuntimeError(f"{phase} 起步时命令角/实测角含 NaN")

        for idx in range(len(path)):
            arm_source.wait_frame(1.0)
            t_beat = time.monotonic()
            meas7, _qt7, t_arm_ns = arm_source.sample()
            block = pl.motion_blocker(arm.state()["ctrl_state"])
            if block:
                raise RuntimeError(f"{phase} 中止：{block}")

            cmd = gates.check(last_cmd, path[idx])
            arm.stream_joints([float(v) for v in cmd[:6]], j6_deg=float(cmd[6]))
            step = np.abs(cmd - last_cmd)
            cmd_list = [round(float(v), 4) for v in cmd]
            sent.append(cmd_list)
            _write_log_row(log_f, log_ctx, t_arm_ns, (time.monotonic() - t_beat) * 1000.0, cmd, meas7, step, phase)

            if detector is not None:
                rgb = side_cam.latest()[0] if side_cam is not None else None
                detector.poll(rgb, t_arm_ns / 1e9, hud)
            last_cmd = cmd
        return sent
    finally:
        if streaming:
            try:
                if arm.state()["ctrl_state"] not in pl.STOP_STATES:
                    arm.stream_stop()
            except RuntimeError as e:
                print(f"{phase} stream_stop 失败：{e}", file=sys.stderr, flush=True)


# ---- 通用递交主入口 ----
def handover_at_rest(
    arm,
    arm_source,
    cfg: HandoverConfig,
    *,
    put_back_fn,
    side_cam=None,
    detector=None,
    manual_check=None,
    log=None,
    log_ctx: dict | None = None,
    log_dir: Path | None = None,
    open_gripper_fn=None,
    goto_ready_fn=None,
    max_step_deg: float = pl.DEFAULT_MAX_STEP_DEG,
    report=None,
    out: dict | None = None,
    pull_feature_fn=None,
    bottle_box_fn=None,
) -> dict:
    """通用原地递交：前提是臂已停住、夹着竖直瓶子。不依赖任何策略。

    put_back_fn(arm, out_dict) 由调用方提供（如 run_policy 的倒放回架，或视觉脚本的放回）。
    bottle_box_fn(关节角 6) → 瓶子框；给了就用它，不给才用 YOLOE 找瓶子。
    side_cam 或 detector 为 None 时，自动降级为只用条件 A（拉一下）+ 回车兜底。
    """
    def say(msg: str) -> None:
        if report is not None:
            report(msg)

    if out is None:
        out = {}
    if log_ctx is None:
        log_ctx = {}
    manual_fn = manual_check if manual_check is not None else (lambda: False)
    open_fn = open_gripper_fn if open_gripper_fn is not None else _default_open_gripper
    home_fn = goto_ready_fn if goto_ready_fn is not None else _default_goto_ready
    has_vision = (side_cam is not None) and (detector is not None)

    out.update({
        "version": "v5",
        "outcome": None,
        "has_vision": has_vision,
        "bottle_box": None,
        "bottle_conf": None,
        "bottle_image": None,
        "bottle_box_image": None,
        "bottle_box_file": None,
        "bottle_detect_error": None,
        "pull_enabled": bool(cfg.pull_enabled),
        "pull_joints": list(cfg.pull_joints),
        "released": False,
        "release_trigger": None,
        "release_cover": None,
        "release_conf": None,
        "wait_s": None,
        "wait_beats": 0,
        "stale_events": 0,
        "retreat_axis": DEFAULT_RETREAT_AXIS,
        "retreat_m": float(cfg.retreat_m),
        "retreat_plan": None,
        "retreat_fallback": None,
        "retreat_beats": 0,
    })

    st = arm.state()
    block = pl.motion_blocker(st["ctrl_state"])
    if block:
        raise RuntimeError(f"递交前臂不可动：{block}")
    hold_cmd7 = pl.finite7(st["cmd_deg"], st["meas_deg"])
    if not np.isfinite(hold_cmd7).all():
        raise RuntimeError("停住位命令角含 NaN，不能进入递交")

    # ---- ① 有侧相机时：立即抓一帧，YOLOE 检 "bottle" ----
    bottle_box = None
    if has_vision:
        rgb, _ = side_cam.latest()
        if rgb is None:
            deadline = time.monotonic() + 0.5
            while rgb is None and time.monotonic() < deadline:
                time.sleep(0.02)
                rgb, _ = side_cam.latest()
        if rgb is None:
            out["bottle_detect_error"] = "no_side_frame"
            out["outcome"] = "bottle_not_found"
            say("未拿到侧面相机画面，无法定位瓶子，直接放回")
            out["put_back"] = {}
            put_back_fn(arm, out["put_back"])
            return out

        dets: list[dict] = []
        picked = (bottle_box_fn(st["meas_deg"][:6]), None) if bottle_box_fn is not None else None
        deadline = time.monotonic() + cfg.bottle_detect_timeout_s
        while picked is None:                                      # 单张打分忽高忽低：检不出就换下一张再试，到时限为止
            try:
                if hasattr(detector, "detect_once"):
                    dets, _ = detector.detect_once(rgb, hud={"stage": "找瓶子：不要伸手"})
                else:
                    snap0 = detector.poll(rgb, time.monotonic(), hud={"stage": "找瓶子：不要伸手"})
                    if snap0["stale"]:
                        raise RuntimeError(snap0.get("error") or "detector_stale")
                    dets = snap0["hands"]
            except Exception as e:
                out["bottle_detect_error"] = f"{type(e).__name__}: {e}"
                _save_bottle_evidence(log_dir, rgb, None, None, [], out)
                out["outcome"] = "bottle_not_found"
                say(f"找瓶子失败（{out['bottle_detect_error']}），不等，直接放回")
                out["put_back"] = {}
                put_back_fn(arm, out["put_back"])
                return out
            picked = select_bottle_box(dets, min_conf=cfg.bottle_conf)
            if picked is not None or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
            newer, _ = side_cam.latest()
            rgb = newer if newer is not None else rgb

        if picked is None:
            _save_bottle_evidence(log_dir, rgb, None, None, dets, out)
            out["outcome"] = "bottle_not_found"
            say(f"侧相机画面未检出 bottle（conf ≥ {cfg.bottle_conf:g}），不等，直接放回")
            out["put_back"] = {}
            put_back_fn(arm, out["put_back"])
            return out

        bottle_box, bottle_conf = picked
        out["bottle_box"] = list(bottle_box)
        out["bottle_conf"] = bottle_conf
        _save_bottle_evidence(log_dir, rgb, bottle_box, bottle_conf, dets, out)
        say(f"已定位瓶子框 {list(bottle_box)}（"
            + ("由关节角算出" if bottle_conf is None else f"conf {bottle_conf:.2f}") + "）")

    # ---- ② 终端打印「请接水」，等条件 A（拉一下）/ 条件 B（盖住）/ 回车 ----
    mode_desc = (
        f"A={'开' if cfg.pull_enabled else 'log_only'}，"
        + (f"B=person≥{cfg.person_conf:g} 覆盖≥{cfg.person_min_cover:g} 持续 {cfg.cover_hold_s:g} s"
           if has_vision else "无侧相机（仅 A + 回车）")
    )
    say(f"请接水（最多等 {cfg.wait_timeout_s:g} s；{mode_desc}；终端按回车可手动松爪）")

    pull_mon = PullMonitor(cfg)
    cover_timer = HoldTimer(cfg.cover_hold_s) if has_vision else None
    t_wait_start: float | None = None
    release_trigger: str | None = None
    was_stale = False
    last_cover_info: dict | None = None
    beat_idx = 0

    while True:
        arm_source.wait_frame(1.0)
        t_beat = time.monotonic()
        meas7, qt7, t_arm_ns = arm_source.sample()
        now = t_arm_ns / 1e9
        if t_wait_start is None:
            t_wait_start = now
        elapsed = now - t_wait_start

        st = arm.state()
        block = pl.motion_blocker(st["ctrl_state"])
        if block:
            raise RuntimeError(f"等待接水时中止：{block}")

        cur_ma = st.get("current_ma")
        meas_p = st.get("meas_deg", meas7)
        cmd_p = st.get("cmd_deg", qt7)
        if pull_feature_fn is not None:
            cur_ma, meas_p, cmd_p = pull_feature_fn(beat_idx, elapsed, cur_ma, meas_p, cmd_p)
        pull_info = pull_mon.update(now, cur_ma, meas_p, cmd_p)

        snap = None
        cover_ok = False
        cover_info = {"persons": [], "person_max_cover": 0.0, "person_max_conf": None, "cover_ok": False}
        if has_vision:
            last_cov_val = last_cover_info["person_max_cover"] if last_cover_info else 0.0
            hud = {
                "stage": f"请接水：还剩 {max(0.0, cfg.wait_timeout_s - elapsed):.0f} 秒",
                "bottle_box": list(bottle_box),
                "person_cover": last_cov_val,
                "cover_timer": f"{cover_timer.elapsed(now):.1f}/{cfg.cover_hold_s:g} s",
                "timer": f"{cover_timer.elapsed(now):.1f}/{cfg.cover_hold_s:g} s",
                "stale": was_stale,
            }
            rgb, _ = side_cam.latest()
            snap = detector.poll(rgb, now, hud=hud)
            if snap["stale"] and not was_stale:
                out["stale_events"] += 1
                say(f"检测超过 {cfg.stale_s:g} s 未更新，条件 B 视为不满足（绝不松爪）")
            was_stale = bool(snap["stale"])
            if not snap["stale"]:
                cover_ok, cover_info = eval_cover_condition(
                    snap["hands"], bottle_box,
                    person_conf=cfg.person_conf, person_min_cover=cfg.person_min_cover,
                )
                last_cover_info = cover_info

        out["wait_beats"] += 1
        beat_idx += 1
        extra = {
            "pull": pull_info,
            "stale": bool(snap["stale"]) if snap is not None else False,
            "infer_ms": snap.get("infer_ms") if snap is not None else None,
        }
        if has_vision:
            extra.update({
                "persons": cover_info["persons"],
                "person_max_cover": cover_info["person_max_cover"],
                "cover_elapsed_s": round(cover_timer.elapsed(now), 3),
            })
        _write_log_row(log, log_ctx, t_arm_ns, (time.monotonic() - t_beat) * 1000.0,
                       hold_cmd7, meas7, np.zeros(7), "handover_wait", extra=extra)

        if manual_fn():
            release_trigger = "manual_enter"
            out["wait_s"] = round(elapsed, 2)
            if last_cover_info is not None:
                out["release_cover"] = last_cover_info["person_max_cover"]
                out["release_conf"] = last_cover_info["person_max_conf"]
            say("收到终端回车，执行手动松爪兜底")
            break

        if pull_info["triggered"]:
            release_trigger = "pull"
            out["wait_s"] = round(elapsed, 2)
            out["release_pull"] = {
                "max_delta_ma": pull_info["max_delta_ma"],
                "max_delta_err": pull_info["max_delta_err"],
            }
            say(f"检测到拉瓶（ΔI={pull_info['max_delta_ma']:.1f} mA，Δe={pull_info['max_delta_err']:.2f}°），原地松爪")
            break

        if has_vision and cover_timer.update(cover_ok, now):
            release_trigger = "person_cover"
            out["wait_s"] = round(elapsed, 2)
            out["release_cover"] = cover_info["person_max_cover"]
            out["release_conf"] = cover_info["person_max_conf"]
            say(f"满足条件 B（person 覆盖比 {cover_info['person_max_cover']:.2f}，"
                f"conf {cover_info['person_max_conf']:.2f}，连续 ≥ {cfg.cover_hold_s:g} s），原地松爪")
            break

        if elapsed >= cfg.wait_timeout_s:
            out["wait_s"] = round(elapsed, 2)
            out["outcome"] = "stale_timeout" if (has_vision and was_stale) else "wait_timeout"
            say(f"等待接水超时（{cfg.wait_timeout_s:g} s，{'检测掉线' if (has_vision and was_stale) else '无触发'}），"
                "绝不松爪，放回")
            out["put_back"] = {}
            put_back_fn(arm, out["put_back"])
            return out

    # ---- ③ 松爪 → 等 1 s → 沿 TCP -X 直线后撤 → 回准备位 ----
    if release_trigger not in VALID_RELEASE_TRIGGERS:
        raise RuntimeError(f"非法松爪触发：{release_trigger!r}")
    out["gripper"] = {}
    open_fn(arm, out["gripper"])
    out["released"] = True
    out["release_trigger"] = release_trigger

    if cfg.post_release_wait_s > 0:
        t_rel_start: float | None = None
        while True:
            arm_source.wait_frame(1.0)
            _, _, t_arm_ns = arm_source.sample()
            now = t_arm_ns / 1e9
            if t_rel_start is None:
                t_rel_start = now
            block = pl.motion_blocker(arm.state()["ctrl_state"])
            if block:
                raise RuntimeError(f"松爪后等待时中止：{block}")
            if (now - t_rel_start) >= cfg.post_release_wait_s - 1e-9:
                break

    st_open = arm.state()
    q_open7 = pl.finite7(st_open["cmd_deg"], st_open["meas_deg"])
    if cfg.retreat_m > 0:
        try:
            retreat_path, retreat_info = plan_retreat_path(q_open7, cfg, max_step_deg=max_step_deg)
            out["retreat_plan"] = retreat_info
            say(f"已松爪，沿 {DEFAULT_RETREAT_AXIS} 直线后撤 {cfg.retreat_m * 100:.0f} cm"
                f"（{len(retreat_path)} 拍，J5 最大变化 {retreat_info['j5_delta_max_deg']:.1f}°）")
            retreat_hud = ({"stage": "后撤", "bottle_box": list(bottle_box)} if bottle_box is not None else None)
            sent_retreat = move_segment(
                arm, arm_source, retreat_path, max_step_deg=max_step_deg,
                side_cam=side_cam, detector=detector, hud=retreat_hud,
                log_f=log, log_ctx=log_ctx, phase="handover_retreat",
            )
            out["retreat_beats"] = len(sent_retreat)
        except PlanRejected as e:
            out["retreat_fallback"] = {"reason": e.reason, "detail": e.detail}
            out["retreat_beats"] = 0
            say(f"后撤预校验未通过（{e.reason}：{e.detail}），改为原地直接回准备位")

    out["home"] = {}
    home_fn(arm, out["home"])
    out["outcome"] = "handed"
    say("递交完成：已回到准备位。")
    return out
