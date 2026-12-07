#!/usr/bin/env python3
"""竖抓饮料的定位与规划：纯计算，不碰相机和机械臂。

单位：米、度。坐标系：机械臂底座，X 前、Y 左、Z 上。

- locate：立在支撑面上的瓶子掩码 → 瓶子中轴的 (x, y)，不用深度。
- pick_frames：连拍各帧的定位结果 → 位置中位数。
- PullDetector：递交位上判断人有没有拿住瓶子。
- plan：瓶子位置 → 预抓、抓取、抬起三个姿态的关节角。
"""
import math

import numpy as np

FRAMES = 10                 # 一趟连拍多少帧
MIN_VALID_FRAMES = 6        # pick_frames：有效帧少于它返回 None
MAX_SPREAD_M = 0.01         # pick_frames：各帧位置离中位数最远超过它（1 cm）返回 None
EDGE_MARGIN_PX = 4          # 掩码离画面四边至少这么多像素才算完整入画
BOTTOM_BAND = 0.02          # locate：「掩码最低处」= 掩码高度最低的这么大一段（至少 2 行）
LINE_STEP_M = 0.01          # plan：预抓取点 → 抓取点的直线每 1 cm 求一次逆解
IK_JUMP_DEG = 25.0          # plan：直线上相邻两个逆解的关节角差超过它 = 逆解跳到了另一支
J5_MARGIN_DEG = 5.0         # plan：J5 两端各留的余位，即 |J5| <= 85 度

DEFAULTS = dict(
    drinks=[],                                   # 按键 1、2… 依次对应的饮料：[{name, class}]
    photo_pose_deg=[0, -70, 70, 0, 15, 0],       # 拍照姿态
    deliver_pose_deg=[0, -20, 20, 0, 20, 0],     # 递交位
    tilt_deg=20.0,                               # 夹爪低头角度
    grasp_height_m=0.10,                         # 抓取高度 = 支撑面往上这么多
    bottle_radius_m=0.0285,                      # 瓶半径
    grasp_offset_m=0.040,                        # TCP（两指根部）到瓶子中轴的距离，沿进给方向量
    pregrasp_offset_m=0.09,                      # 预抓取点沿进给方向后退这么多
    lift_height_m=0.05,                          # 夹住后竖直抬起多高
    lift_vel_mps=0.05,                           # 抬起段的末端速度
    lift_acc_mps2=0.5,                           # 抬起段的末端加速度
    support_z_m=0.0,                             # 支撑面在基座系的高度
    base_offset_m=(0.0, 0.0, 0.0),               # 抓取点固定补偿（基座系）
    reach_x_m=(0.36, 0.50),                      # 可抓范围
    reach_y_m=(-0.10, 0.10))


class PlanError(ValueError):
    """瓶子够不到：消息里写明是哪个姿态、什么原因。"""


def settings(cfg):
    """配置的 upright 段补上默认值并校验，返回给 upright.plan / 主程序用的字典；不合法抛 ValueError。"""
    u = {**DEFAULTS, **(cfg.get('upright') or {})}
    classes = [str(c) for c in ((cfg.get('grasp') or {}).get('classes') or [])]
    if not isinstance(u['drinks'], list) or not u['drinks']:
        raise ValueError('upright.drinks must list at least one drink')
    seen = set()
    for drink in u['drinks']:
        if not isinstance(drink, dict) or not drink.get('name') or not drink.get('class'):
            raise ValueError('each entry of upright.drinks needs a name and a class')
        if drink['class'] not in classes:
            raise ValueError(f"upright.drinks class {drink['class']!r} is not in grasp.classes; "
                             'it would never be detected')
        if drink['class'] in seen:
            raise ValueError(f"upright.drinks lists {drink['class']!r} twice")
        seen.add(drink['class'])
    for key in ('photo_pose_deg', 'deliver_pose_deg'):
        pose = np.asarray(u[key], float)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise ValueError(f'upright.{key} must be six joint angles in degrees')
    for key in ('grasp_height_m', 'bottle_radius_m', 'grasp_offset_m', 'pregrasp_offset_m',
                'lift_height_m', 'lift_vel_mps', 'lift_acc_mps2'):
        value = u[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'upright.{key} must be a finite positive number')
    tilt = u['tilt_deg']
    if isinstance(tilt, bool) or not isinstance(tilt, (int, float)) or not np.isfinite(tilt) or not 0 <= tilt < 90:
        raise ValueError('upright.tilt_deg must be in [0, 90)')
    offset = np.asarray(u['base_offset_m'], float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError('upright.base_offset_m must be three finite numbers [dx, dy, dz] in metres')
    if not np.isfinite(u['support_z_m']):
        raise ValueError('upright.support_z_m must be a finite number')
    for key in ('reach_x_m', 'reach_y_m'):
        low, high = np.asarray(u[key], float)
        if not (np.isfinite([low, high]).all() and low < high):
            raise ValueError(f'upright.{key} must be [low, high] with low < high')
    return u


def bottom_point(mask):
    """掩码最低处的中点 (u, v)：最低的 BOTTOM_BAND 那一段（至少 2 行）里像素的平均列，和最低的那一行（行中心）。
    取一段而不只取最低一行：分割掩码的边缘有抖动，一行太容易被带偏。"""
    rows, cols = np.nonzero(mask)
    bottom = int(rows.max())
    band = rows >= bottom - max(2, int(round(BOTTOM_BAND * (bottom - rows.min()))))
    return float(cols[band].mean()), float(bottom)


def locate(mask, K, T_base_camera, support_z, radius):
    """立在支撑面上的瓶子掩码 → 瓶子中轴在基座系的 (x, y)；算不出返回 None。

    不用深度，透明瓶的深度不可靠。掩码最低处的中点沿相机视线延长到支撑面 z = support_z，得到瓶底离相机
    最近的那一点，再沿相机光轴的水平投影往里加一个瓶半径 radius，就是瓶子中轴。
    半径要沿光轴的方向加，不沿这个像素的视线加：画面上的高低只随前方距离变，掩码最低点是瓶底圆沿相机
    前方最近的一点；瓶子偏离光轴时两种方向差出一个角度，按像素视线加会偏出好几毫米。
    K = 相机内参（针孔，不计畸变），T_base_camera = 相机位姿（相机系 → 基座系）。"""
    mask = np.asarray(mask)
    K, T = np.asarray(K, float), np.asarray(T_base_camera, float)
    if mask.ndim != 2 or not mask.any() or K.shape != (3, 3) or T.shape != (4, 4):
        return None
    if not (np.isfinite(K).all() and np.isfinite(T).all() and np.isfinite([support_z, radius]).all()):
        return None
    if abs(K[0, 0]) < 1e-9 or abs(K[1, 1]) < 1e-9:
        return None
    u, v = bottom_point(mask)
    ray = T[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    if abs(ray[2]) < 1e-9:                    # 视线水平，碰不到支撑面
        return None
    scale = (support_z - T[2, 3]) / ray[2]
    if not scale > 0:                         # 交点在相机后面
        return None
    forward, norm = T[:2, 2], float(np.linalg.norm(T[:2, 2]))   # 相机光轴的水平投影
    if norm < 1e-9:                           # 相机竖直朝下，分不出哪边是「往里」
        return None
    axis = T[:3, 3][:2] + scale * ray[:2] + radius * forward / norm
    return axis if np.isfinite(axis).all() else None


def fully_in_image(mask):
    """掩码是否完整入画：离画面四边至少 EDGE_MARGIN_PX 像素。贴着画面边的物体可能被截掉了一截（比如瓶底）。"""
    rows, cols = np.nonzero(mask)
    height, width = mask.shape
    return (cols.min() >= EDGE_MARGIN_PX and rows.min() >= EDGE_MARGIN_PX
            and cols.max() <= width - 1 - EDGE_MARGIN_PX and rows.max() <= height - 1 - EDGE_MARGIN_PX)


def in_reach(xy, cfg):
    """位置（基座系）是否落在可抓范围 reach_x_m × reach_y_m 里。"""
    return (cfg['reach_x_m'][0] <= xy[0] <= cfg['reach_x_m'][1]
            and cfg['reach_y_m'][0] <= xy[1] <= cfg['reach_y_m'][1])


def frame_position(mask, conf, K, T_base_camera, cfg, min_conf):
    """一帧里选中的那一个饮料 → 基座系 (x, y)；这一帧对它无效返回 None。
    有效 = 掩码完整入画、置信度 >= min_conf、位置落在可抓范围内。"""
    if conf < min_conf or not fully_in_image(mask):
        return None
    xy = locate(mask, K, T_base_camera, cfg['support_z_m'], cfg['bottle_radius_m'])
    return None if xy is None or not in_reach(xy, cfg) else xy


def pick_frames(frames):
    """连拍各帧的定位结果（每帧一个 (x, y)，无效帧为 None）→ 有效帧的位置中位数 (x, y)。
    有效帧少于 MIN_VALID_FRAMES，或有一帧离中位数超过 MAX_SPREAD_M，返回 None。"""
    valid = np.asarray([item for item in frames if item is not None], float).reshape(-1, 2)
    if len(valid) < MIN_VALID_FRAMES:
        return None
    center = np.median(valid, axis=0)
    if np.linalg.norm(valid - center, axis=1).max() > MAX_SPREAD_M:
        return None
    return center


class PullDetector:
    """update() 返回 None / "往外拿" / "左右扭"。err = 7 轴「实测角 - 命令角」，和停稳后的基线比。

    往外拿：瓶子被托住，J4 变轻往上弹；左右扭：J5 往任意一边偏。连续 HOLD_N 帧（0.15 秒）就算。"""
    J4_DEG, J5_DEG, HOLD_N = 0.25, 0.25, 3
    TOUCH_DEG, QUIET_N = 0.15, 10                 # 只用来算「碰到罐子」的时刻

    def __init__(self, base_err):
        self.base = np.asarray(base_err, float)
        self.out = self.left = self.right = self.quiet = 0
        self.n, self.touch_n = 0, None

    def update(self, err):
        self.n += 1
        d = np.asarray(err, float) - self.base
        if np.abs(d[3:6]).max() >= self.TOUCH_DEG:
            self.quiet = 0
            if self.touch_n is None:
                self.touch_n = self.n
        else:
            self.quiet += 1
            if self.quiet >= self.QUIET_N:
                self.touch_n = None
        self.out = self.out + 1 if d[4] <= -self.J4_DEG else 0
        self.left = self.left + 1 if d[5] >= self.J5_DEG else 0
        self.right = self.right + 1 if d[5] <= -self.J5_DEG else 0
        if self.out >= self.HOLD_N:
            return "往外拿"
        if max(self.left, self.right) >= self.HOLD_N:
            return "左右扭"
        return None

    def touch_s(self):
        """从碰到罐子到现在的秒数（一帧 0.05 秒）。"""
        return 0.0 if self.touch_n is None else (self.n - self.touch_n + 1) * 0.05


def rotation(yaw, tilt):
    """夹爪在基座系的旋转矩阵（列依次是 TCP 的 x / y / z 轴）。x = 进给方向，水平投影指向瓶子、低头 tilt；
    y = 爪开合方向，水平；z = x × y。等于先绕 +Y 低头 tilt，再绕 +Z 转 yaw。yaw、tilt 用弧度。"""
    into, side = np.array([math.cos(tilt), 0.0, -math.sin(tilt)]), np.array([0.0, 1.0, 0.0])
    turn = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    return turn @ np.column_stack([into, side, np.cross(into, side)])


def quaternion(yaw, tilt):
    """rotation(yaw, tilt) 的四元数 [w, x, y, z] = Rz(yaw) · Ry(tilt)。"""
    half_y, half_t = yaw / 2.0, tilt / 2.0
    c1, s1, c2, s2 = math.cos(half_y), math.sin(half_y), math.cos(half_t), math.sin(half_t)
    return [c1 * c2, -s1 * s2, c1 * s2, s1 * c2]


def plan(x, y, cfg, ik):
    """瓶子中轴 (x, y)（基座系，米）→ 预抓、抓取、抬起三个姿态的关节角。

    抓取点 = 中轴上支撑面往上 grasp_height_m 处，再加固定补偿 base_offset_m。三个姿态共用一个朝向：
    夹爪低头 tilt_deg、正对瓶子。TCP 停在中轴外 grasp_offset_m，预抓取点再沿进给方向后退
    pregrasp_offset_m，抬起 = 抓取姿态竖直上移 lift_height_m。
    ik(pos, quat, seed) 是逆解函数：返回 6 个关节角（度），无解返回 None。
    返回 dict(point, pre, grasp, lift, quat, into, pre_q, grasp_q, lift_q, line_q)：point = 中轴上的抓取点，
    pre / grasp / lift = 三个姿态下 TCP 的位置（米），quat = 共用的姿态 [w, x, y, z]，into = 进给方向，
    line_q = 预抓取点 → 抓取点直线上每 LINE_STEP_M 一个的逆解（首尾就是 pre_q、grasp_q；流式轨迹用）。
    够不到抛 PlanError：逆解无解、逆解在直线上跳到另一支、J5 太靠近限位。"""
    x, y = float(x), float(y)
    if not np.isfinite([x, y]).all():
        raise PlanError(f'瓶子位置 ({x}, {y}) 不是有限数')
    point = np.array([x, y, float(cfg['support_z_m']) + float(cfg['grasp_height_m'])]) \
        + np.asarray(cfg['base_offset_m'], float)
    yaw, tilt = math.atan2(point[1], point[0]), math.radians(cfg['tilt_deg'])
    quat, into = quaternion(yaw, tilt), rotation(yaw, tilt)[:, 0]
    grasp = point - into * float(cfg['grasp_offset_m'])
    pre = grasp - into * float(cfg['pregrasp_offset_m'])
    lift = grasp + np.array([0.0, 0.0, float(cfg['lift_height_m'])])
    seed = np.asarray(cfg['photo_pose_deg'], float)      # 规划时手臂在拍照姿态，逆解从它起步

    def solve(label, pos, seed):
        """一个姿态的逆解；返回 None = 无解。"""
        q = ik([float(v) for v in pos], quat, [float(v) for v in seed])
        if q is None:
            return None
        q = np.asarray(q, float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise PlanError(f'瓶子 ({x:+.3f}, {y:+.3f}) m：{label}的逆解不是 6 个有限的关节角')
        if abs(q[4]) > 90.0 - J5_MARGIN_DEG:
            raise PlanError(f'瓶子 ({x:+.3f}, {y:+.3f}) m 够不到：{label}的 J5 = {q[4]:.1f} 度，'
                            f'离限位不足 {J5_MARGIN_DEG:g} 度')
        return q

    def where(label, pos):
        return f'{label} TCP ({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}) m'

    def unreachable(detail):
        return PlanError(f'瓶子 ({x:+.3f}, {y:+.3f}) m 够不到：{detail}')

    pre_q = solve('预抓取点', pre, seed)
    if pre_q is None:
        raise unreachable(f'{where("预抓取点", pre)} 逆解无解')
    steps = max(1, int(math.ceil(float(cfg['pregrasp_offset_m']) / LINE_STEP_M)))
    line_q = [pre_q]
    for i in range(1, steps + 1):
        label, pos = ('抓取点', grasp) if i == steps else (f'直线上第 {i} 个点', pre + (grasp - pre) * i / steps)
        q = solve(label, pos, line_q[-1])
        if q is None:
            raise unreachable(f'{where(label, pos)} 逆解无解（预抓取点有解）')
        jump = float(np.max(np.abs(q - line_q[-1])))
        if jump > IK_JUMP_DEG:
            raise unreachable(f'{label}的逆解跳到了另一支（和前一个点的关节角差 {jump:.1f} 度）')
        line_q.append(q)
    lift_q = solve('抬起后的点', lift, line_q[-1])
    if lift_q is None:
        raise unreachable(f'{where("抬起后的点", lift)} 逆解无解')
    return dict(point=point, pre=pre, grasp=grasp, lift=lift, quat=quat, into=into,
                pre_q=pre_q, grasp_q=line_q[-1], lift_q=lift_q, line_q=np.array(line_q))
