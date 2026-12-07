#!/usr/bin/env python3
"""竖抓饮料：按数字键选一种饮料，机械臂把立在桌上的那一瓶抓起来，递到手上松开。

流程：走到拍照姿态、张开夹爪 → 连拍 10 帧定位瓶子 → 夹爪低头、正对瓶子，走到预抓取点，沿夹爪方向
直线伸进去 → 闭爪；抓空就张开、退回拍照姿态 → 竖直抬起，走到递交位 → 停稳后采 1 秒基线，提示「请拿」；
人往外拿或左右扭，机械臂感觉到就松爪，等 2 秒回拍照姿态。
按键：1 / 2 / 3 选饮料（配置 upright.drinks 的顺序），r 松爪（备用），q 退出（夹着东西时等松爪、
回到拍照姿态再退出）。移动途中不检测松爪，到递交位停稳才开始。
定位、规划、松爪判定在 upright；闭爪、抓空判断、流式轨迹、画面文字复用 grasp_yolo，不改它。
配置：config/drinks.yaml 的 grasp 段（模型、检测词、抓取速度）和 upright 段。

用法：先 source deploy/env.sh real <网卡>，再
  python3 apps/vision_grasp/grasp_upright.py --config apps/vision_grasp/config/drinks.yaml
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_yolo as grasp  # noqa: E402
import upright  # noqa: E402
from d1t_sdk._joint_model import urdf_limits  # noqa: E402  (utils.robot 已把 sdk/ 加进 sys.path)
from handeye import RobotFault, RpcArm, load_config, log, pose_matrix  # noqa: E402
from utils.device import resolve_device  # noqa: E402
from utils.paths import data_root, ensure_text_encoder, resolve_model  # noqa: E402

WINDOW = 'Upright grasp  1/2/3: drink  r: release  q: quit'
OPEN_MM = 70                   # 夹爪张口（全开）：拍照前张开到它，松爪也开到它
INFER_EVERY = 3                # 实时画面每几帧推理一次，其余帧沿用上一帧的标注
CLOSE_SETTLE_FRAMES = 20         # 闭爪命令到底后再等几帧（1 秒）看是否碰到，没碰到算抓空
CLOSE_END_MM = 20.0             # 流式闭爪的命令终点：放远，软瓶捏扁后命令仍能超前、控制器判出碰到；合到这里还没碰到 = 抓空
RELEASE_WAIT_S = 2.0           # 松爪后等这么久再回拍照姿态
WARN_C = 43                    # 夹爪到了这个温度提示一句
QUIT_KEYS, RELEASE_KEYS = (ord('q'), ord('Q'), 27), (ord('r'), ord('R'))


def sample(arm):
    arm.wait_frame(1.0)
    st = arm.state()
    return st, st["current_ma"], np.subtract(st["meas_deg"], st["cmd_deg"])


def baseline(arm, n=20):
    rows = [sample(arm)[1:] for _ in range(n)]
    return np.median([r[0] for r in rows], 0), np.median([r[1] for r in rows], 0)


def open_now(arm):
    """马上张开。arm.gripper() 从命令角（比手指实际位置更闭合）起步，手指要等约 1.3 秒才动；
    这里第一帧就越过夹紧锁定角 3.5 度的解锁线，之后每帧 1 度（20 度/秒）。"""
    from d1t_sdk._joint_model import gripper_mm_to_deg
    st, end = arm.state(), gripper_mm_to_deg(OPEN_MM)
    cmd = st["cmd_deg"]
    j6 = max(cmd[6] + 4.0, st["meas_deg"][6] + 1.5)
    arm.stream_start()
    try:
        while True:
            arm.stream_joints(cmd[:6], j6_deg=min(j6, end))
            arm.wait_frame()
            if j6 >= end:
                break
            j6 += 1.0
    finally:
        arm.stream_stop()


def close_now(arm, close_mm):
    """流式闭爪，碰到就停。grasp_yolo.close_and_lock 要等阻塞的 gripper() 整条走完、再等稳定、
    再发一次锁定角，实测约 4 秒；这里从实测角起每帧合 1 度（20 度/秒，同 gripper() 限速），
    控制器报 j6_contact（碰到即锁）就停，J6 留在控制器的锁定角上。
    命令合到 close_mm 后再等 CLOSE_SETTLE_FRAMES 帧仍没碰到 = 抓空：张开并抛 GraspMiss。
    返回锁住时的开口（mm）。"""
    from d1t_sdk._joint_model import gripper_mm_to_deg
    st = arm.state()
    end = gripper_mm_to_deg(close_mm)
    j6 = st["meas_deg"][6]
    q6 = st["cmd_deg"][:6]
    log(f'流式闭爪到 {close_mm:.1f} mm（碰到即停）')
    t0 = time.monotonic()
    left = CLOSE_SETTLE_FRAMES
    arm.stream_start()
    try:
        while True:
            j6 = max(j6 - 1.0, end)
            arm.stream_joints(q6, j6_deg=j6)
            arm.wait_frame()
            st = arm.state()
            if st["j6_contact"]:
                arm.stream_joints(q6, j6_deg=st["cmd_deg"][6])   # 流式目标换成控制器的锁定角
                arm.wait_frame()
                break
            if j6 <= end:
                left -= 1
                if left <= 0:
                    break
    finally:
        arm.stream_stop()
    mm = arm.state()["gripper_mm"]
    if not st["j6_contact"]:
        open_now(arm)
        raise grasp.GraspMiss(f'合到 {mm:.1f} mm 还没碰到东西；已张开')
    log(f'碰到并锁住：{mm:.1f} mm，用时 {time.monotonic() - t0:.2f} 秒')
    return mm


class Camera:
    """RealSense 彩色流。定位不用深度，只开彩色；k 是彩色内参（针孔，不计畸变，同 grasp_yolo）。"""

    def __init__(self, cfg):
        import pyrealsense2 as rs  # 延迟导入
        self.rs, self.cfg = rs, cfg
        self.pipeline = rs.pipeline()
        config = rs.config()
        if cfg['serial']:
            config.enable_device(cfg['serial'])
        config.enable_stream(rs.stream.color, cfg['width'], cfg['height'], rs.format.bgr8, cfg['fps'])
        self.started = False
        try:
            profile = self.pipeline.start(config)
            self.started = True
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.]])
            for _ in range(cfg['warmup_frames']):  # 预热：曝光稳定 + 丢弃过渡帧
                self.frame()
        except BaseException:
            self.close()
            raise

    def frame(self):
        """取一帧彩色图（BGR）。"""
        f = self.pipeline.wait_for_frames(self.cfg['frame_timeout_ms']).get_color_frame()
        if not f:
            raise RuntimeError('No RealSense color frame')
        return np.asanyarray(f.get_data()).copy()

    def close(self):
        if self.started:
            self.pipeline.stop()
            self.started = False


def open_camera(cfg):
    return Camera(cfg)


def xyz(pos):
    return '(' + ', '.join(f'{v:+.3f}' for v in pos) + ') m'


class Session:
    """一次运行里的相机、检测、按键、画面，和一趟「选饮料 → 抓 → 递 → 松」的动作顺序。"""

    def __init__(self, arm, camera, model, cfg, g, u, t_tcp_camera):
        self.arm, self.camera, self.model = arm, camera, model
        self.robot, self.u, self.t_tcp_camera = cfg['robot'], u, t_tcp_camera
        self.g = {**g, 'gripper_open_mm': OPEN_MM}     # 这个程序只认全开 70 mm 的张口
        self.classes = [str(c) for c in (g.get('classes') or [])]
        self.photo = [float(v) for v in u['photo_pose_deg']]
        self.deliver_pose = [float(v) for v in u['deliver_pose_deg']]
        self.quit = False                 # 按过 q / Esc：等夹爪张开、手臂回到拍照姿态再退出
        self.phase = 'warm'               # warm = 预热；select = 等按键；busy = 动作进行中；deliver = 在递交位等人拿
        self.frame = None                 # 最近一帧原图；动作进行中画面停在它上面
        self.hits = []                    # 最近一帧的检测结果
        self.selected = None              # 这一趟选中的饮料的检测词
        self.note = None                  # 画面底部的一行说明 (中文, 英文退路)
        self.count = dict(delivered=0, missed=0)

    # ---------- 按键 ----------

    def poll(self):
        """取一次按键（没有返回 0），顺手处理窗口事件。q / Esc 只记下来，由调用方挑安全的时机执行。"""
        try:
            key = cv2.waitKey(1) & 0xFF
        except cv2.error:                 # 窗口已经没了
            return 0
        if key in QUIT_KEYS:
            self.quit = True
        return key

    def pump(self):
        """阻塞等待期间每拍调一次：处理窗口事件（不然桌面认为窗口没响应）。"""
        self.poll()

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.pump()
            time.sleep(0.05)

    # ---------- 画面 ----------

    def banner_lines(self, scale):
        """顶部横幅的三行字 (中文, 英文退路, 字号, BGR 颜色)：状态、按键、图例。"""
        zh = '  '.join(f'{index} {drink["name"]}' for index, drink in enumerate(self.u['drinks'], 1))
        en = '  '.join(f'{index} {drink["class"]}' for index, drink in enumerate(self.u['drinks'], 1))
        status = (('请拿：往外拿，或者左右扭一下', 'take it: pull outwards or twist', (255, 255, 255))
                  if self.phase == 'deliver' else
                  ('执行中', 'RUNNING', (255, 255, 0)) if self.phase == 'busy' else
                  ('预热中', 'warming up', (255, 255, 0)) if self.phase == 'warm' else
                  ('按数字键选饮料', 'press a number to pick a drink', (0, 255, 0)))
        if self.phase == 'deliver':
            keys = ('R 松爪　　Q 松爪并退出', 'r release    q release and quit')
        elif self.phase == 'busy':
            keys = (f'{zh}　　Q 退出（回到拍照姿态后）', f'{en}    q quit (after the arm is back)')
        else:
            keys = (f'{zh}　　Q 退出', f'{en}    q quit')
        held = self.phase == 'deliver'    # 夹着东西等人的横幅是橙色底，字都用白色
        legend = ('图例：绿框 位置有效　橙框 没完整入画或够不到　白框 没选的饮料　红点 瓶底定位点',
                  'green: located    orange: cut off or out of reach    '
                  'white: other drinks    red dot: bottle bottom')
        return [(status[0], status[1], grasp._px(34, scale), status[2]),
                (keys[0], keys[1], grasp._px(24, scale), (255, 255, 255) if held else (255, 255, 0)),
                (legend[0], legend[1], grasp._px(16, scale), (255, 255, 255) if held else (200, 200, 200))]

    def draw_hit(self, image, overlay, hit, scale):
        """一个检测：框、瓶底定位的红点、标签（基座系位置，或这一帧为什么无效）。
        选中的饮料：绿框 = 这一帧位置有效，橙框 = 无效；没选的饮料白框。"""
        chosen = self.selected is not None and hit['name'] == self.selected
        color = ((0, 255, 0) if hit['xy'] is not None else (0, 165, 255)) if chosen else (255, 255, 255)
        cv2.polylines(image, [np.round(hit['rect']).astype(np.int32)], True, color, 2)
        if hit['xy'] is not None:
            u, v = upright.bottom_point(hit['mask'])
            cv2.circle(image, (int(round(u)), int(round(v))), 4, (0, 0, 255), -1)
        size, yellow = grasp._px(18, scale), (0, 255, 255)
        head = f"{hit['name']} {hit['conf']:.2f}"
        second = (('没完整入画或够不到', 'cut off or out of reach') if hit['xy'] is None else
                  (f'基座系 {xyz(hit["xy"])}', f'base {xyz(hit["xy"])}'))
        lines = [(head, head, size, color), (*second, size, yellow)]
        pad = grasp._px(6, scale)
        y = int(round(float(hit['rect'][:, 1].min()))) - grasp.Overlay.block_height(lines, pad) - 4
        if y < grasp.banner_height(scale):    # 横幅占着上方：标签放到框下面
            y = max(int(round(float(hit['rect'][:, 1].max()))) + 4, grasp.banner_height(scale))
        overlay.block(lines, int(round(float(hit['rect'][:, 0].min()))), y, pad=pad)

    def show(self, phase=None):
        """把最近一帧按当前阶段画出来；给了 phase 就先换阶段。"""
        if phase is not None:
            self.phase = phase
        if self.frame is None:
            return
        image = self.frame.copy()
        height, width = image.shape[:2]
        scale = height / 720.0               # 字号按 720p 标，随画面高度缩放
        overlay = grasp.Overlay(height, width)
        overlay.block(self.banner_lines(scale), 0, 0, pad=grasp._px(10, scale),
                      bg=(0, 80, 200, 160) if self.phase == 'deliver' else (0, 0, 0, 150), full_width=True)
        for hit in self.hits:
            self.draw_hit(image, overlay, hit, scale)
        if self.note is not None:
            overlay.block([(*self.note, grasp._px(22, scale), (120, 255, 140))],
                          grasp._px(10, scale), 'bottom', pad=grasp._px(6, scale))
        overlay.render(image)
        try:
            cv2.imshow(WINDOW, image)
        except cv2.error:                     # 窗口已经关了
            pass

    # ---------- 检测 ----------

    def camera_pose(self):
        """相机在基座系的位姿：按实测关节角做正解，再乘手眼标定结果。"""
        state = self.arm.state()
        return pose_matrix(self.arm.call('fk', q=state['q_deg'])['pose']) @ self.t_tcp_camera

    def detect(self, image, allowed, view):
        """一帧的检测结果：只留 allowed 里的类别，每个都算出掩码和基座系位置（这一帧无效为 None）。"""
        results = self.model.predict(image, verbose=False, device=self.g['device'],
                                     conf=self.g['conf'], iou=self.g['iou'])
        hits = []
        for name, conf, _box, rect, contour in grasp.detections(results, image.shape, allowed):
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.rint(8.0 * (rect if contour is None else contour)).astype(np.int32)], 1, shift=3)
            hits.append(dict(name=name, conf=conf, rect=rect, mask=mask,
                             xy=upright.frame_position(mask, conf, self.camera.k, view, self.u, self.g['conf'])))
        return hits

    def ik(self, pos, quat, seed):
        """给 upright.plan 的逆解函数：无解返回 None，其余故障照常抛出。"""
        try:
            reply = self.arm.call('ik', pose=dict(pos=pos, quat=quat), seed=seed)
        except RobotFault as exc:
            if str(exc).startswith('ik no solution'):
                return None
            raise
        return reply['q_deg']

    # ---------- 动作顺序 ----------

    def locate_burst(self):
        """连拍 FRAMES 帧定位选中的饮料。先把帧取齐再逐帧检测，帧与帧之间才是连着的。
        返回各帧的位置（无效帧为 None）；最后一帧的检测结果留在画面上。"""
        images = [self.camera.frame() for _ in range(upright.FRAMES)]
        view = self.camera_pose()
        frames = []
        for image in images:
            hits = self.detect(image, [self.selected], view)
            best = max((hit for hit in hits if hit['xy'] is not None), key=lambda hit: hit['conf'], default=None)
            frames.append(None if best is None else best['xy'])
        self.frame, self.hits = images[-1], hits
        self.show()
        return frames

    def back_to_photo(self):
        self.arm.move(self.photo, self.robot['approach_vel_dps'], self.pump)
        log('回到拍照姿态')

    def deliver(self, index):
        """一趟：连拍定位 → 预抓取点 → 直线进给 → 闭爪 → 抬起 → 递交位 → 松爪 → 回拍照姿态。
        没定位到、够不到、抓空都不算故障：说明原因，张开夹爪回到拍照姿态。返回这一趟有没有递出去。"""
        drink = self.u['drinks'][index]
        name = drink['name']
        self.selected, self.note = drink['class'], None
        frames = self.locate_burst()
        count = sum(item is not None for item in frames)
        spot = upright.pick_frames(frames)
        if spot is None:
            why = (f'有效帧只有 {count}/{len(frames)} 帧（至少 {upright.MIN_VALID_FRAMES} 帧）'
                   if count < upright.MIN_VALID_FRAMES else
                   f'各帧位置散开超过 {upright.MAX_SPREAD_M * 100:.0f} cm')
            log(f'{name}：没定位到，{why}；再按一次数字键')
            self.note = (f'{name}：没定位到', f'{name}: not located')
            return False
        spread = max(np.linalg.norm(item - spot) for item in frames if item is not None)
        log(f'{name}：{count}/{len(frames)} 帧有效，位置中位数 {xyz(spot)}，各帧离中位数最远 {spread * 1000:.1f} mm')
        self.note = (f'{name}：位置中位数 {xyz(spot)}', f'{name}: median {xyz(spot)}')
        try:
            plan = upright.plan(spot[0], spot[1], self.u, self.ik)
        except upright.PlanError as exc:
            log(f'{exc}；再按一次数字键')
            return False
        log(f'抓取点 {xyz(plan["point"])}；预抓取点 {xyz(plan["pre"])} → 抓取 {xyz(plan["grasp"])}，'
            f'低头 {self.u["tilt_deg"]:g} 度')

        # 去程：当前位 → 预抓取点（只减速不停）→ 直线到抓取点；回程是它的倒放，一路回拍照姿态
        path = dict(pre=plan['pre'], end=plan['grasp'], quat=plan['quat'],
                    pre_q=plan['pre_q'], end_q=plan['grasp_q'], line_q=plan['line_q'])
        try:
            motion = grasp.plan_stream(self.arm, path, self.g, None, OPEN_MM, home_q=self.photo)
        except (RobotFault, ValueError) as exc:
            log(f'这条流式轨迹规划不出来（{exc}）；不抓，再按一次数字键')
            return False
        log(f'流式轨迹：去程 {motion["approach_s"]:.2f} 秒（{len(motion["approach"])} 帧），'
            f'回程 {motion["retreat_s"]:.2f} 秒')
        self.arm.stream(motion['approach'], pump=self.pump)
        self.arm.wait_arrived(plan['grasp_q'], self.pump)   # 轨迹末尾已减速到停：只判到位容差
        try:
            close_now(self.arm.arm, CLOSE_END_MM)
        except grasp.GraspMiss as exc:
            self.count['missed'] += 1
            log(f'抓空（{exc}）；退回拍照姿态')
            self.note = (f'{name}：抓空', f'{name}: missed')
            self.show()
            self.arm.stream(motion['retreat'], pump=self.pump)   # 夹爪已张开：原路退回
            self.arm.wait_still(self.photo, self.pump)
            log('回到拍照姿态')
            return False

        log(f'竖直抬起 {self.u["lift_height_m"] * 100:.0f} cm，再去递交位')
        self.arm.call('move_l', pose=dict(pos=plan['lift'].tolist(), quat=plan['quat']),
                      vel=self.u['lift_vel_mps'], acc=self.u['lift_acc_mps2'], pump=self.pump)
        self.arm.wait_arrived(plan['lift_q'], self.pump)
        self.arm.move(self.deliver_pose, self.robot['approach_vel_dps'], self.pump)   # 到位并停稳才返回

        # 停稳后才开松爪检测：先采 1 秒基线，再让人拿
        _current, error = baseline(self.arm.arm)
        detector = upright.PullDetector(error)
        log(f'到递交位，基线 1 秒已采（J4 误差 {error[4]:+.2f} 度，J5 误差 {error[5]:+.2f} 度）')
        self.show('deliver')
        log('>>> 请拿：往外拿，或者左右扭一下；按 r 松爪')
        why, warned = None, False
        while why is None:
            key = self.poll()
            state, _current, error = sample(self.arm.arm)
            why = detector.update(error)
            if why is None and (key in RELEASE_KEYS or self.quit):
                why = '按 q' if key not in RELEASE_KEYS else '按 r'
            if not warned and state['temp_c'][6] >= WARN_C:
                warned = True
                log('夹爪热了，托住瓶子按 r 松爪')
        open_now(self.arm.arm)
        self.count['delivered'] += 1
        log(f'松爪：{why}（从碰到瓶子到松爪 {detector.touch_s():.2f} 秒）；等 {RELEASE_WAIT_S:g} 秒回拍照姿态')
        self.note = (f'{name}：已松爪', f'{name}: released')
        self.show()
        self.wait(RELEASE_WAIT_S)
        self.back_to_photo()
        return True


def load_model(config, g, classes):
    """按配置加载检测模型并限定检测词；返回模型对象。"""
    log('Loading YOLO ' + g['model'])
    from ultralytics import YOLO  # Heavy import stays behind the checks in main.
    model = YOLO(g['model'])
    if 'world' in g['model'].lower() or 'yoloe' in g['model'].lower():
        if ensure_text_encoder(config) is None:
            log('WARN: config/mobileclip2_b.ts 不存在，首次 set_classes 将下载 ~240MB')
        model.set_classes(classes)
        log('Open-vocabulary classes: ' + str(classes))
    else:
        known = set(str(v) for v in getattr(model, 'names', {}).values())
        missing = [c for c in classes if c not in known]
        if missing:
            log(f'WARN: not in model vocabulary (never matches): {missing}')
        log('Restricted classes: ' + str(classes))
    return model


def run(arm, camera, model, cfg, g, u, t_tcp_camera):
    """连上臂之后的全部流程。返回退出码。"""
    session = Session(arm, camera, model, cfg, g, u, t_tcp_camera)
    motion_sent = False
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, cfg['camera']['width'], cfg['camera']['height'])
    try:
        session.frame = np.zeros((cfg['camera']['height'], cfg['camera']['width'], 3), np.uint8)
        session.show()                        # 第一次推理可能很慢：先摆一帧「预热中」
        arm.wait_still(pump=session.pump)
        motion_sent = True
        state = arm.state()
        if state.get('gripper_mm') is None or state['gripper_mm'] < OPEN_MM - 5:
            log(f'张开夹爪到 {OPEN_MM} mm')
            arm.call('gripper', mm=OPEN_MM, pump=session.pump)
        arm.move(session.photo, cfg['robot']['approach_vel_dps'], session.pump)
        log('走到拍照姿态；按数字键选饮料')
        session.phase, index = 'select', 0
        while True:
            session.frame = camera.frame()
            index += 1
            if index == 1 or index % INFER_EVERY == 0:
                session.hits = session.detect(session.frame, session.classes, session.camera_pose())
                session.show()
            key = session.poll()
            if session.quit:
                log('退出')
                break
            if key in RELEASE_KEYS:
                log('没夹着东西')
            choice = key - ord('1')
            if 0 <= choice < len(u['drinks']):
                session.show('busy')          # 执行期间画面停在这一帧，窗口保持响应
                session.deliver(choice)
                session.selected, session.phase = None, 'select'   # 回到拍照姿态，重新看画面
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        return grasp.stop(arm, motion_sent, 'Interrupted', 130)
    except (RuntimeError, ValueError) as exc:  # RobotFault、SDK 的错、规划不出来的路径
        return grasp.stop(arm, motion_sent, f'FAILED: {exc}', 2)
    log('结束：递出 {delivered} 次，抓空 {missed} 次'.format(**session.count))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=Path(__file__).resolve().with_name('config') / 'drinks.yaml')
    args = parser.parse_args(argv)
    cfg = load_config(args.config.resolve(), motion=False)
    g = {**grasp.DEFAULTS, **cfg.get('grasp', {})}
    u = upright.settings(cfg)
    g['device'] = resolve_device(g['device'])  # auto → 有 N 卡用 cuda:0，否则 cpu
    g['model'] = str(resolve_model(g['model'], args.config))   # 相对权重路径按标定根目录（models/）解析
    classes = [str(c) for c in (g.get('classes') or [])]
    lims = np.array(urdf_limits())             # 臂模型限位（sdk/arm_model/d1t.json），不另存一份
    for key in ('photo_pose_deg', 'deliver_pose_deg'):
        angles = np.asarray(u[key], float)
        if np.any(angles < lims[:, 0]) or np.any(angles > lims[:, 1]):
            raise ValueError(f'upright.{key} exceeds URDF joint limits')
    result_path = data_root(args.config) / cfg['output']['filename']
    with np.load(result_path, allow_pickle=False) as result:
        t_tcp_camera = result['T_tcp_camera'].copy()
    if not Path(g['model']).is_file():
        raise ValueError(f"YOLO weights not found: {g['model']} (set grasp.model)")

    model = load_model(args.config, g, classes)
    camera = open_camera(cfg['camera'])
    arm = None
    try:
        arm = RpcArm(cfg['robot'])
        return run(arm, camera, model, cfg, g, u, t_tcp_camera)
    finally:
        if arm is not None:
            arm.close()
        camera.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    raise SystemExit(main())
