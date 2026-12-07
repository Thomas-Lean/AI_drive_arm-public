"""竖抓饮料的测试：python -m pytest apps/vision_grasp/tests/test_upright.py -q -s

不连臂、不连相机的三项：
- locate：相机位姿已知，瓶子分别放在左、中、右，按针孔模型造掩码，算回来的位置误差 ≤ 3 mm；
- plan：可抓范围里 6 个点都有解（用仓库 SDK 的真实运动学求逆解），太远的点必须报错；
- PullDetector：回放 tests/data/pull/ 里的采集数据，该触发的触发、不该触发的不触发。

第四项对 --sim 控制器走一遍完整动作：假相机给合成画面、假检测给出掩码、按键脚本选饮料和松爪，
臂和夹爪走真实链路（RpcArm → d1t_sdk → DDS）。要先 source deploy/env.sh sim '' '' sdk，再起仿真控制器
（bash deploy/sim_start.sh）；没起、或当前环境不是 sim 时跳过。不碰真机。
"""
import contextlib
import copy
import csv
import io
import os
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[1]          # 标定根目录
sys.path.insert(0, str(_ROOT))
_SDK = str(_ROOT.parents[1] / 'sdk')                 # 仓库根/sdk（d1t_sdk；同 utils/robot.py 的引导）
if _SDK not in sys.path:
    sys.path.insert(0, _SDK)
import grasp_upright as app
import upright
from d1t_sdk._joint_model import urdf_limits
from d1t_sdk._kinematics import IkParams, Kinematics, from_pose_dict

DATA = Path(__file__).resolve().parent / 'data' / 'pull'
K = np.array([[906.0, 0, 647.4], [0, 905.3, 367.2], [0, 0, 1.]])   # 1280x720 彩色内参
SHAPE = (720, 1280)
RADIUS, HEIGHT = 0.0285, 0.146      # 瓶子的半径和高度（细高罐）
_KIN = Kinematics()                 # 仓库 SDK 的真实运动学（纯计算，不连臂）
_LIMITS = np.array(urdf_limits(), float) * np.deg2rad(1.0)   # URDF 限位（弧度）
NO_KEY = 255                        # waitKey 没有按键（-1 & 0xFF）
COLA = 'red coca cola can'


def drink_config():
    return yaml.safe_load((_ROOT / 'config' / 'drinks.yaml').read_text(encoding='utf-8'))


def camera_pose(position, pitch_deg):
    """相机悬在 position（基座系），光轴沿基座 +X 向下倾 pitch。返回 T_base_camera（相机系 x 右 y 下 z 前）。"""
    a = np.deg2rad(pitch_deg)
    out = np.eye(4)
    out[:3, :3] = np.array([[0.0, -np.sin(a), np.cos(a)], [-1.0, 0.0, 0.0], [0.0, -np.cos(a), -np.sin(a)]])
    out[:3, 3] = position
    return out


def bottle_mask(xy, view, shape=SHAPE):
    """立在支撑面（z = 0）上的圆柱形瓶子的掩码：顶圆、底圆各采样一圈，投影后取凸包填充。
    返回 (掩码, 凸包多边形)。"""
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    ring = np.column_stack((RADIUS * np.cos(theta), RADIUS * np.sin(theta), np.zeros_like(theta)))
    points = np.vstack((ring + [xy[0], xy[1], 0.0], ring + [xy[0], xy[1], HEIGHT]))   # 基座系
    camera = (view[:3, :3].T @ (points - view[:3, 3]).T).T                             # → 相机系
    uv = camera[:, :2] / camera[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)   # (N, 2)：同检测结果的 masks.xy
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(hull * 8).astype(np.int32)], 1, shift=3)   # 顶点按 1/8 像素填，不先取整
    return mask, hull


def ik(pos, quat, seed=None):
    """同 D1Arm.ik 的逆解（纯计算）：返回关节角（度），无解返回 None。"""
    result = _KIN.ik(from_pose_dict(pos, quat=quat), np.deg2rad(seed), _LIMITS[:, 0], _LIMITS[:, 1], IkParams())
    return np.degrees(result.q_rad) if result.success else None


def angle_deg(a, b):
    """两个旋转矩阵之间的夹角（度）。"""
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(a.T @ b)[0])))


class LocateTests(unittest.TestCase):
    def test_left_center_right(self):
        view = camera_pose((0.06, 0.0, 0.27), 33.0)
        spots = (('left', (0.45, 0.10)), ('center', (0.42, 0.0)), ('right', (0.45, -0.10)))
        errors = {}
        for label, truth in spots:
            mask, _ = bottle_mask(truth, view)
            found = upright.locate(mask, K, view, 0.0, RADIUS)
            self.assertIsNotNone(found, label)
            errors[label] = (found - truth) * 1000
            print(f'\n[locate {label}] truth ({truth[0]:.3f}, {truth[1]:+.3f}) -> found ({found[0]:.4f}, {found[1]:+.4f}), '
                  f'error ({errors[label][0]:+.2f}, {errors[label][1]:+.2f}) mm, |e| {np.linalg.norm(errors[label]):.2f} mm')
        for label, error in errors.items():
            self.assertLessEqual(np.linalg.norm(error), 3.0, f'{label}: {error.round(2).tolist()} mm')
        # 算不出的情况返回 None：空掩码；视线碰不到支撑面（相机在支撑面以下往上看）
        self.assertIsNone(upright.locate(np.zeros(SHAPE, np.uint8), K, view, 0.0, RADIUS))
        self.assertIsNone(upright.locate(mask, K, camera_pose((0.06, 0.0, -0.27), 33.0), 0.0, RADIUS))


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.cfg = upright.settings(drink_config())

    def test_grid_solves_and_far_point_is_refused(self):
        for x in (0.36, 0.50):
            for y in (-0.10, 0.0, 0.10):
                plan = upright.plan(x, y, self.cfg, ik)
                wanted = from_pose_dict([0, 0, 0], quat=plan['quat'])[:3, :3]
                np.testing.assert_allclose(wanted[:, 0], plan['into'], atol=1e-9)        # 四元数和进给方向是同一个姿态
                self.assertAlmostEqual(float(wanted[2, 0]), -np.sin(np.deg2rad(self.cfg['tilt_deg'])), places=9)
                for q, pos in ((plan['pre_q'], plan['pre']), (plan['grasp_q'], plan['grasp']),
                               (plan['lift_q'], plan['lift'])):
                    pose = _KIN.fk(np.deg2rad(q))        # 逆解回代：三个姿态的位置、朝向都对得上
                    np.testing.assert_allclose(pose[:3, 3], pos, atol=0.001)
                    self.assertLessEqual(angle_deg(pose[:3, :3], wanted), 0.5)
                np.testing.assert_allclose(plan['lift'] - plan['grasp'], [0.0, 0.0, self.cfg['lift_height_m']])   # 抬起是竖直的
                step = float(np.abs(np.diff(plan['line_q'], axis=0)).max())
                self.assertLessEqual(step, upright.IK_JUMP_DEG)                           # 直线上的逆解连续
                np.testing.assert_allclose(plan['line_q'][0], plan['pre_q'])
                np.testing.assert_allclose(plan['line_q'][-1], plan['grasp_q'])
                print(f'\n[plan] ({x:.2f}, {y:+.2f}): pre_q {np.round(plan["pre_q"], 1).tolist()}, '
                      f'grasp_q {np.round(plan["grasp_q"], 1).tolist()}, lift_q {np.round(plan["lift_q"], 1).tolist()} | '
                      f'grasp TCP ({plan["grasp"][0]:+.3f}, {plan["grasp"][1]:+.3f}, {plan["grasp"][2]:.3f}) m | '
                      f'{len(plan["line_q"])} IK points on the line, largest step {step:.2f} deg, max |J5| '
                      f'{np.abs(plan["line_q"][:, 4]).max():.1f} deg')
        with self.assertRaises(upright.PlanError) as caught:
            upright.plan(0.80, 0.0, self.cfg, ik)
        print('\n[plan] (0.80, +0.00) -> PlanError:', caught.exception)


class PullDetectorReplayTests(unittest.TestCase):
    """回放采集数据：tests/data/pull/pull-NN-*.csv 是「不碰 / 轻握 / 往外拿 / 往下拽 / 碰一下」那一组，
    twist-NN.csv 是「左右扭」那一组（文件名只留序号，以本用例的预期为准）。"""

    EXPECTED = dict(pull={'08-pull_out': '往外拿', '09-pull_out': '往外拿', '10-pull_out': '往外拿',
                          '11-pull_down': '左右扭'},
                    twist={f'{index:02d}': '左右扭' for index in range(2, 8)})

    @staticmethod
    def load(path):
        rows = list(csv.DictReader(open(path, encoding='utf-8')))

        def column(key):
            return np.array([[float(row[f'j{j}_{key}']) for j in range(7)] for row in rows])
        return column('current_ma'), column('meas_deg') - column('cmd_deg')

    def replay(self, paths, base):
        """逐帧回放，返回 {文件名: 第一次触发的动作或 None}。"""
        out = {}
        for path in paths:
            _current, error = self.load(path)
            detector, hit = upright.PullDetector(base), None
            for err in error:
                hit = detector.update(err)
                if hit:
                    break
            out[path.stem] = (hit, detector.touch_s() if hit else None)
        return out

    def test_recorded_pulls(self):
        pulls, twists = sorted(DATA.glob('pull-*.csv')), sorted(DATA.glob('twist-*.csv'))
        self.assertEqual((len(pulls), len(twists)), (17, 7))
        still = [path for path in pulls if path.stem.endswith('-still')]          # 基线 = 3 条 still 的中位数
        self.assertEqual(len(still), 3)
        first = self.replay(pulls, np.median(np.vstack([self.load(path)[1] for path in still]), axis=0))
        second = self.replay(twists, np.median(self.load(twists[0])[1], axis=0))  # 基线 = 第 1 条（不碰）的中位数
        for name, (hit, touch_s) in {**first, **second}.items():
            print(f'\n[replay] {name}: ' + (f'{hit}，碰到后 {touch_s:.2f} 秒' if hit else '不触发'))
        for group, result in (('pull', first), ('twist', second)):
            fired = {name[len(group) + 1:] for name, (hit, _) in result.items() if hit}
            self.assertEqual(fired, set(self.EXPECTED[group]), group)
            for name, (hit, _) in result.items():
                if hit:
                    self.assertEqual(hit, self.EXPECTED[group][name[len(group) + 1:]], name)


def sim_environment():
    """是不是安全的仿真环境：DDS 角色是 sim、对端是本机，而且本机正好有一个带 --sim 的控制器在跑。
    是，返回它的命令行；不是返回 None（对端可能是真臂，或者根本没控制器）。
    控制器按进程名精确找（pgrep -x，同 deploy/sim_start.sh）：命令行里提到这个名字的别的进程不算。"""
    if not os.environ.get('D1T_ENV', '').startswith('sim ') or '127.0.0.1' not in os.environ.get('CYCLONEDDS_URI', ''):
        return None
    listing = subprocess.run(['pgrep', '-ax', 'd1t_arm_ctrl'], capture_output=True, text=True).stdout
    lines = listing.splitlines()
    return lines[0] if len(lines) == 1 and '--sim' in lines[0] else None


@unittest.skipUnless(sim_environment(), "no --sim controller on this machine: "
                                         "source deploy/env.sh sim '' '' sdk, then bash deploy/sim_start.sh")
class SimFullCycleTests(unittest.TestCase):
    def test_pick_and_deliver_against_sim_controller(self):
        controller = sim_environment()
        if controller is None:            # 导入时还在、轮到它跑的时候没了：不跑动作
            self.skipTest('the --sim controller is no longer running')
        print('\n[sim] controller:', controller.strip())
        cfg = drink_config()
        photo = np.asarray(cfg['upright']['photo_pose_deg'], float)
        eye = np.linalg.inv(_KIN.fk(np.deg2rad(photo))) @ camera_pose((0.06, 0.0, 0.27), 33.0)   # 相机相对 TCP
        truth = (0.42, 0.0)                       # 瓶子（可乐罐）立在基座系的位置
        mask, hull = bottle_mask(truth, camera_pose((0.06, 0.0, 0.27), 33.0))
        image = np.full(SHAPE + (3,), 160, np.uint8)
        image[mask > 0] = (0, 0, 200)

        class FakeCamera:
            """假相机：每次取帧给同一张画面。"""

            def __init__(self):
                self.k, self.frames = K.copy(), 0

            def frame(self):
                self.frames += 1
                return image.copy()

            def close(self):
                pass

        def fake_ultralytics():
            class Tensor:
                def __init__(self, value):
                    self.value = value

                def cpu(self):
                    return self

                def numpy(self):
                    return np.array(self.value)

            class Boxes:
                xyxy = [Tensor([float(hull[:, 0].min()), float(hull[:, 1].min()),
                                float(hull[:, 0].max()), float(hull[:, 1].max())])]
                conf, cls = [0.9], [0]

                def __len__(self):
                    return 1

            class YOLO:
                names = {0: COLA}

                def __init__(self, path):
                    pass

                def set_classes(self, classes):
                    pass

                def predict(self, frame, **kw):
                    return [types.SimpleNamespace(names={0: COLA}, boxes=Boxes(),
                                                  masks=types.SimpleNamespace(xy=[hull]))]

            module = types.ModuleType('ultralytics')
            module.YOLO = YOLO
            return module

        class Tap(io.StringIO):
            """收住程序的输出，记下这一趟走到哪一步了。"""

            MARKS = (('released', '松爪：'), ('failed', 'FAILED'), ('lost', '没定位到'),
                     ('refused', '够不到'), ('missed', '抓空（'))     # 汇总行「抓空 0 次」不算：只认抓空的那条日志

            def __init__(self):
                super().__init__()
                self.flags = set()

            def write(self, text):
                for flag, mark in self.MARKS:
                    if mark in text:
                        self.flags.add(flag)
                return super().write(text)

        real_rpc, arms, tap, camera, offered, started = app.RpcArm, [], Tap(), FakeCamera(), [], time.monotonic()

        def wait_key(ms=1):
            """按键脚本：在拍照姿态时按 1 选可乐；之后（递交位等人拿时）一直按 r；这一趟有了结果就按 q。"""
            if tap.flags or time.monotonic() - started > 240:
                return ord('q')
            if arms and np.abs(np.asarray(arms[0].arm.state()['q_deg']) - photo).max() <= 3.0:
                offered.append(1)
                return ord('1')
            return ord('r') if offered else NO_KEY

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'config').mkdir()
            (root / 'models').mkdir()
            (root / 'models' / 'yoloe-26s-seg.pt').write_bytes(b'')   # 主程序要求权重文件在：拿个空文件顶替
            local = copy.deepcopy(cfg)
            local['grasp']['device'] = 'cpu'
            config = root / 'config' / 'drinks.yaml'
            config.write_text(yaml.safe_dump(local, allow_unicode=True), encoding='utf-8')
            np.savez(root / 'config' / 'hand_eye_charuco.npz', T_tcp_camera=eye)
            with patch.dict('sys.modules', {'ultralytics': fake_ultralytics()}), \
                    patch.object(app, 'open_camera', return_value=camera), \
                    patch.object(app, 'RpcArm', side_effect=lambda robot: arms.append(real_rpc(robot)) or arms[-1]), \
                    patch.object(cv2, 'namedWindow'), patch.object(cv2, 'resizeWindow'), \
                    patch.object(cv2, 'imshow'), patch.object(cv2, 'waitKey', side_effect=wait_key), \
                    patch.object(cv2, 'getWindowProperty', return_value=1), \
                    patch.object(cv2, 'destroyAllWindows'), contextlib.redirect_stdout(tap):
                code = app.main(['--config', str(config)])
        out = tap.getvalue()
        print('\n---------- program output ----------\n' + out + '---------- end ----------')
        self.assertEqual(code, 0, out)
        self.assertTrue({'released'}.issubset(tap.flags), out)
        self.assertTrue({'failed', 'lost', 'refused', 'missed'}.isdisjoint(tap.flags), out)
        self.assertEqual(len(arms), 1)
        final = arms[0].arm.state()
        self.assertLessEqual(np.abs(np.asarray(final['q_deg']) - photo).max(), 3.0)   # 回到拍照姿态
        self.assertGreaterEqual(final['gripper_mm'], app.OPEN_MM - 5)                 # 夹爪是张开的
        located = re.search(r'位置中位数 \(([+-]\d+\.\d+), ([+-]\d+\.\d+)\) m', out)
        self.assertIsNotNone(located, out)
        np.testing.assert_allclose([float(located[1]), float(located[2])], truth, atol=0.005)   # 定位对了
        marks = ['帧有效', '预抓取点', 'Holding at the stopped angle', '请拿', '松爪：按 r', '回到拍照姿态', '退出']
        positions = [out.index(mark) for mark in marks if mark in out]   # 每一步都走到了，顺序也对
        self.assertEqual(len(positions), len(marks), out)
        self.assertEqual(positions, sorted(positions), out)
        print(f'\n[sim] final joints {np.round(final["q_deg"], 2).tolist()}, gripper {final["gripper_mm"]:.1f} mm, '
              f'{camera.frames} frames from the fake camera, {time.monotonic() - started:.1f} s')
