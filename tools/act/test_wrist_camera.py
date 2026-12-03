#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_wrist_camera — 腕部相机直开（tools/act/wrist_camera.py）的离线测试：不开相机，不要 av / cv2 / turbojpeg。

    python tools/act/test_wrist_camera.py

    找设备   拿一份假的家目录（RealSense 那样一张卡挂 6 个节点）测 find_capture_node 取哪一个、什么时候报错
    取帧线程 把 av、cv2 换成替身，喂带着采集时刻的包：像素处理的顺序、RGB 的通道顺序、积压的旧帧丢不丢
    其余     被占时的报错、av.open 的选项、libturbojpeg 选哪一份、prepare 只设 teleimager 设的那一项
需要 numpy。最后几项用真的 turbojpeg / cv2（没有就跳过）。
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import types
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent / "recorder")):
    if p not in sys.path:
        sys.path.insert(0, p)

import sources  # noqa: E402
import wrist_camera as wc  # noqa: E402

REALSENSE_CARD = "Intel(R) RealSense(TM) Depth Ca (usb-0000:00:14.0-9)"
DEVICES = [("HD webcam: HD webcam (usb-0000:00:14.0-5)", ["/dev/video0", "/dev/video1"]),
           (REALSENSE_CARD, [f"/dev/video{n}" for n in range(2, 8)]),
           ("4K SlimFit Cam (usb-0000:00:14.0-4)", ["/dev/video8", "/dev/video9"])]
# 每个节点能出的格式（照上位机上 v4l2-ctl --list-formats-ext 的样子：彩色节点有 YUYV 848x480 和 RW16，没有 MJPG；
# 元数据节点不出图像）。同 sources.parse_modes 的返回：[(格式, "宽x高", [帧率, …])]
MODES = {"/dev/video0": [("MJPG", "640x480", ["30.000"]), ("YUYV", "640x480", ["30.000"])],
         "/dev/video2": [("Z16", "848x480", ["30.000", "90.000"])],
         "/dev/video4": [("Y8", "848x480", ["30.000", "90.000"])],
         "/dev/video6": [("YUYV", "848x480", ["60.000", "30.000", "15.000", "6.000"]),
                         ("YUYV", "1280x720", ["30.000"]), ("RW16", "1920x1080", ["30.000"])],
         "/dev/video8": [("YUYV", "1920x1080", ["30.000"]), ("YUYV", "848x480", ["30.000"])]}
WANT = (wc.WRIST_PIXEL_FORMAT, wc.WIDTH, wc.HEIGHT, wc.FPS)


def find(name=wc.WRIST_DEVICE_NAME, want=WANT, devices=None, table=None):
    everything = devices or (lambda: DEVICES)
    modes_table = MODES if table is None else table
    return wc.find_capture_node(name, want, devices=everything, modes=lambda dev: list(modes_table.get(dev, [])))


class TestFindCaptureNode(unittest.TestCase):
    def test_picks_the_colour_node_among_six(self):
        """RealSense 一张卡 6 个节点：深度（Z16）、红外（Y8）、彩色，各带一个元数据节点。要的是彩色那个。"""
        self.assertEqual(find(), (REALSENSE_CARD, "/dev/video6"))

    def test_name_match_ignores_case(self):
        self.assertEqual(find("realsense")[1], "/dev/video6")
        self.assertEqual(find("Depth Ca")[1], "/dev/video6")

    def test_no_node_with_that_mode_lists_what_each_node_offers(self):
        with self.assertRaises(RuntimeError) as caught:
            find(want=("MJPG", 848, 480, 30))            # D435i 没有 MJPG
        text = str(caught.exception)
        for part in ("/dev/video2（Z16", "/dev/video4（Y8", "/dev/video6（YUYV", "RW16"):
            self.assertIn(part, text)
        self.assertNotIn("/dev/video3", text)             # 元数据节点不出图像，不列

    def test_frame_rate_must_match_too(self):
        with self.assertRaises(RuntimeError):
            find(want=("YUYV", 848, 480, 90))             # 90 fps 只有深度 / 红外节点有

    def test_two_nodes_offering_the_mode_is_an_error(self):
        table = dict(MODES, **{"/dev/video4": [("Y8", "848x480", ["30.000"]), ("YUYV", "848x480", ["30.000"])]})
        with self.assertRaises(RuntimeError) as caught:
            find(table=table)
        self.assertIn("不止一个节点", str(caught.exception))
        self.assertIn("--wrist-device", str(caught.exception))

    def test_unknown_name_lists_the_devices(self):
        with self.assertRaises(RuntimeError) as caught:
            find("nope")
        self.assertIn("没找到", str(caught.exception))
        self.assertIn("4K SlimFit", str(caught.exception))

    def test_two_cards_with_that_name_is_an_error(self):
        twice = DEVICES + [("RealSense D455 (usb-0000:00:14.0-7)", ["/dev/video20"])]
        with self.assertRaises(RuntimeError) as caught:
            find(devices=lambda: twice)
        self.assertIn("不止一个", str(caught.exception))

    def test_default_name_and_mode_are_what_telerobot_uses(self):
        self.assertEqual(WANT, ("YUYV", 848, 480, 30))
        self.assertEqual(wc.FFMPEG_INPUT_FORMAT[wc.WRIST_PIXEL_FORMAT], "yuyv422")


class TestMessagesAndOptions(unittest.TestCase):
    def test_busy_by_telerobot_says_how_to_get_out(self):
        text = wc.busy_message("/dev/video6", ["917819 /home/user/miniforge3/envs/telerobot/bin/python -u -m teleimager.server"])
        for part in ("/dev/video6", "TeleRobot", "teleimager.server", "--wrist-endpoint", sources.TELEIMAGER_ENDPOINT, "Ctrl-C"):
            self.assertIn(part, text)

    def test_busy_by_someone_else(self):
        text = wc.busy_message("/dev/video6", ["4242 python cam_view.py"])
        self.assertIn("别的进程", text)
        self.assertIn("4242", text)
        self.assertNotIn("TeleRobot", text)

    def test_av_options_match_teleimager(self):
        """teleimager server.py 1847–1851 行：input_format（节点没有 MJPG 就是 yuyv422）、video_size「宽x高」、framerate 字符串。"""
        self.assertEqual(wc.teleimager_options(), {"input_format": "yuyv422", "video_size": "848x480", "framerate": "30"})
        self.assertEqual(wc.teleimager_options("MJPG", 640, 480, 15),
                         {"input_format": "mjpeg", "video_size": "640x480", "framerate": "15"})

    def test_only_one_control_is_set(self):
        self.assertEqual(wc.TELEIMAGER_CONTROLS, {"exposure_dynamic_framerate": 0})


def fake_turbojpeg(record):
    class TurboJPEG:
        def __init__(self, lib_path=None):
            record.append(lib_path)

    module = types.ModuleType("turbojpeg")
    module.TurboJPEG = TurboJPEG
    return module


class TestTurbojpeg(unittest.TestCase):
    def load(self, record, env=None, candidates=()):
        with mock.patch.dict(sys.modules, {"turbojpeg": fake_turbojpeg(record)}), \
                mock.patch.dict(os.environ, env or {}, clear=False), \
                mock.patch.object(wc, "TURBOJPEG_CANDIDATES", candidates):
            handle, path = wc.load_turbojpeg()
        return handle, path

    def test_env_var_wins_when_the_file_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib, other = Path(tmp) / "libturbojpeg.so.0", Path(tmp) / "other.so"
            lib.write_bytes(b"x")
            record = []
            _, path = self.load(record, env={wc.TURBOJPEG_ENV: str(lib)}, candidates=(other,))
        self.assertEqual((path, record), (str(lib), [str(lib)]))

    def test_env_var_pointing_nowhere_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "other.so"
            other.write_bytes(b"x")
            record = []
            _, path = self.load(record, env={wc.TURBOJPEG_ENV: str(Path(tmp) / "missing.so")}, candidates=(other,))
        self.assertEqual((path, record), (str(other), [str(other)]))

    def test_falls_back_to_pyturbojpeg_own_search(self):
        _, path = self.load([])
        self.assertIsNone(path)

    def test_missing_module_tells_how_to_install(self):
        with mock.patch.dict(sys.modules, {"turbojpeg": None}):
            with self.assertRaises(RuntimeError) as caught:
                wc.load_turbojpeg()
        self.assertIn("setup_env.sh", str(caught.exception))


# ---- 取帧线程：av / cv2 用替身 ----
class FakePacket:
    """一包 YUYV：pts = 采集时刻（微秒，单调时钟），比读到它早 age_s 秒；decode() 出一帧 bgr24。"""

    def __init__(self, bgr, age_s, no_frame=False):
        self.pts = (time.monotonic_ns() - int(age_s * 1e9)) // 1000
        self.dts, self.time_base = self.pts, Fraction(1, 1_000_000)
        self.bgr, self.no_frame = bgr, no_frame

    def decode(self):
        return [] if self.no_frame else [types.SimpleNamespace(to_ndarray=lambda format=None, _b=self.bgr: _b)]


class Blob:
    """decode() 出来的「bgr24 数组」：corrupt 的那种编码出来是空字节（解不回来）。"""

    def __init__(self, arr, corrupt=False):
        self.arr, self.corrupt = arr, corrupt

    def tobytes(self):
        return self.arr.tobytes()


class FakeDemux:
    def __init__(self, cam, packets, state):
        self.cam, self.packets, self.state = cam, packets, state

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.packets)
        except StopIteration:
            self.state["exhausted"] = True
            while not self.cam._stop.is_set():          # 包发完了就等 stop()，像相机还在出帧
                time.sleep(0.005)
            raise StopIteration


def fake_av(cam, packets, state, log, shape=(4, 6)):
    """替身 av：记下 av.open 的参数；demux 出给定的包。"""
    module = types.ModuleType("av")
    module.opens = []

    def open_(device, format=None, options=None):
        log.append("open")
        module.opens.append((device, format, options))
        return types.SimpleNamespace(streams=types.SimpleNamespace(video=[object()]),
                                     demux=lambda stream: FakeDemux(cam, packets, state),
                                     close=lambda: log.append("close"))

    module.open = open_
    return module


def fake_cv2(shape=(4, 6)):
    module = types.ModuleType("cv2")
    module.IMREAD_COLOR = 1

    def imdecode(buf, flag):
        return None if not bytes(buf) else np.frombuffer(bytes(buf), np.uint8).reshape(*shape, 3).copy()

    module.imdecode = imdecode
    return module


def run_camera(frames, height=4, width=6):
    """起一个 WristDirectCamera（av / cv2 / turbojpeg 都是替身），喂 frames：[(bgr, age_s)]，bgr 为 None = 这包解不出帧。
    → (cam, av.open 的参数)。"""
    state = {}
    cam = wc.WristDirectCamera(width=width, height=height)
    cam.device, cam.card = "/dev/video6", "(假)"

    class TJ:
        def encode(self, bgr):
            return b"" if getattr(bgr, "corrupt", False) else bgr.tobytes()

    cam.jpeg = (TJ(), "/fake/libturbojpeg.so.0")
    packets = (FakePacket(bgr, age, no_frame=bgr is None) for bgr, age in frames)
    module = fake_av(cam, packets, state, [], shape=(height, width))
    with mock.patch.dict(sys.modules, {"av": module, "cv2": fake_cv2((height, width))}):
        cam.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not state.get("exhausted") and cam.error is None:
            time.sleep(0.01)
        cam.stop()
    if cam.error is not None and not isinstance(cam.error, StopIteration):
        raise cam.error
    return cam, module.opens


def frames():
    return [np.full((4, 6, 3), (10, 20, 200), np.uint8) + k for k in range(8)]     # 每帧一个亮度级，BGR = (10+k, 20, 200)


class TestCaptureThread(unittest.TestCase):
    def test_pixel_path_channel_order_and_stale_frames(self):
        """顺序：packet.decode() → to_ndarray(bgr24) → turbojpeg encode → cv2.imdecode → BGR 转 RGB。
        采集时刻比最近这批落后 0.5 s 的两包是积压的旧帧，丢掉；只旧 30 ms（不到 1.5 个周期）的照常要。"""
        f = frames()
        cam, opens = run_camera([(f[0], 0.0), (f[1], 0.0), (f[2], 0.5), (f[3], 0.5), (f[4], 0.0), (None, 0.0), (f[6], 0.03)])
        self.assertEqual(opens, [("/dev/video6", "v4l2", {"input_format": "yuyv422", "video_size": "6x4", "framerate": "30"})])
        self.assertEqual((cam.size, cam.n_dropped, cam.n_bad, cam._n), ((4, 6), 2, 0, 4))
        pushed = [rgb for _, rgb in cam._ring]
        for rgb, k in zip(pushed, (0, 1, 4, 6)):          # 旧帧 f2、f3 没进缓冲；None 那包没有帧
            np.testing.assert_array_equal(rgb[2, 3], [200 + k, 20 + k, 10 + k])        # BGR (10+k, 20+k, 200+k) → RGB
        self.assertEqual(cam.jpeg_bytes, f[6].nbytes)

    def test_corrupt_jpeg_is_counted_and_skipped(self):
        f = frames()
        cam, _ = run_camera([(Blob(f[0]), 0.0), (Blob(f[1], corrupt=True), 0.0), (Blob(f[2]), 0.0)])
        self.assertEqual((cam.n_bad, cam.n_dropped, cam._n), (1, 0, 2))
        self.assertEqual(cam.latest()[0][2, 3].tolist(), [202, 22, 12])

    def test_first_frame_fixes_the_size_and_later_ones_are_checked(self):
        cam, _ = run_camera([(frames()[0], 0.0)])
        self.assertEqual(cam.size, (4, 6))
        with self.assertRaises(RuntimeError):
            cam._check_size(np.zeros((8, 6, 3), np.uint8))

    def test_describe_mentions_direct_open_and_the_jpeg_step(self):
        cam = wc.WristDirectCamera()
        cam.device, cam.card, cam.jpeg = "/dev/video6", REALSENSE_CARD, (None, "/x/telerobot/lib/libturbojpeg.so.0")
        for part in ("/dev/video6", "直开", "YUYV 848×480@30", "JPEG 85", "RGB", "同 TeleRobot"):
            self.assertIn(part, cam.describe())

    def test_mjpeg_would_be_passed_through(self):
        """节点有 MJPG 时 teleimager 不解不编、原样转发；这里照做（D435i 用不到，别的相机可能用到）。"""
        cam = wc.WristDirectCamera(pixel_format="MJPG", width=6, height=4)
        cam.device, cam.jpeg = "/dev/video0", (None, None)
        payload = np.zeros((4, 6, 3), np.uint8).tobytes()

        class Packet:
            pts, dts, time_base = time.monotonic_ns() // 1000, None, Fraction(1, 1_000_000)

            def __bytes__(self):
                return payload

        container = types.SimpleNamespace(streams=types.SimpleNamespace(video=[object()]), demux=lambda s: iter([Packet()]),
                                          close=lambda: None)
        av = types.ModuleType("av")
        av.open = lambda *a, **k: container
        with mock.patch.dict(sys.modules, {"av": av, "cv2": fake_cv2((4, 6))}), \
                mock.patch.object(wc, "load_turbojpeg", side_effect=AssertionError("MJPG 直通不该再编码")):
            cam.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not cam._n:
                time.sleep(0.01)
            cam.stop()
        self.assertEqual((cam._n, cam.jpeg_bytes), (1, len(payload)))
        self.assertIn("相机自己的 JPEG 原样", cam.describe())


class TestPrepare(unittest.TestCase):
    def prepare(self, users, controls):
        cam = wc.WristDirectCamera()
        set_calls = []
        with mock.patch.object(wc, "find_capture_node", lambda *a, **k: (REALSENSE_CARD, "/dev/video6")), \
                mock.patch.object(sources, "device_users", lambda dev: users), \
                mock.patch.object(sources, "v4l2_controls", lambda dev: controls), \
                mock.patch.object(sources, "v4l2_set", lambda dev, want: set_calls.append(want)), \
                mock.patch.object(wc, "load_turbojpeg", lambda: (object(), "/x/libturbojpeg.so.0")):
            cam.prepare()
        return cam, set_calls

    def test_sets_exactly_what_telerobot_sets(self):
        controls = {"exposure_dynamic_framerate": {"value": 0}, "auto_exposure": {"value": 3}, "gain": {"value": 64}}
        cam, set_calls = self.prepare([], controls)
        self.assertEqual((cam.device, cam.card), ("/dev/video6", REALSENSE_CARD))
        self.assertEqual(set_calls, [{"exposure_dynamic_framerate": 0}])
        self.assertEqual(cam.want, {"exposure_dynamic_framerate": 0})

    def test_control_missing_on_this_camera_is_skipped_like_telerobot(self):
        cam, set_calls = self.prepare([], {"auto_exposure": {"value": 3}})
        self.assertEqual((cam.want, set_calls), ({}, []))

    def test_refuses_when_telerobot_holds_the_camera(self):
        users = ["917819 /home/user/miniforge3/envs/telerobot/bin/python -u -m teleimager.server --config x"]
        with self.assertRaises(RuntimeError) as caught:
            self.prepare(users, {})
        self.assertIn("正被 TeleRobot 占着", str(caught.exception))

    def test_refuses_when_anything_holds_the_camera(self):
        with self.assertRaises(RuntimeError) as caught:
            self.prepare(["4242 python cam_view.py"], {})
        self.assertIn("别的进程", str(caught.exception))

    def test_explicit_device_skips_the_lookup(self):
        cam = wc.WristDirectCamera(device="/dev/video9")
        with mock.patch.object(wc, "find_capture_node", side_effect=AssertionError("不该按名字找")), \
                mock.patch.object(sources, "device_users", lambda dev: []), \
                mock.patch.object(sources, "v4l2_controls", lambda dev: {}), \
                mock.patch.object(wc, "load_turbojpeg", lambda: (object(), None)):
            cam.prepare()
        self.assertEqual((cam.device, cam.card, cam.want), ("/dev/video9", "(按 --wrist-device 指定)", {}))

    def test_verify_controls_resets_once_then_records(self):
        cam = wc.WristDirectCamera()
        cam.device, cam.want = "/dev/video6", {"exposure_dynamic_framerate": 0}
        readings = iter([{"exposure_dynamic_framerate": {"value": 1}},
                         {"exposure_dynamic_framerate": {"value": 0}, "gain": {"value": 64}}])
        setter = mock.Mock(return_value={})
        with mock.patch.object(sources, "v4l2_controls", lambda dev: next(readings)), mock.patch.object(sources, "v4l2_set", setter):
            cam.verify_controls()
        setter.assert_called_once_with("/dev/video6", {"exposure_dynamic_framerate": 0})
        self.assertEqual(cam.controls, {"exposure_dynamic_framerate": 0, "gain": 64})

    def test_verify_controls_fails_when_it_does_not_stick(self):
        cam = wc.WristDirectCamera()
        cam.device, cam.want = "/dev/video6", {"exposure_dynamic_framerate": 0}
        with mock.patch.object(sources, "v4l2_controls", lambda dev: {"exposure_dynamic_framerate": {"value": 1}}), \
                mock.patch.object(sources, "v4l2_set", lambda dev, want: {}):
            with self.assertRaises(RuntimeError) as caught:
                cam.verify_controls()
        self.assertIn("设不住", str(caught.exception))


def _try_real():
    try:
        import cv2  # noqa: F401
        import turbojpeg  # noqa: F401
        return wc.load_turbojpeg()[0] is not None
    except Exception:
        return False


@unittest.skipUnless(_try_real(), "这个环境没有真的 turbojpeg / cv2（要推理环境）")
class TestRealLibraries(unittest.TestCase):
    def test_encode_defaults_and_round_trip(self):
        """真的 turbojpeg + cv2：encode 不给参数 = quality 85、4:2:0（teleimager 就是这么调的）；录制器的 imdecode 解回来
        尺寸不变、误差是 JPEG 的量级。"""
        import cv2

        handle, path = wc.load_turbojpeg()
        yy, xx = np.mgrid[0:480, 0:848]
        rng = np.random.default_rng(0)
        bgr = np.stack([xx * 255 // 848, yy * 255 // 480, (xx + yy) * 255 // 1328], axis=-1).astype(np.int16)   # 平缓的渐变
        bgr = np.clip(bgr + rng.integers(-10, 11, bgr.shape), 0, 255).astype(np.uint8)                            # 加一点传感器噪声
        def round_trip(jpeg_bytes):
            back = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
            return back, float(np.abs(back.astype(int) - bgr.astype(int)).mean())

        jpeg = handle.encode(bgr)
        self.assertEqual(jpeg, handle.encode(bgr, quality=85, jpeg_subsample=1))
        back, err = round_trip(jpeg)
        self.assertEqual((back.shape, back.dtype), (bgr.shape, np.uint8))
        self.assertLess(err, 8.0)                                  # 0–255 上的平均误差：JPEG 有损的那一点（不到 3%）
        self.assertLess(err, round_trip(handle.encode(bgr, quality=75))[1])     # 质量调低，误差变大
        print(f"    libturbojpeg：{path or 'PyTurboJPEG 自己找的'}；{len(jpeg)} 字节 / 帧；JPEG 往返平均误差 {err:.2f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
