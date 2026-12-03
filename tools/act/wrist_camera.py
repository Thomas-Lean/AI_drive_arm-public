#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""wrist_camera — 推理时自己打开腕部 D435i，不再经 TeleRobot。

训练数据里的腕部画面是怎么来的：
    D435i 彩色节点（一类 /dev/video6；只有 YUYV 和 RW16 两种格式，没有 MJPG）
      → teleimager.V4L2Camera（1827 行起）：打开前只设一项 v4l2-ctl --set-ctrl=exposure_dynamic_framerate=0（1843 行，
        设不上也不管），然后 av.open(…, format="v4l2", options={"input_format": "yuyv422", "video_size": "848x480",
        "framerate": "30"})（1847 行）
      → 节点有 MJPG 就把相机给的 JPEG 原样发出去；没有（D435i 就是）就 packet.decode() → to_ndarray(format="bgr24")
        → _turbojpeg.encode(bgr) 再发 ZMQ（1889–1895 行）。PyTurboJPEG 的 encode 默认 quality=85、jpeg_subsample=1（4:2:0）
      → 录制器 sources.TeleimagerCamera：cv2.imdecode → BGR 转 RGB
这里把 teleimager 那一段搬进本进程，后半段照 TeleimagerCamera 的写法，输出同为 uint8[高,宽,3] RGB。
除了那一项，不碰相机的任何控制项：自动曝光、自动白平衡都留在相机默认，和录制时一样。

设备按名字找（默认 RealSense）。RealSense 一张卡在 v4l2-ctl --list-devices 里挂着 6 个节点（深度、红外、彩色，各带一个
元数据节点），所以不看节点序号，看「出图像、并且有 YUYV 848x480 30fps 这一档」的那个；节点号拔插后会变。
"""
from __future__ import annotations

import collections
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent / "recorder"),):
    if p not in sys.path:
        sys.path.insert(0, p)

import sources  # noqa: E402  （录制器的相机基类和 v4l2 小工具：只读复用）

WRIST_DEVICE_NAME = "RealSense"            # v4l2-ctl --list-devices 里 D435i 的卡名：Intel(R) RealSense(TM) Depth Ca
WRIST_PIXEL_FORMAT = "YUYV"                # D435i 彩色节点没有 MJPG；TeleRobot 用它的就是 YUYV
WIDTH, HEIGHT, FPS = sources.WIDTH, sources.HEIGHT, sources.FPS     # 848×480、30：同 TeleRobot config.yaml 的 camera
FFMPEG_INPUT_FORMAT = {"YUYV": "yuyv422", "MJPG": "mjpeg"}          # libav v4l2 采集的 input_format 写法（同 teleimager）
TELEIMAGER_CONTROLS = {"exposure_dynamic_framerate": 0}             # teleimager 打开相机前设的唯一一项
STALE_PERIODS = 1.5                        # 采集时刻比最近这批落后这么多周期 = 积压的旧帧（取帧线程刚才没跟上）
TURBOJPEG_ENV = "TURBOJPEG_LIB"
# TeleRobot 用的那份 libturbojpeg（它的 conda 环境里带的）。先加载它：编码器和训练数据走过的那个是同一份。
TURBOJPEG_CANDIDATES = (Path.home() / "miniforge3" / "envs" / "telerobot" / "lib" / "libturbojpeg.so.0",)


def teleimager_options(pixel_format=WRIST_PIXEL_FORMAT, width=WIDTH, height=HEIGHT, fps=FPS) -> dict:
    """av.open 的选项，和 teleimager.V4L2Camera.__init__ 里写的一一对应。"""
    return {"input_format": FFMPEG_INPUT_FORMAT[pixel_format], "video_size": f"{width}x{height}", "framerate": str(fps)}


def node_modes(device: str) -> list:
    """一个视频节点能出的图像格式 → [(格式, "宽x高", [帧率, …])]；元数据节点这类不出图像的 → []。"""
    text = subprocess.run(["v4l2-ctl", "-d", device, "--list-formats-ext"], capture_output=True, text=True).stdout
    return sources.parse_modes(text)


def find_capture_node(name: str, want: tuple, devices=None, modes=node_modes):
    """按卡名找腕部相机的采集节点 → (卡名, /dev/videoN)。want = (像素格式, 宽, 高, 帧率)。
    同一张卡下可能有好几个视频节点（RealSense：深度 / 红外 / 彩色，各带一个元数据节点）：取「出图像、并且有 want
    这一档」的，恰好一个才行。找不到、或不止一个，都报错并说清每个节点看到了什么。"""
    everything = devices() if devices is not None else sources.list_v4l2_devices()
    hits = [(card, devs) for card, devs in everything if name.lower() in card.lower()]
    if not hits:
        raise RuntimeError(f"没找到名字含「{name}」的视频设备（相机插好了吗？v4l2-ctl --list-devices）。现有："
                           + "；".join(f"{c} → {' '.join(d) or '（没有视频节点）'}" for c, d in everything))
    if len(hits) > 1:
        raise RuntimeError(f"名字含「{name}」的设备不止一个：{[c for c, _ in hits]}；用 --wrist-device 指定 /dev/videoN")
    fmt, width, height, fps = want
    size = f"{width}x{height}"
    card, devs = hits[0]
    offering, seen = [], []
    for dev in devs:
        offers = modes(dev)
        if not offers:
            continue                                   # 不出图像的节点（元数据）
        text = "、".join(f"{f} {s} {'/'.join(r) or '?'} fps" for f, s, r in offers)
        if any(f == fmt and s == size and any(abs(float(rate) - fps) < 0.01 for rate in r) for f, s, r in offers):
            offering.append(dev)
            seen.append(f"{dev} ← 有 {fmt} {size}@{fps:g} fps（{text}）")
        else:
            seen.append(f"{dev}（{text}）")
    if len(offering) == 1:
        return card, offering[0]
    what = f"「{fmt} {size}@{fps:g} fps」"
    if not offering:
        raise RuntimeError(f"{card} 下没有能出 {what} 的节点：" + "；".join(seen)
                           + "（v4l2-ctl -d /dev/videoN --list-formats-ext 看每个节点能出什么）")
    raise RuntimeError(f"{card} 下不止一个节点能出 {what}：{offering}；用 --wrist-device 指定一个")


def busy_message(device: str, users: list) -> str:
    """D435i 被别的进程开着时的报错文字（UVC 设备同一时间只能一个进程出流）。"""
    telerobot = [u for u in users if "teleimager" in u]
    if telerobot:
        return (f"{device} 正被 TeleRobot 占着：{telerobot}。推理不再需要 TeleRobot：先停掉它（在起它的终端按 Ctrl-C，"
                f"或 kill 它的 start.py 进程），或者加 --wrist-endpoint {sources.TELEIMAGER_ENDPOINT} 沿用它的画面")
    return f"{device} 已经被别的进程开着：{users}。先关掉它再推理"


def load_turbojpeg():
    """→ (TurboJPEG 实例, 加载的库路径)。优先用 TeleRobot 加载的那份 libturbojpeg（环境变量 TURBOJPEG_LIB 可以指定），
    都没有就交给 PyTurboJPEG 自己找（库路径记 None）。"""
    try:
        from turbojpeg import TurboJPEG
    except ImportError as e:
        raise RuntimeError("推理环境里没有 PyTurboJPEG（腕部画面要按 TeleRobot 的办法过一遍 JPEG）：先 bash tools/act/setup_env.sh") from e
    explicit = os.environ.get(TURBOJPEG_ENV)
    for path in ([Path(explicit)] if explicit else []) + list(TURBOJPEG_CANDIDATES):
        if path.is_file():
            return TurboJPEG(lib_path=str(path)), str(path)
    return TurboJPEG(), None


class WristDirectCamera(sources.CameraSource):
    """腕部 D435i，本进程直接打开。接口同录制器的两路相机：start() / stop() / latest() / size。
    取帧线程：读到一包 → 打时间戳 → 丢旧帧 → 同 teleimager 的像素处理 → 入缓冲。

    旧帧怎么认：libav 的 v4l2 采集在驱动里排着几个缓冲区，取帧线程卡过之后读到的是积压的旧帧，而读到它的时刻是
    「现在」——不处理就会把旧图当成新图。每包带着内核记的采集时刻（pts，单调时钟），它和读到时刻的差平时是个常数
    （相机 / 驱动给的时间戳可能带固定偏移，所以不和 0 比，只和最近若干帧里的最小值比）：一下大出 STALE_PERIODS 个周期
    以上就是积压的旧帧，丢掉、记进 n_dropped。同录制器 V4L2Camera._read_loop 的规矩（那边拿不到采集时刻，用的是相邻
    两帧的间隔）。"""

    def __init__(self, name="wrist", device=None, device_name=WRIST_DEVICE_NAME, fps=FPS, width=WIDTH, height=HEIGHT,
                 pixel_format=WRIST_PIXEL_FORMAT):
        super().__init__(name)
        self._device, self._device_name, self._fps = device, device_name, int(fps)
        self._width, self._height, self._pixel_format = int(width), int(height), pixel_format
        self.card, self.device = None, None
        self.want, self.controls = {}, {}              # 要设的控制项（prepare 定）；开流后读回的全部控制项
        self.jpeg = None                               # (TurboJPEG, 库路径)
        self.jpeg_bytes = 0                            # 最近一帧 JPEG 的字节数（和经 TeleRobot 的比大小用）
        self.n_bad = 0                                 # 解不出来的帧

    def prepare(self) -> None:
        """找设备、看有没有被占、设 teleimager 设的那一项、备好 JPEG 编码器。放在 start() 之前：这些不对就趁还没开流报。"""
        if self._device is None:
            self.card, self.device = find_capture_node(self._device_name, (self._pixel_format, self._width, self._height, self._fps))
        else:
            self.card, self.device = "(按 --wrist-device 指定)", self._device
        users = sources.device_users(self.device)
        if users:
            raise RuntimeError(busy_message(self.device, users))
        have = sources.v4l2_controls(self.device)
        self.want = {k: v for k, v in TELEIMAGER_CONTROLS.items() if k in have}     # 同 teleimager：这项不存在就算了
        if self.want:
            sources.v4l2_set(self.device, self.want)
        self.jpeg = load_turbojpeg()

    def verify_controls(self) -> None:
        """开流之后读一遍控制项：相机要是在开流时把设过的改回去了，再设一次；把全部控制项的值记到 self.controls
        （写进每次运行的 summary.json）。同 record.lock_side_camera。"""
        have = sources.v4l2_controls(self.device)
        for attempt in (1, 2):
            if all(have.get(k, {}).get("value") == v for k, v in self.want.items()):
                break
            if attempt == 1:
                sources.v4l2_set(self.device, self.want)
                have = sources.v4l2_controls(self.device)
        drift = [k for k, v in self.want.items() if have.get(k, {}).get("value") != v]
        if drift:
            raise RuntimeError(f"{self.device} 上这些控制项设不住：{drift}（读到 "
                               f"{ {n: c.get('value') for n, c in have.items()} }）")
        self.controls = {name: c.get("value") for name, c in have.items()}

    def _run(self) -> None:
        import av
        import cv2
        import numpy as np

        passthrough = self._pixel_format == "MJPG"     # 同 teleimager：相机自己给 JPEG 的就原样用，不再解了重编
        tj = self.jpeg[0]
        container = av.open(self.device, format="v4l2",
                            options=teleimager_options(self._pixel_format, self._width, self._height, self._fps))
        packets = None
        try:
            packets = container.demux(container.streams.video[0])
            offsets = collections.deque(maxlen=sources.RING_FRAMES)   # 「读到时刻 − 采集时刻」，取下包络当基准
            while not self._stop.is_set():
                packet = next(packets)
                t_ns = time.monotonic_ns()
                if packet.pts is not None:
                    off = t_ns - int(packet.pts * packet.time_base * 1e9)
                    if offsets and off - min(offsets) > STALE_PERIODS * self.period_ns:
                        self.n_dropped += 1
                        continue
                    offsets.append(off)
                self._mark("recv", t_ns)
                if passthrough:
                    jpeg = bytes(packet)
                else:
                    frames = packet.decode()
                    if not frames:
                        continue
                    jpeg = tj.encode(frames[0].to_ndarray(format="bgr24"))       # 同 teleimager（默认质量 85、4:2:0）
                bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)   # 同 sources.TeleimagerCamera
                if bgr is None:
                    self.n_bad += 1
                    continue
                self.jpeg_bytes = len(jpeg)
                self._check_size(bgr)
                self._push(np.ascontiguousarray(bgr[..., ::-1]), t_ns)               # BGR → RGB
        finally:
            # 先关 demux 的生成器、再关容器，顺序不能反：生成器还挂着的时候关容器，PyAV 15 在进程退出时偶发段错误
            # 。平时不出事，但推理脚本不能带着这个尾巴退出。
            if packets is not None and callable(getattr(packets, "close", None)):
                packets.close()
            packets = None
            container.close()

    def describe(self) -> str:
        size = f"{self.size[1]}×{self.size[0]}" if self.size else f"{self._width}×{self._height}"
        step = (f"{self._pixel_format} {size}@{self._fps}，相机自己的 JPEG 原样" if self._pixel_format == "MJPG"
                else f"{self._pixel_format} {size}@{self._fps} → bgr24 → JPEG 85")
        lib = f"；libturbojpeg 取自 {Path(self.jpeg[1]).parent}" if self.jpeg and self.jpeg[1] else ""
        return (f"{self.name}：{self.device}（直开，{self.card}；{step} → cv2 解码 → RGB，"
                f"同 TeleRobot 发给录制器的处理{lib}）")


if __name__ == "__main__":
    # 只开相机看几秒：python tools/act/wrist_camera.py [/dev/videoN] [秒数]。不连臂。
    import argparse

    ap = argparse.ArgumentParser(description="直接打开腕部相机，打印找到的设备、控制项和帧率")
    ap.add_argument("device", nargs="?", default=None)
    ap.add_argument("seconds", nargs="?", type=float, default=3.0)
    a = ap.parse_args()
    cam = WristDirectCamera(device=a.device)
    cam.prepare()
    print(cam.describe(), flush=True)
    cam.start()
    try:
        end = time.monotonic() + a.seconds
        while not cam.started and cam.error is None and time.monotonic() < end:
            time.sleep(0.02)
        if cam.error is not None:
            raise cam.error
        time.sleep(max(0.0, end - time.monotonic()))
    finally:
        cam.stop()
    cam.verify_controls()
    rgb, _ = cam.latest()
    print(f"帧 {cam.size}，{cam.fps:.1f} fps，丢旧帧 {cam.n_dropped}，解不出 {cam.n_bad}，最近一帧 JPEG {cam.jpeg_bytes} 字节")
    print("控制项：" + " ".join(f"{k}={v}" for k, v in cam.controls.items()))
