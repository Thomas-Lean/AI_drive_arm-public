# -*- coding: utf-8 -*-
"""数据源：CameraSource、ArmSource。时间一律用上位机的单调时钟（ns）。

CameraSource（后台线程取帧，存最近几帧；每路一个实例，接口相同）
    start() / stop()
    latest() -> (rgb: uint8[高,宽,3], t_host_ns)    最新一帧；t_host_ns = 上位机上收到这一帧的那一刻
    wait_after(t_ns, timeout_s) -> bool              等到有一帧比 t_ns 新；超时返回 False
    newest_t -> int                                  最新一帧的收帧时刻
    nearest(t_ns) -> (rgb, t_host_ns)                留存的帧里收帧时刻离 t_ns 最近的一帧
    fps                                              启动以来的实测帧率
    gaps                                             相邻两帧间隔超过 1.5 个周期的次数（丢帧 / 卡顿）
    size -> (高, 宽)                                  第一帧的高宽；之后的帧必须和它一致（数据集的特征按它建）
两路相机（分辨率 两路都是 848×480，宽×高。D435i 和三星 SlimFit 原生都是 16:9，640×480 是它
正中裁出来的一块；详见 WIDTH / HEIGHT 处的说明）：
    wrist  TeleimagerCamera  腕部 D435i 由 TeleRobot 打开（VR 里给操作者看的就是它），teleimager 把画面
                             以 JPEG 发到 ZMQ tcp://127.0.0.1:55555。本类只订阅：一条消息 = JPEG 字节，
                             没有帧头，时间戳和序号都由接收方打（teleimager 自己的客户端也是这么做的）。
                             画面多大由 TeleRobot 的 config.yaml（camera.image_shape）定，这里以收到的第一帧为准
    side   V4L2Camera       三星 4K SlimFit Cam，这里用 OpenCV V4L2 直接开；按设备名找节点（拔插后节点号会变）；
                             按参数向相机要分辨率（默认 848×480，YUYV）；电源频率、曝光、白平衡、对焦锁成手动值
                             （每次开设备都重设并读回，拔插后相机会丢这些设置）
FakeCamera 出纯色帧（30 Hz），给没有相机时跑通用（--fake-camera）。

ArmSource
    wait_frame(timeout_s)                            跟控制器的 ArmState 帧走（20 Hz），返回后记下收帧时刻
    sample() -> (state7, q_target7, t_host_ns)       state7 = SDK 的 meas_deg，q_target7 = cmd_deg
录制器只调这三个读接口，不给臂派任何任务，所以连真控制器也只读。
"""
from __future__ import annotations

import collections
import os
import re
import subprocess
import threading
import time

# 两路相机的分辨率（宽×高）。两路 848×480。D435i 和三星 SlimFit 原生都是 16:9，原先的
# 640×480 是它正中裁出来的一块（实拍比对：左边界 x=104，匹配度 0.999），夹 330 ml 瓶时瓶身右侧约 1/3 在画面外。
# 腕部的实际尺寸不在这里定——以 TeleRobot 发来的第一帧为准；这里是第二路向相机要的尺寸，也是假相机出帧的尺寸。
WIDTH, HEIGHT = 848, 480
FPS = 30
RING_FRAMES = 64                     # 每路留最近这么多帧（30 fps 下约 2 s）。配对是事后做的，见 recorder.py
TELEIMAGER_ENDPOINT = "tcp://127.0.0.1:55555"   # TeleRobot config.yaml camera.zmq_port
SIDE_DEVICE_NAME = "4K SlimFit Cam"
# 三星 SlimFit 的曝光（exposure_time_absolute，单位 100 µs）只认这几个档位。设成别的值：画面会像退回自动
# 曝光一样发白，但读回来的仍是设定值、不报错——所以不在表里就直接拒绝。
SIDE_EXPOSURE_STEPS = (10, 20, 39, 78, 156, 312, 625, 1250)
FAKE_COLORS = {"wrist": (46, 56, 66), "side": (74, 40, 34)}


class CameraSource:
    period_ns = int(1e9 // FPS)
    half_period_ns = period_ns // 2

    def __init__(self, name: str = "wrist"):
        self.name = name
        self._cv = threading.Condition()
        self._ring = collections.deque(maxlen=RING_FRAMES)   # (t_host_ns, rgb)，旧的自动挤出
        self._stop = threading.Event()
        self._thread = None
        self._n = 0
        self._t_first = None
        self._t_last = None
        self.size = None                               # (高, 宽)：第一帧的高宽；主程序等 started 之后读它
        self.gaps = 0
        self.n_dropped = 0                           # 线程没跟上时自己丢掉的旧帧数
        self.error = None                              # 取帧线程出错时的异常
        self._dbg = os.environ.get("RECORDER_CAM_DEBUG")   # 排错用：给了路径前缀就记下每帧的收到 / 入缓冲时刻

    # ---- 取帧线程调用 ----
    def _mark(self, event: str, t_ns: int) -> None:
        if self._dbg:
            with open(f"{self._dbg}.{self.name}", "a") as f:
                f.write(f"{event} {t_ns} {time.monotonic_ns()}\n")

    def _push(self, rgb, t_ns: int) -> None:
        self._mark("push", t_ns)
        with self._cv:
            if self._t_last is not None and t_ns - self._t_last > 1.5 * self.period_ns:
                self.gaps += 1
            self._t_first = self._t_first if self._t_first is not None else t_ns
            self._t_last = t_ns
            self._n += 1
            self._ring.append((t_ns, rgb))
            self._cv.notify_all()

    def _check_size(self, rgb) -> None:
        """记下第一帧的高宽；之后的帧和它不一致就报错。数据集的特征是按第一帧的高宽建的，中途变了就对不上。"""
        shape = tuple(rgb.shape[:2])
        if self.size is None:
            self.size = shape
        elif shape != self.size:
            raise RuntimeError(f"{self.name} 这一路的画面尺寸中途变了：第一帧是 {self.size[1]}×{self.size[0]}，"
                               f"现在这一帧是 {shape[1]}×{shape[0]}")

    def _loop(self) -> None:
        try:
            self._run()
        except Exception as e:  # 线程里抛出没人接，记下来让主循环看到
            self.error = e

    def _run(self) -> None:
        raise NotImplementedError

    # ---- 生命周期 ----
    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name=f"camera-{self.name}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    @property
    def started(self) -> bool:
        return self._t_first is not None

    @property
    def fps(self) -> float:
        if self._t_first is None or self._t_last == self._t_first:
            return 0.0
        return (self._n - 1) * 1e9 / (self._t_last - self._t_first)

    def describe(self) -> str:
        return self.name

    # ---- 读接口 ----
    def latest(self):
        """最新一帧 (rgb, t_host_ns)；还没收到帧时 (None, 0)。rgb 是独立数组，调用方可以直接留着自己用。"""
        with self._cv:
            t_ns, rgb = self._ring[-1] if self._ring else (0, None)
            return rgb, t_ns

    def wait_after(self, t_ns: int, timeout_s: float) -> bool:
        with self._cv:
            return self._cv.wait_for(lambda: self._ring and self._ring[-1][0] > t_ns, timeout_s)

    @property
    def newest_t(self) -> int:
        """最新一帧的收帧时刻；还没收到帧时 0。"""
        with self._cv:
            return self._ring[-1][0] if self._ring else 0

    def nearest(self, t_ns: int):
        """留存的帧里收帧时刻离 t_ns 最近的一帧 → (rgb, t_host_ns)；没有帧时 (None, 0)。"""
        with self._cv:
            if not self._ring:
                return None, 0
            t, rgb = min(self._ring, key=lambda item: abs(item[0] - t_ns))
            return rgb, t


class FakeCamera(CameraSource):
    """纯色帧，按固定周期出。"""

    def __init__(self, name: str = "wrist", color=None):
        super().__init__(name)
        self._color = color if color is not None else FAKE_COLORS.get(name, FAKE_COLORS["wrist"])
        self.size = (HEIGHT, WIDTH)

    def _run(self) -> None:
        import numpy as np
        frame = np.empty((HEIGHT, WIDTH, 3), np.uint8)
        frame[:] = self._color
        next_t = time.monotonic_ns()
        while not self._stop.is_set():
            next_t += self.period_ns
            self._stop.wait(max(0.0, (next_t - time.monotonic_ns()) / 1e9))
            self._push(frame, time.monotonic_ns())

    def describe(self) -> str:
        return f"{self.name}：假相机（纯色帧，{WIDTH}×{HEIGHT}）"


class TeleimagerCamera(CameraSource):
    """腕部 D435i：TeleRobot 打开相机，这里只订阅它发出来的 JPEG（端口见 TELEIMAGER_ENDPOINT）。

    线程：收到消息 → 立刻打时间戳 → OpenCV 解 JPEG（查看器往 VR 里送图之前也是 cv2.imdecode）→ BGR 转 RGB。
    画面多大由 TeleRobot 定（~/TeleRobot/config.yaml 的 camera.image_shape），这里以收到的第一帧为准（size），
    之后的帧必须和它一致。

    不用 ZMQ 的 CONFLATE + RCVHWM=1（teleimager 自己的客户端是这么设的）来「只留最新」：实测那套设置会让本线程
    丢帧——每 60 s 丢 1–2 帧，相邻两帧的间隔跳到 66–67 ms（正好少一个相机周期）；同一时段另一个把接收缓冲开大的
    独立进程一帧不丢，最大间隔 35.3 ms。所以接收缓冲开大，积压由本线程自己处理：发现
    还有没读的消息就只留最新的一条。"""

    def __init__(self, name: str = "wrist", endpoint: str = TELEIMAGER_ENDPOINT):
        super().__init__(name)
        self.endpoint = endpoint
        self.n_bad = 0                                  # 解不出来的消息数

    def _run(self) -> None:
        import cv2
        import numpy as np
        import zmq

        ctx = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.RCVHWM, RING_FRAMES)
        sock.setsockopt(zmq.RCVTIMEO, 100)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.connect(self.endpoint)
        try:
            while not self._stop.is_set():
                try:
                    data = sock.recv()
                except zmq.Again:
                    continue
                except zmq.ZMQError:
                    break
                t_ns = time.monotonic_ns()              # 收帧时刻：一收到就打
                self._mark("recv", t_ns)
                while sock.poll(0):                     # 还积压着：线程刚才没跟上，旧帧没用了，只留最新的一条
                    data = sock.recv()
                    t_ns = time.monotonic_ns()
                    self.n_dropped += 1
                bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    self.n_bad += 1
                    continue
                self._check_size(bgr)
                self._push(np.ascontiguousarray(bgr[..., ::-1]), t_ns)
        finally:
            sock.close(linger=0)
            ctx.term()

    def describe(self) -> str:
        size = f"{self.size[1]}×{self.size[0]}" if self.size else "还没收到画面"
        return f"{self.name}：腕部相机，取自 TeleRobot {self.endpoint}（JPEG，{size}）"


# ---- v4l2 小工具（第二路相机用）----
def parse_list_devices(text: str) -> list:
    """解析 v4l2-ctl --list-devices 的输出 → [(卡名, [/dev/videoN, …])]。
    卡名那行形如「HD webcam: HD webcam (usb-0000:00:14.0-5):」，下面缩进的是它的节点。"""
    cards, card = [], None
    for line in text.splitlines():
        if line and not line.startswith(("\t", " ")) and line.rstrip().endswith(":"):
            card = (line.rstrip()[:-1], [])
            cards.append(card)
        elif card is not None and line.strip().startswith("/dev/video"):
            card[1].append(line.strip())
    return cards


def parse_controls(text: str) -> dict:
    """解析 v4l2-ctl --list-ctrls 的输出 → {控制项: {"type", "min", "max", "step", "default", "value"}}。
    每行形如「exposure_time_absolute 0x009a0902 (int) : min=1 max=5000 step=1 default=157 value=157 flags=inactive」。"""
    ctrls = {}
    for line in text.splitlines():
        head, sep, tail = line.partition(" : ")
        if not sep or "(" not in head or "0x" not in head:
            continue
        item = {"type": head[head.rindex("(") + 1:head.rindex(")")]}
        for part in tail.split():
            key, _, value = part.partition("=")
            if key in ("min", "max", "step", "default", "value") and value.lstrip("-").isdigit():
                item[key] = int(value)
        ctrls[head.split(" 0x")[0].strip()] = item
    return ctrls


def parse_menus(text: str) -> dict:
    """解析 v4l2-ctl --list-ctrls-menus 的输出 → {菜单类控制项: {序号: 文字}}（其余行忽略）。"""
    menus, current = {}, None
    for line in text.splitlines():
        head, sep, tail = line.partition(" : ")
        if sep and "(menu)" in head and "0x" in head:
            current = menus.setdefault(head.split(" 0x")[0].strip(), {})
        elif sep and "0x" in head:
            current = None
        elif current is not None:
            m = re.match(r"\s*(\d+): (.+)", line)
            if m:
                current[int(m.group(1))] = m.group(2).strip()
    return menus


def parse_modes(text: str) -> list:
    """解析 v4l2-ctl --list-formats-ext 的输出 → [(像素格式, "宽x高", [帧率字符串, …])]。"""
    modes = []
    for block in text.split("[")[1:]:                # 每种像素格式一段：[0]: 'YUYV' … Size: … Interval: …
        fmt = block.split("'")[1] if "'" in block else "?"
        for size, rest in re.findall(r"Size: Discrete (\d+x\d+)(.*?)(?=Size:|\Z)", block, re.S):
            modes.append((fmt, size, re.findall(r"\((\d+\.\d+) fps\)", rest)))
    return modes


def list_v4l2_devices() -> list:
    # 有任何一个节点打不开（如 SSH 会话没权限开别的摄像头），v4l2-ctl 就返回 1，但能打开的卡照样列在 stdout 里：只看 stdout
    return parse_list_devices(subprocess.run(["v4l2-ctl", "--list-devices"], capture_output=True, text=True).stdout)


def find_v4l2_device(name: str):
    """按卡名找采集节点 → (卡名, /dev/videoN)。卡名只要包含 name 就算（v4l2-ctl 把卡名截到 31 个字符）。
    一张 UVC 卡通常有两个视频节点（采集 + 元数据）：取 sysfs 里 index 最小的那个。"""
    everything = list_v4l2_devices()
    hits = [(card, devs) for card, devs in everything if name.lower() in card.lower()]
    if not hits:
        raise RuntimeError(f"没找到名字含「{name}」的视频设备。现有："
                           + "；".join(f"{c} → {' '.join(d)}" for c, d in everything if d))
    if len(hits) > 1:
        raise RuntimeError(f"名字含「{name}」的设备不止一个：{[c for c, _ in hits]}；用 --side-device 指定 /dev/videoN")

    def node_index(path):
        try:
            with open(f"/sys/class/video4linux/{os.path.basename(path)}/index") as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return 99
    card, devs = hits[0]
    return card, sorted(devs, key=node_index)[0]


def device_users(device: str) -> list:
    """哪些进程正开着这个设备 → ["pid 命令行", …]（扫 /proc/*/fd）。UVC 设备同一时间只能一个进程出流。"""
    users = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        if not any(os.path.islink(f"/proc/{pid}/fd/{fd}")
                   and os.readlink(f"/proc/{pid}/fd/{fd}") == device for fd in fds):
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            cmd = "?"
        users.append(f"{pid} {cmd[:120]}")
    return users


def v4l2_controls(device: str) -> dict:
    return parse_controls(subprocess.run(["v4l2-ctl", "-d", device, "--list-ctrls"],
                                         capture_output=True, text=True).stdout)


def v4l2_menus(device: str) -> dict:
    return parse_menus(subprocess.run(["v4l2-ctl", "-d", device, "--list-ctrls-menus"],
                                      capture_output=True, text=True).stdout)


def v4l2_set(device: str, controls: dict):
    """一项一条 v4l2-ctl -c，按给定顺序设，再读回 → {控制项: 实际值}。设不上会抛 ValueError。

    不合并成一条 `-c a=1,b=2`：v4l2-ctl 把同一类的控制项按编号排好一次提交，给定的先后保证不了。三星 SlimFit 上
    focus_absolute 的编号比 focus_automatic_continuous 小，合并提交时它排在「关自动对焦」前面，而自动对焦开着时
    它是 inactive——整组提交报 Input/output error，自动对焦也没关掉。"""
    done = []
    for name, value in controls.items():
        r = subprocess.run(["v4l2-ctl", "-d", device, "-c", f"{name}={value}"], capture_output=True, text=True)
        if r.returncode != 0:
            raise ValueError(f"给 {device} 设控制项 {name}={value} 失败：{r.stderr.strip()}"
                             + (f"（这一组里前面的 {done} 已经设上了）" if done else ""))
        done.append(name)
    got = v4l2_controls(device)
    return {k: got[k].get("value") for k in controls if k in got}


def check_exposure_step(value: int, card: str):
    """曝光档位校验：三星 SlimFit 只认 SIDE_EXPOSURE_STEPS 里的值，别的卡不限制。→ 不合法时返回报错文字。"""
    if SIDE_DEVICE_NAME.lower() not in card.lower() or value in SIDE_EXPOSURE_STEPS:
        return None
    return (f"曝光 {value}（单位 100 µs）不在 {SIDE_DEVICE_NAME} 认的档位里：{' / '.join(map(str, SIDE_EXPOSURE_STEPS))}。"
            "设成别的值画面会发白、像退回了自动曝光，但读回来仍是这个数、不报错，所以这里直接拒绝")


class V4L2Camera(CameraSource):
    """第二路相机：OpenCV V4L2 直接开，彩色 YUYV，默认 848×480（width / height 可改）。

    电源频率 / 曝光 / 白平衡 / 对焦锁手动：prepare() 在开流之前用 v4l2-ctl 设好控制项；开流后主程序再读一遍，
    确认没有被相机改回去（这些设置拔插后会丢，所以每次开设备都重设）。UVC 的自动白平衡、自动对焦各有
    两个叫法，两张卡不一样，所以按这张卡实际有的项来设。"""

    def __init__(self, name: str = "side", device: str = None, device_name: str = SIDE_DEVICE_NAME,
                 fps: int = FPS, width: int = WIDTH, height: int = HEIGHT, exposure: int = None,
                 wb: int = None, focus: int = None, power_line_hz: int = None, ctrls: dict = None):
        super().__init__(name)
        self._device, self._device_name, self._fps = device, device_name, fps
        self._width, self._height = int(width), int(height)
        self._exposure, self._wb, self._focus, self._ctrls = exposure, wb, focus, dict(ctrls or {})
        self._power_line_hz = power_line_hz
        self.card = None                                 # v4l2-ctl 里的卡名
        self.device = None                              # 实际打开的 /dev/videoN
        self.want = {}                                  # 要设的控制项（prepare 定下来）
        self.controls = {}                              # 开流后读回的控制项（写进日志）
        self.prepare_notes = []                         # 设控制项时的提醒

    def prepare(self) -> None:
        """找设备、设控制项。放在 start() 之前单独调：设备没插、被占着、控制项不支持，都趁还没开录就报。"""
        if self._device is None:
            self.card, self.device = find_v4l2_device(self._device_name)
        else:
            self.card, self.device = "(按 --side-device 指定)", self._device
        users = device_users(self.device)
        if users:
            raise RuntimeError(f"{self.device} 已经被别的进程开着：{users}。"
                               "先关掉它（cam_view：tmux kill-session -t camview）")
        if self._exposure is not None:
            bad = check_exposure_step(self._exposure, self.card)
            if bad:
                raise ValueError(bad)
        self.want = self._wanted_controls()
        v4l2_set(self.device, self.want)

    def _menu_index(self, control: str, text: str, default=None):
        """菜单类控制项里，文字含 text 的那一项的序号；找不到返回 default。"""
        for index, label in v4l2_menus(self.device).get(control, {}).items():
            if text.lower() in label.lower():
                return int(index)
        return default

    def _wanted_controls(self) -> dict:
        """要设的控制项。顺序有讲究：先关自动，再写手动值（自动开着时手动项是不活动的，先写可能被拒）。"""
        have = v4l2_controls(self.device)
        want, notes = {}, []
        if self._power_line_hz is not None:
            if "power_line_frequency" not in have:
                raise ValueError(f"{self.device} 没有电源频率的控制项（power_line_frequency）")
            index = self._menu_index("power_line_frequency", f"{int(self._power_line_hz)} Hz")
            if index is None:
                raise ValueError(f"{self.device} 的电源频率菜单里没有 {int(self._power_line_hz)} Hz："
                                 f"{v4l2_menus(self.device).get('power_line_frequency')}")
            want["power_line_frequency"] = index
        if "exposure_dynamic_framerate" in have:       # 自动曝光时暗处会降帧；关掉，帧率才稳
            want["exposure_dynamic_framerate"] = 0
        if self._exposure is not None:
            if "exposure_time_absolute" not in have or "auto_exposure" not in have:
                raise ValueError(f"{self.device} 没有手动曝光的控制项（exposure_time_absolute / auto_exposure）")
            want["auto_exposure"] = self._menu_index("auto_exposure", "manual", default=1)
            want["exposure_time_absolute"] = int(self._exposure)
        if self._wb is not None:
            if "white_balance_temperature" not in have:
                raise ValueError(f"{self.device} 没有白平衡色温的控制项（white_balance_temperature）")
            for auto in ("white_balance_automatic_continuous", "white_balance_automatic"):
                if auto in have:
                    want[auto] = 0
                    break
            else:
                notes.append("这张卡没有「自动白平衡」开关，色温可能设不上；--list-cameras 看 flags=inactive")
            want["white_balance_temperature"] = int(self._wb)
        if self._focus is not None:
            if "focus_absolute" not in have:
                raise ValueError(f"{self.device} 没有手动对焦的控制项（focus_absolute）")
            for auto in ("focus_automatic_continuous", "focus_automatic"):
                if auto in have:
                    want[auto] = 0
                    break
            want["focus_absolute"] = int(self._focus)
        for key, value in self._ctrls.items():
            if key not in have:
                raise ValueError(f"{self.device} 没有控制项 {key}；--list-cameras 可以看有哪些")
            want[key] = int(value)
        self.prepare_notes = notes
        return want

    def lock_status(self) -> dict:
        """→ {"曝光": (是否手动, 值), "白平衡": (…), "对焦": (…)}，按相机当下的控制项判断（不看我有没有传参数）。"""
        have = v4l2_controls(self.device)

        def value(name):
            return have.get(name, {}).get("value")

        def auto_off(*names):
            return any(value(n) == 0 for n in names)

        return {
            "曝光": (value("auto_exposure") == self._menu_index("auto_exposure", "manual", default=1),
                     value("exposure_time_absolute")),
            "白平衡": (auto_off("white_balance_automatic_continuous", "white_balance_automatic"),
                     value("white_balance_temperature")),
            "对焦": (auto_off("focus_automatic_continuous", "focus_automatic"), value("focus_absolute")),
        }

    def all_controls(self) -> dict:
        """相机当下全部控制项的值（写进每条示范的日志）。"""
        return {name: c.get("value") for name, c in v4l2_controls(self.device).items()}

    BUFFERS = 2      # 向驱动申请的缓冲区个数。不能是 1：三星这类相机把一帧的数据摊在整个周期里传，应用拿着唯一的
                     # 缓冲区做转换时下一帧已经开始，驱动只能把它丢掉——实测 848×480 只剩 15.6 fps（
                     # OpenCV 4.13）。2 个就恢复 29.3 fps；再多只会增加线程卡顿之后积压的旧帧

    def _open(self):
        """打开相机、要格式，核对相机给的分辨率。→ cv2.VideoCapture（没通过核对就关掉、报错）。"""
        import cv2
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"打不开 {self.device}：被别的程序占着？{device_users(self.device) or '（没查到是谁）'}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_FPS, self._fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, self.BUFFERS)
        self.negotiated = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                           cap.get(cv2.CAP_PROP_FPS))
        if self.negotiated[:2] != (self._width, self._height):
            cap.release()
            raise RuntimeError(f"{self.device} 没有给出要的 {self._width}×{self._height}，实际是 "
                               f"{self.negotiated[0]}×{self.negotiated[1]}：这一档它可能不支持"
                               f"（v4l2-ctl -d {self.device} --list-formats-ext；record.py --list-cameras）。"
                               "不将就着录：用 --side-width / --side-height 改成它有的")
        return cap

    def _run(self) -> None:
        import numpy as np
        cap = self._open()
        try:
            self._read_loop(cap, np)
        finally:
            cap.release()

    def _read_loop(self, cap, np) -> None:
        """一帧一步：read() → 打时间戳 → 丢掉积压的旧帧 → BGR 转 RGB → 入缓冲。

        缓冲区不止一个，线程卡过之后队列里会积着旧帧：线程一恢复，先读到的就是旧的，而时间戳是 read() 返回时
        才打的——不处理就会把旧图当成新图配出去。所以：相邻两次 read() 的间隔超过 1.5 个周期（卡顿），这一帧
        丢掉；紧接着不到 0.6 个周期就来的也丢掉（队列里剩下的）。相机 30 fps，两帧之间不会短于 20 ms，这条规则
        不会误伤正常的帧。分不清「线程卡了」和「相机真的少发了一帧」时也按前者处理：多丢一帧，不会把时间不准的
        图留在数据里。丢掉的记进 n_dropped。"""
        period_ms = 1000.0 / self._fps
        last_ns, stale_left = None, 0
        while not self._stop.is_set():
            ok, bgr = cap.read()
            t_ns = time.monotonic_ns()              # 收帧时刻：read 一返回就打
            self._mark("recv", t_ns)
            if not ok:
                raise RuntimeError(f"{self.device} 读不出画面（read() 失败）")
            stale = False
            if last_ns is not None:
                gap_ms = (t_ns - last_ns) / 1e6
                if gap_ms > 1.5 * period_ms:
                    stale, stale_left = True, self.BUFFERS - 1
                elif stale_left and gap_ms < 0.6 * period_ms:
                    stale, stale_left = True, stale_left - 1
                else:
                    stale_left = 0
            last_ns = t_ns
            if stale:
                self.n_dropped += 1
                continue
            self._check_size(bgr)
            self._push(np.ascontiguousarray(bgr[..., ::-1]), t_ns)   # BGR → RGB

    def describe(self) -> str:
        got = getattr(self, "negotiated", None)       # 开流后：相机实际给的
        fps = f"{got[2]:.2f}".rstrip("0").rstrip(".") if got else f"{self._fps}"
        return f"{self.name}：{self.device}（OpenCV V4L2，YUYV {self._width}×{self._height}@{fps}）"


class ArmSource:
    """每个控制帧：wait_frame() 一次、sample() 一次。不给臂派任务，SDK 什么都不发。"""

    def __init__(self, arm):
        self.arm = arm
        self._t_ns = 0

    def wait_frame(self, timeout_s: float = 1.0) -> int:
        self.arm.wait_frame(timeout_s)
        self._t_ns = time.monotonic_ns()            # 上位机收到这一帧 ArmState 的时刻
        return self._t_ns

    def sample(self):
        st = self.arm.state()
        return list(st["meas_deg"]), list(st["cmd_deg"]), self._t_ns
