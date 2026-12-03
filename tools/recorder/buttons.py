# -*- coding: utf-8 -*-
"""ButtonSource — 录制的起止按键。

左手柄 X = 开始 / 结束本条，Y = 作废本条；只认按下沿。
数据来自 TeleRobot 查看器的 ZMQ 遥测（topic "xr"，schema telerobot.xr.v1，60 Hz）。录制器是第二个
订阅进程（第一个是 pico_teleop），只读，不连臂。

字段名：TeleRobot 不分左右手，两只手柄都叫 aButton / bButton（WebXR 手柄映射的 3 号键在右手
是 A、在左手是 X，4 号键右手 B、左手 Y）。真头显上的实测结论见本目录 README。

接口（两个类相同，record.py 按参数二选一）：
    start() / stop()
    poll() -> "start_stop" | "discard" | None     录制主循环每帧调一次
    live  -> bool                                  数据是否新鲜（KeyboardButtons 恒 True）
"""
from __future__ import annotations

import json
import sys
import threading
import time

import zmq

DEFAULT_ENDPOINT = "tcp://127.0.0.1:55556"
XR_SCHEMA = "telerobot.xr.v1"
XR_TOPIC = b"xr"
X_FIELD, Y_FIELD = "aButton", "bButton"
START_STOP, DISCARD = "start_stop", "discard"


class _Edges:
    """按下沿锁存：latch 由订阅线程置位，poll() 取走并清零。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._latch = {"x": False, "y": False}

    def _set(self, name: str) -> None:
        with self._lock:
            self._latch[name] = True

    def poll(self):
        """取走并清零锁存；同一帧里 X、Y 都按下时作废优先（宁可重录，不留起止存疑的示范）。"""
        with self._lock:
            out = (DISCARD if self._latch["y"] else
                   START_STOP if self._latch["x"] else None)
            self._latch = {"x": False, "y": False}
        return out


class XrButtons(_Edges):
    """TeleRobot ZMQ → 一只手柄的 X / Y 按下沿。"""

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT, side: str = "left",
                 min_samples: int = 2, stale_s: float = 0.5):
        self._endpoint = endpoint
        self._side = side
        self._min_samples = min_samples     # 连续这么多个样本都按下才算一次按下沿（60 Hz 下约 33 ms）
        self._stale_ns = int(stale_s * 1e9)
        super().__init__()
        self._running = threading.Event()
        self._ctx = self._sock = self._thread = None
        self._state_lock = threading.Lock()
        self._count = {"x": 0, "y": 0}
        self._pressed = (False, False)      # 最近一个新鲜样本的 X / Y
        self._last_fresh_ns = 0
        self.n_msgs = 0                     # 收到的遥测帧数（探针 / 排错用）
        self.n_fresh = 0                    # 其中本手柄新鲜的帧数
        self.last_id = None                 # 最近一帧的 published_unix_ns

    # ---- 生命周期 ----
    def start(self) -> None:
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.SUB)
        # 与查看器 / 遥操作订阅端一致：积压只留最近几帧，慢消费者丢旧帧不拖别人
        self._sock.setsockopt(zmq.RCVHWM, 4)
        self._sock.setsockopt(zmq.SUBSCRIBE, XR_TOPIC)
        self._sock.setsockopt(zmq.RCVTIMEO, 100)
        self._sock.connect(self._endpoint)
        self._running.set()
        self._thread = threading.Thread(target=self._run, name="xr-buttons", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._sock is not None:
            self._sock.close(linger=0)
        if self._ctx is not None:
            self._ctx.term()

    @property
    def live(self) -> bool:
        return time.monotonic_ns() - self._last_fresh_ns <= self._stale_ns

    def pressed(self) -> tuple[bool, bool]:
        """最近一个新鲜样本的 X / Y。

        断流不把它清成 False：否则「按住 X 时断流再恢复」会被当成第二次按下，把刚开始的一条停掉。
        代价是断流期间松开再按的那一次不认，要再松开重按一次。"""
        return self._pressed

    # ---- 订阅线程 ----
    def _run(self) -> None:
        while self._running.is_set():
            try:
                topic, payload = self._sock.recv_multipart()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break
            if topic != XR_TOPIC:
                continue
            try:
                message = json.loads(payload)
            except ValueError:
                continue
            if message.get("schema") == XR_SCHEMA:
                self.consume(message)

    def consume(self, message: dict) -> None:
        """处理一帧遥测（单独成方法，离线测试直接喂字典）。"""
        self.n_msgs += 1
        self.last_id = message.get("published_unix_ns")
        sample = (message.get("samples") or {}).get(self._side)
        if not sample or not sample.get("fresh"):
            return
        buttons = sample.get("buttons") or {}
        self.n_fresh += 1
        x, y = bool(buttons.get(X_FIELD, False)), bool(buttons.get(Y_FIELD, False))
        with self._state_lock:
            for name, cur in (("x", x), ("y", y)):
                self._count[name] = self._count[name] + 1 if cur else 0
                if self._count[name] == self._min_samples:
                    self._set(name)
            self._pressed = (x, y)
            self._last_fresh_ns = time.monotonic_ns()


class KeyboardButtons(_Edges):
    """拿不到左手柄时的退路：终端按键。空格 = 开始 / 结束，d = 作废。

    终端里逐键响应（不用回车）；stdin 不是终端（管道、脚本喂）时改成逐行，一行一个命令：
    空行、s 或 x = 开始 / 结束，d = 作废。"""

    def __init__(self):
        super().__init__()
        self._stop_evt = threading.Event()
        self._thread = None
        self._tty = None
        self._old_attrs = None

    @property
    def live(self) -> bool:
        return True

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="kbd-buttons", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._restore_tty()

    def _restore_tty(self) -> None:
        if self._old_attrs is not None:
            import termios
            termios.tcsetattr(self._tty, termios.TCSADRAIN, self._old_attrs)
            self._old_attrs = None

    def _run(self) -> None:
        if sys.stdin.isatty():
            import termios
            try:
                self._tty = sys.stdin.fileno()
                self._old_attrs = termios.tcgetattr(self._tty)
                new = list(self._old_attrs)
                new[3] &= ~(termios.ICANON | termios.ECHO)   # 逐键读，不回显；Ctrl-C 照常
                termios.tcsetattr(self._tty, termios.TCSADRAIN, new)
            except termios.error:
                self._old_attrs = None
            while not self._stop_evt.is_set():
                ch = sys.stdin.read(1)
                if not ch:
                    return
                self._feed(ch)
        else:
            for line in sys.stdin:
                if self._stop_evt.is_set():
                    return
                self._feed(line.strip())

    def _feed(self, key: str) -> None:
        key = key.strip()
        if key in (" ", "", "s", "x"):
            self._set("x")
        elif key == "d":
            self._set("y")
