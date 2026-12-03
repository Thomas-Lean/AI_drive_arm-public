#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hand_detector — 侧面画面瓶子/人/手检测：本机 TCP 服务（上位机 ~/.venvs/yoloe，YOLOE）+ 客户端 + 可视化。

    # 服务（另开一个终端，跑在 yoloe 环境 里；不开相机，只收调用方转发的 JPEG）
    ~/.venvs/yoloe/bin/python tools/act/hand_detector.py --probe            # 自检：加载模型并量单帧耗时
    ~/.venvs/yoloe/bin/python tools/act/hand_detector.py --imgsz 640 --show # 正式服务 + 上位机本机弹窗

协议（一行一个 UTF-8 JSON，行尾 \n）：
  请求：{"jpeg": "<base64 JPEG>", "t_ns": <int>, "hud": {"stage": "请接水",
         "bottle_box": [x1,y1,x2,y2], "person_cover": 0.72, "cover_timer": "0.6/1.0 s",
         "stale": false}}
         hud 可选；没有也兼容。
  回复：{"hands": [{"bbox": [x1, y1, x2, y2], "conf": 0.93, "cls": "bottle"}, ...],
         "infer_ms": 12.3, "t_ns": <原样回显>}

--show：单独线程弹窗显示收到的每一帧，画本次 bottle_box（青）、检测框（bottle 绿 / person 蓝 / hand 黄）
及置信度，顶部显示 hud（阶段、person 覆盖比、计时、掉线）。窗口卡顿或关闭都不影响检测回复。

默认检测词 ["hand", "person", "bottle"]（--classes 可改），权重在 ~/models/。
通信用标准库 TCP socket，parse_args 不导入 record/zmq，yoloe 环境 无需额外装 pyzmq。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import socket
import sys
import threading
import time
from pathlib import Path

DEFAULT_ENDPOINT = "tcp://127.0.0.1:55666"
DEFAULT_CLASSES = ("hand", "person", "bottle")
DEFAULT_CONF = 0.25
DEFAULT_IMGSZ = 480
DEFAULT_WEIGHTS = Path.home() / "models" / "yoloe-26s-seg.pt"
DEFAULT_MOBILECLIP = Path.home() / "models" / "mobileclip2_b.ts"

# 侧面相机默认参数内联（与 tools/recorder/record.py 保持一致，避免导入 record 间拉入 zmq）
SIDE_DEFAULTS = {"exposure": 1250, "wb": 5000, "focus": 0, "power_line_hz": 50}
SIDE_DEVICE_NAME = "USB Camera"
SIDE_WIDTH = 848
SIDE_HEIGHT = 480


class DetectorUnavailable(Exception):
    """检测服务连不上 / 超时 / 回复格式不合法。"""


def parse_classes(text: str | list[str] | tuple[str, ...]) -> list[str]:
    items = text.split(",") if isinstance(text, str) else list(text)
    out = [str(s).strip() for s in items if str(s).strip()]
    out = list(dict.fromkeys(out))
    if not out:
        raise ValueError("检测词列表不能为空")
    return out


def parse_endpoint(endpoint: str) -> tuple[str, int]:
    scheme, _, rest = str(endpoint).partition("://")
    if scheme != "tcp" or not rest:
        raise ValueError(f"端点要写成 tcp://<主机>:<端口>，收到 {endpoint!r}")
    host, _, port_s = rest.rpartition(":")
    if not host or not port_s.isdigit() or not 0 < int(port_s) < 65536:
        raise ValueError(f"端点要写成 tcp://<主机>:<端口>，收到 {endpoint!r}")
    return host, int(port_s)


def encode_frame(rgb, quality: int = 90) -> bytes:
    import cv2
    import numpy as np

    arr = np.asarray(rgb, np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"画面须是 [高,宽,3] uint8，收到 {arr.shape}")
    bgr = np.ascontiguousarray(arr[..., ::-1])
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return buf.tobytes()


def decode_frame_bgr(jpeg: bytes):
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("解不出 JPEG")
    return img


def send_line(sock: socket.socket, obj: dict) -> None:
    sock.sendall(json.dumps(obj, separators=(",", ":")).encode("utf-8") + b"\n")


def parse_hands_payload(obj: dict) -> tuple[list[dict], float]:
    if not isinstance(obj, dict) or "hands" not in obj or "infer_ms" not in obj:
        raise DetectorUnavailable("回复缺少 hands 或 infer_ms 字段")
    raw_dets = obj["hands"]
    if not isinstance(raw_dets, list):
        raise DetectorUnavailable("回复里的 hands 不是列表")
    dets = []
    for h in raw_dets:
        if not isinstance(h, dict) or "bbox" not in h or "conf" not in h or "cls" not in h:
            raise DetectorUnavailable("检测框缺少 bbox / conf / cls")
        b = h["bbox"]
        if not isinstance(b, list) or len(b) != 4 or not all(isinstance(v, (int, float)) for v in b):
            raise DetectorUnavailable("检测框 bbox 不是 4 个数字")
        cls_name = h["cls"]
        if not isinstance(cls_name, str) or not cls_name.strip():
            raise DetectorUnavailable(f"检测框 cls 不合法：{cls_name!r}")
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        conf = float(h["conf"])
        if x2 <= x1 or y2 <= y1 or not (0.0 <= conf <= 1.0):
            raise DetectorUnavailable(f"检测框数值不合法：bbox={b} conf={conf}")
        dets.append({"bbox": [x1, y1, x2, y2], "conf": conf, "cls": cls_name.strip()})
    return dets, float(obj["infer_ms"])


class HandDetectorClient:
    """检测服务 TCP 客户端。detect(rgb, hud=None) 失败一律抛 DetectorUnavailable；stale() 判断超时。"""

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT, timeout_s: float = 0.3, stale_s: float = 0.5,
                 quality: int = 90):
        self.host, self.port = parse_endpoint(endpoint)
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)
        self.stale_s = float(stale_s)
        self.quality = int(quality)
        self.last_ok_t = -float("inf")
        self.n_ok = 0
        self.n_fail = 0
        self._sock: socket.socket | None = None
        self._rx_buf = bytearray()

    def _connect(self) -> socket.socket:
        if self._sock is None:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            sock.settimeout(self.timeout_s)
            self._sock = sock
            self._rx_buf.clear()
        return self._sock

    def _recv_one_line(self, sock: socket.socket, max_len: int = 1 << 20) -> bytes:
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._rx_buf[:nl])
                del self._rx_buf[: nl + 1]
                return line
            chunk = sock.recv(65536)
            if not chunk:
                raise ConnectionError("对端关闭了连接")
            self._rx_buf += chunk
            if len(self._rx_buf) > max_len:
                raise ConnectionError(f"回复行超过 {max_len} 字节")

    def detect(self, rgb, now: float | None = None, hud: dict | None = None) -> tuple[list[dict], float]:
        try:
            req = {"jpeg": base64.b64encode(encode_frame(rgb, self.quality)).decode("ascii"),
                   "t_ns": time.time_ns()}
            if hud is not None:
                req["hud"] = hud
            sock = self._connect()
            send_line(sock, req)
            line = self._recv_one_line(sock)
            obj = json.loads(line.decode("utf-8"))
            dets, infer_ms = parse_hands_payload(obj)
        except DetectorUnavailable:
            self.n_fail += 1
            self._drop()
            raise
        except (OSError, ValueError, RuntimeError, ConnectionError) as e:
            self.n_fail += 1
            self._drop()
            raise DetectorUnavailable(f"{type(e).__name__}: {e}") from e
        self.last_ok_t = time.monotonic() if now is None else float(now)
        self.n_ok += 1
        return dets, infer_ms

    def stale(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else float(now)
        return (t - self.last_ok_t) > self.stale_s

    def _drop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._rx_buf.clear()

    def close(self) -> None:
        self._drop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SidePreview:
    """把侧相机画面持续发给检测服务，只为弹窗实时显示。检测结果不用于任何判断；连不上就静默重试。"""

    def __init__(self, endpoint: str, cam, stage: str = "", hz: float = 5.0):
        self.stage = stage
        self._cam, self._period = cam, 1.0 / hz
        self._client = HandDetectorClient(endpoint)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="side-preview", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._period):
            try:
                rgb, _ = self._cam.latest()
                if rgb is not None:
                    self._client.detect(rgb, hud={"stage": self.stage, "preview": True})
            except Exception:
                self._stop.wait(1.0)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._client.close()


# ---- 服务端 ----
def load_yoloe(weights: Path, mobileclip: Path, classes: list[str] | tuple[str, ...] = DEFAULT_CLASSES):
    cls_list = parse_classes(classes)
    weights = Path(weights).expanduser().resolve()
    mobileclip = Path(mobileclip).expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"找不到 YOLOE 权重：{weights}（可用 --weights 指定）")
    if not mobileclip.is_file():
        raise FileNotFoundError(f"找不到文本编码器：{mobileclip}（可用 --mobileclip 指定）")
    from ultralytics import YOLO

    orig_cwd = Path.cwd()
    try:
        os.chdir(mobileclip.parent)
        model = YOLO(str(weights))
        model.set_classes(cls_list)
    finally:
        os.chdir(orig_cwd)
    return model


def predict_hands(model, bgr, device: str, conf: float, imgsz: int,
                  classes: list[str] | tuple[str, ...] = DEFAULT_CLASSES) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    results = model.predict(bgr, verbose=False, device=device, conf=conf, imgsz=imgsz)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    dets = []
    for r in results:
        boxes = getattr(r, "boxes", None)
        if boxes is None:
            continue
        names = getattr(r, "names", None) or {}
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy().tolist()
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
            if x2 <= x1 or y2 <= y1:
                continue
            cls_idx = int(boxes.cls[i])
            if isinstance(names, dict) and cls_idx in names:
                cls_name = str(names[cls_idx])
            elif isinstance(names, (list, tuple)) and 0 <= cls_idx < len(names):
                cls_name = str(names[cls_idx])
            elif 0 <= cls_idx < len(classes):
                cls_name = str(classes[cls_idx])
            else:
                cls_name = str(cls_idx)
            if "bottle" in cls_name:                       # 检测词可以写 water bottle，对外统一叫 bottle
                cls_name = "bottle"
            dets.append({"bbox": [x1, y1, x2, y2], "conf": round(float(boxes.conf[i]), 4), "cls": cls_name})
    return dets, round(infer_ms, 3)


# ---- 可视化（独立线程；卡顿 / 无显示器 / 窗口被关都不影响检测回复）----
CLS_COLORS_BGR = {
    "hand": (0, 180, 255),      # 黄
    "person": (255, 144, 30),   # 蓝
    "bottle": (0, 220, 80),     # 绿
}
BOTTLE_CYAN = (255, 220, 0)     # 本次锁定的 bottle_box（青）


CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def draw_text_bar(img, text: str, y: int = 0, height: int = 40, bg=(60, 60, 60)) -> None:
    """在 img 上画一条通栏文字（cv2.putText 写不了中文，用 PIL；缺字体就退回 cv2）。"""
    import cv2
    import numpy as np

    img[y:y + height] = bg
    try:
        from PIL import Image, ImageDraw, ImageFont
        bar = Image.fromarray(img[y:y + height, :, ::-1].copy())
        ImageDraw.Draw(bar).text((10, 0), text, font=ImageFont.truetype(CJK_FONT, height - 14), fill=(255, 255, 255))
        img[y:y + height] = np.asarray(bar)[..., ::-1]
    except (ImportError, OSError):
        cv2.putText(img, text, (10, y + height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def draw_overlay(bgr, dets, hud: dict | None, timer_lines=()) -> "np.ndarray":
    """画本次 bottle_box、检测框、person 覆盖比和计时。"""
    import cv2
    import numpy as np

    img = np.ascontiguousarray(bgr).copy()
    hud = hud or {}
    bottle_box = hud.get("bottle_box")
    if bottle_box:
        x1, y1, x2, y2 = (int(v) for v in bottle_box)
        cv2.rectangle(img, (x1, y1), (x2, y2), BOTTLE_CYAN, 2)
        cv2.putText(img, "bottle_box", (x1 + 4, max(20, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    BOTTLE_CYAN, 2, cv2.LINE_AA)
    for d in dets or ():
        x1, y1, x2, y2 = d["bbox"]
        color = CLS_COLORS_BGR.get(d.get("cls", ""), (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{d.get('cls', '?')} {d['conf']:.2f}", (x1 + 4, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    stage = str(hud.get("stage") or "")
    if stage:
        draw_text_bar(img, stage, bg=(0, 140, 0) if stage.startswith("请接水") else (60, 60, 60))
    lines = []
    if hud.get("person_cover") is not None:
        lines.append(f"人挡住瓶子 {float(hud['person_cover']):.0%}")
    if hud.get("cover_timer") or hud.get("timer"):
        lines.append(f"计时 {hud.get('cover_timer') or hud.get('timer')}")
    if hud.get("stale"):
        lines.append("检测掉线，不会松爪")
    lines.extend(str(t) for t in timer_lines)
    if lines:
        draw_text_bar(img, "   ".join(lines), y=img.shape[0] - 36, height=36)
    return img


class DisplayThread:
    """--show 共用的弹窗线程：queue(maxsize=1) 只留最新帧，丢旧帧；cv2 出错只提醒一次。"""

    def __init__(self, window: str = "hand_detector"):
        self.window = window
        self._q: "queue.Queue" = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="detector-display", daemon=True)
        self._warned = False
        self._thread.start()

    def push(self, img) -> None:
        try:
            self._q.put_nowait(img)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._q.put_nowait(img)
            except (queue.Empty, queue.Full):
                pass

    def _loop(self):
        try:
            import cv2
        except Exception as e:
            print(f"--show 需要 cv2：{e}", flush=True)
            return
        import numpy as np

        idle = np.zeros((480, 848, 3), np.uint8)
        draw_text_bar(idle, "没有画面：抓取脚本没在跑", y=220)
        img, t_img = idle, -float("inf")

        def open_window():
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)     # 可拉伸，默认放大 2 倍
            cv2.resizeWindow(self.window, 1696, 960)

        try:
            open_window()
            while not self._stop.is_set():
                try:
                    img, t_img = self._q.get(timeout=0.05), time.monotonic()
                except queue.Empty:
                    pass
                cv2.imshow(self.window, img if time.monotonic() - t_img < 1.5 else idle)
                cv2.waitKey(1)                                 # 没有新画面也要一直调，否则桌面会判窗口「无响应」
                if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:      # 窗口被关掉：重新开
                    open_window()
            cv2.destroyAllWindows()
        except Exception as e:
            print(f"显示窗口不可用（{type(e).__name__}: {e}），检测服务不受影响，继续运行", flush=True)
            self._warned = True

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)


def _serve_conn(conn, handler, lock, stop_event) -> None:
    with conn:
        conn.settimeout(2.0)
        rx = bytearray()
        try:
            while stop_event is None or not stop_event.is_set():
                try:
                    nl = rx.find(b"\n")
                    while nl < 0:
                        chunk = conn.recv(65536)
                        if not chunk:
                            raise ConnectionError("对端关闭")
                        rx += chunk
                        if len(rx) > (1 << 24):
                            raise ConnectionError("请求行过长")
                        nl = rx.find(b"\n")
                    line = bytes(rx[:nl])
                    del rx[: nl + 1]
                except socket.timeout:
                    continue
                obj = json.loads(line.decode("utf-8"))
                jpeg = base64.b64decode(obj["jpeg"], validate=True)
                with lock:
                    dets, infer_ms = handler(jpeg, obj)
                send_line(conn, {"hands": dets, "infer_ms": round(float(infer_ms), 3), "t_ns": obj.get("t_ns")})
        except (ConnectionError, json.JSONDecodeError, ValueError, KeyError, OSError):
            pass


def serve_with_handler(host: str, port: int, handler, ready_cb=None, stop_event=None) -> int:
    """TCP 行协议服务循环。handler(jpeg_bytes, req_dict) -> (dets, infer_ms)。每个连接一个线程，handler 一次只跑一个。"""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(4)
    srv.settimeout(0.5)
    if ready_cb is not None:
        ready_cb(srv.getsockname()[1])
    lock = threading.Lock()
    try:
        while stop_event is None or not stop_event.is_set():
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            threading.Thread(target=_serve_conn, args=(conn, handler, lock, stop_event), daemon=True).start()
    except KeyboardInterrupt:
        print("\n检测服务退出", flush=True)
    finally:
        srv.close()
    return 0


def serve(host: str, port: int, weights: Path, mobileclip: Path, device: str, conf: float,
          imgsz: int, classes: list[str], show: bool = False) -> int:
    t0 = time.perf_counter()
    try:
        model = load_yoloe(weights, mobileclip, classes)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 2
    import numpy as np

    display = DisplayThread() if show else None
    blank = np.zeros((480, 848, 3), np.uint8)
    _, warm_ms = predict_hands(model, blank, device, conf, imgsz, classes)
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"检测服务已就绪：{host}:{port}（加载+预热 {load_ms:.0f} ms，预热帧 {warm_ms:.1f} ms，"
          f"检测词 {classes}，conf ≥ {conf:g}，设备 {device}，imgsz {imgsz}，show={'开' if show else '关'}）",
          flush=True)

    last_real = [-float("inf")]

    def handle(jpeg: bytes, obj: dict):
        if isinstance(obj.get("hud"), dict) and obj["hud"].get("preview"):
            if time.monotonic() - last_real[0] < 0.5:      # 递交正在用检测：预览让路
                return [], 0.0
        else:
            last_real[0] = time.monotonic()
        bgr = decode_frame_bgr(jpeg)
        dets, infer_ms = predict_hands(model, bgr, device, conf, imgsz, classes)
        if display is not None:
            hud = obj.get("hud") if isinstance(obj.get("hud"), dict) else None
            try:
                display.push(draw_overlay(bgr, dets, hud))
            except Exception:
                pass
        return dets, infer_ms

    try:
        return serve_with_handler(host, port, handle)
    finally:
        if display is not None:
            display.stop()


def probe(weights: Path, mobileclip: Path, device: str, conf: float, imgsz: int, classes: list[str]) -> int:
    t0 = time.perf_counter()
    try:
        model = load_yoloe(weights, mobileclip, classes)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 2
    load_ms = (time.perf_counter() - t0) * 1000.0
    import numpy as np

    blank = np.zeros((480, 848, 3), np.uint8)
    times = []
    last_n = 0
    for _ in range(6):
        dets, ms = predict_hands(model, blank, device, conf, imgsz, classes)
        times.append(round(ms, 1))
        last_n = len(dets)
    print(f"YOLOE 加载 {load_ms:.0f} ms；检测词 {classes}；设备 {device}；imgsz {imgsz}；conf ≥ {conf:g}")
    print("6 次推理（首次含预热）：" + " ".join(f"{t} ms" for t in times) + f"；空白图检出 {last_n} 个框")
    return 0


def serve_fake(host: str, port: int, mode: str, bottle_bbox: list[int], bottle_conf: float,
               person_bbox: list[int], person_conf: float, person_delay_s: float = 0.0,
               ready_cb=None, stop_event=None) -> int:
    """测试用假检测 TCP 服务（v5）：
    - bottle_and_person：始终返回 bottle，首包 person_delay_s 秒后叠加 person 框（条件 B 用）
    - bottle_only：只返回 bottle 框，无人（条件 A / 超时 put_back 用）
    - no_bottle：空列表（bottle_not_found 用）
    - silent：不回复（模拟掉线）
    """
    first_t = [None]

    def handle(_jpeg: bytes, _obj: dict):
        now = time.monotonic()
        if first_t[0] is None:
            first_t[0] = now
        if mode == "silent":
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline and (stop_event is None or not stop_event.is_set()):
                time.sleep(0.05)
            raise ConnectionError("fake silent drop")
        if mode == "no_bottle":
            return [], 1.0
        dets = [{"bbox": list(bottle_bbox), "conf": float(bottle_conf), "cls": "bottle"}]
        if mode == "bottle_and_person" and (now - first_t[0]) >= person_delay_s:
            dets.append({"bbox": list(person_bbox), "conf": float(person_conf), "cls": "person"})
        return dets, 1.5

    print(f"假检测服务已就绪：{host}:{port}（mode={mode}，bottle={bottle_bbox}@{bottle_conf:g}，"
          f"person={person_bbox}@{person_conf:g} delay={person_delay_s:g}s）", flush=True)
    return serve_with_handler(host, port, handle, ready_cb=ready_cb, stop_event=stop_event)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="监听地址（默认 %(default)s）")
    ap.add_argument("--port", type=int, default=parse_endpoint(DEFAULT_ENDPOINT)[1], help="监听端口（默认 %(default)s）")
    ap.add_argument("--classes", default=",".join(DEFAULT_CLASSES),
                    help="YOLOE 开放词表提示词，逗号分隔（默认 %(default)s）")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="YOLOE 权重路径（默认 %(default)s）")
    ap.add_argument("--mobileclip", type=Path, default=DEFAULT_MOBILECLIP, help="文本编码器路径（默认 %(default)s）")
    ap.add_argument("--device", default="cuda:0", help="推理设备：cuda:0 / cpu（默认 %(default)s）")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF, help="检测置信度下限（默认 %(default)s）")
    ap.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="推理输入尺寸（默认 %(default)s）")
    ap.add_argument("--show", action="store_true", help="上位机本机弹窗显示画面、bottle_box、person 覆盖比和计时")
    ap.add_argument("--probe", action="store_true", help="加载模型并测空白图推理耗时后退出（不启服务）")
    ap.add_argument("--fake-mode", choices=("bottle_and_person", "bottle_only", "no_bottle", "silent"),
                    default=None, help="测试用假检测服务（不加载 YOLOE）")
    ap.add_argument("--fake-bottle-bbox", default="540,180,680,340", help="假 bottle 框（默认 %(default)s）")
    ap.add_argument("--fake-bottle-conf", type=float, default=0.72, help="假 bottle 置信度（默认 %(default)s）")
    ap.add_argument("--fake-person-bbox", default="500,140,740,420", help="假 person 框（默认 %(default)s）")
    ap.add_argument("--fake-person-conf", type=float, default=0.82, help="假 person 置信度（默认 %(default)s）")
    ap.add_argument("--fake-person-delay-s", type=float, default=0.0, help="首包 N 秒后才返回 person 框（默认 0）")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.fake_mode is not None:
        b_bbox = [int(round(float(v))) for v in args.fake_bottle_bbox.split(",")]
        p_bbox = [int(round(float(v))) for v in args.fake_person_bbox.split(",")]
        return serve_fake(args.host, args.port, args.fake_mode, b_bbox, args.fake_bottle_conf,
                          p_bbox, args.fake_person_conf, args.fake_person_delay_s)
    classes = parse_classes(args.classes)
    if args.probe:
        return probe(args.weights, args.mobileclip, args.device, args.conf, args.imgsz, classes)
    return serve(args.host, args.port, args.weights, args.mobileclip, args.device, args.conf,
                 args.imgsz, classes, show=args.show)


if __name__ == "__main__":
    sys.exit(main())
