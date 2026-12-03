# -*- coding: utf-8 -*-
"""LeRobotWriter — 一条示范写进 LeRobot 0.7.0 数据集（create / add_frame / save_episode / finalize）。

数据集长这样（LeRobot v3.0 格式）：
    <root>/meta/info.json、stats.json、tasks.parquet、episodes/…
    <root>/data/chunk-000/file-000.parquet          每帧一行：关节、各路时间戳
    <root>/videos/observation.images.<相机>/…mp4    每条每路一个视频，按块拼成文件
特征：
    observation.images.wrist   video  3×高×宽    腕部（经 TeleRobot 取图，JPEG）
    observation.images.side    video  3×高×宽    第二路（三星，OpenCV V4L2）
    observation.state          float32 (7,)   J0–J5 实测 URDF 角 + J6 实测舵机角（度）
    action                     float32 (7,)   看到第 j 帧之后发出的命令 = q_target[j+2]，布局同上（训练用）
    q_target                   float32 (7,)   控制器上报的原始命令角（审计、逐帧复现用；不是观测，训练不读）
    timestamp_arm_ns           int64   关节帧的收帧时刻（上位机单调时钟）
    timestamp_cam_wrist_ns     int64   配到的腕部图像帧的收帧时刻（同一时钟）
    timestamp_cam_side_ns      int64   配到的第二路图像帧的收帧时刻
fps = 20，task 固定「pick up the bottle」。视频的高宽按各路相机第一帧的实际尺寸记（两路默认都是 480×848，
高×宽；格式允许两路不同）。

编码：默认 libsvtav1（LeRobot 的默认值），--vcodec h264 可换。编码库在 av 轮子里自带，
不依赖系统 ffmpeg。同一个数据集只能一种编码、同一组相机：接着录时会核对。
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# 本工具只读写本地数据集，不上 Hub。设成离线模式：LeRobot 在本地找不到数据集时会去 Hub 查版本，
# 网络一抖要等很久才报错；离线模式下它立刻失败。读写本地数据集本来就不需要 Hub。
# huggingface_hub 在导入时读这两个变量，所以必须排在导入 LeRobot 之前。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

FPS = 20
TASK = "pick up the bottle"
ROBOT_TYPE = "d1t"
JOINTS = [f"J{i}" for i in range(7)]
CAMERAS = ("wrist", "side")             # 相机名 = 数据集里的后缀，顺序固定
IMAGE_PREFIX = "observation.images."
STATE_KEY = "observation.state"
ACTION_KEY = "action"
Q_TARGET_KEY = "q_target"              # 控制器上报的原始命令角（审计用；action[j] = q_target[j+2]）
T_ARM_KEY = "timestamp_arm_ns"
DEFAULT_VCODEC = "libsvtav1"
CODECS = ("libsvtav1", "h264")


def image_key(camera: str) -> str:
    return IMAGE_PREFIX + camera


def t_cam_key(camera: str) -> str:
    return f"timestamp_cam_{camera}_ns"


def features(cameras: dict) -> dict:
    """cameras = {相机名: (高, 宽)}。

    q_target 和各路时间戳是给人查数用的附加列：名字不带 observation. 前缀，训练时不会把它们当成输入。"""
    out = {
        STATE_KEY: {"dtype": "float32", "shape": (7,), "names": {"joints": JOINTS}},
        ACTION_KEY: {"dtype": "float32", "shape": (7,), "names": {"joints": JOINTS}},
        Q_TARGET_KEY: {"dtype": "float32", "shape": (7,), "names": {"joints": JOINTS}},
        T_ARM_KEY: {"dtype": "int64", "shape": (1,), "names": None},
    }
    for camera, (height, width) in cameras.items():
        out[image_key(camera)] = {"dtype": "video", "shape": (3, height, width),
                                  "names": ["channels", "height", "width"]}
        out[t_cam_key(camera)] = {"dtype": "int64", "shape": (1,), "names": None}
    return out


def cameras_of(features_dict: dict) -> dict:
    """从数据集的特征表里读出有哪些相机 → {相机名: (高, 宽)}，按相机名排序。"""
    return {key[len(IMAGE_PREFIX):]: tuple(shape[1:]) for key, shape in
            ((k, ft["shape"]) for k, ft in features_dict.items() if k.startswith(IMAGE_PREFIX))}


def repo_id_for(root: Path) -> str:
    return "d1t/" + re.sub(r"[^A-Za-z0-9._-]", "_", root.name)


def check_dataset_dir(root) -> Path:
    """读一个数据集目录之前先看一眼。目录不是数据集 → FileNotFoundError；训练集里一条都没有 → RuntimeError。

    空数据集要在这里挡住：LeRobot 0.7.0 读不了它，会转去 Hub 上找同名数据集，离线模式下最后报的是一句
    HuggingFace 离线错误，看不出是「录的几条都被作废了」。"""
    root = Path(root)
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"{root} 不是 LeRobot 数据集目录（没有 meta/info.json）")
    if json.loads(info_path.read_text(encoding="utf-8")).get("total_episodes", 0) == 0:
        raise RuntimeError(f"{root} 的训练集里一条都没有（录制器一启动就建好了空数据集）。"
                           f"作废的条目在 {root / 'rejected'}；全都作废了就重录一条")
    return root


def load_dataset(root, video_backend: str = "pyav"):
    """LeRobot 0.7.0 读回一个本地数据集。显式用 pyav 解码：torchcodec 找不到系统 FFmpeg 时它自己会回退，
    但会先打一条告警。目录读不了时见 check_dataset_dir。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = check_dataset_dir(root)
    return LeRobotDataset(repo_id_for(root), root=root, video_backend=video_backend)


def _run_quiet(fn):
    """在 stdout / stderr 被收进临时文件的情况下跑 fn()。

    编码器（SVT-AV1、x264）每条都会往终端打一屏统计。收起来；真出错时把末尾附在报错里。"""
    tail, error, result = "", None, None
    with tempfile.TemporaryFile() as tmp:
        saved = (os.dup(1), os.dup(2))
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(tmp.fileno(), 1)
            os.dup2(tmp.fileno(), 2)
            try:
                result = fn()
            except Exception as e:
                error = e
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
            os.lseek(tmp.fileno(), 0, os.SEEK_SET)
            tail = tmp.read().decode("utf-8", "replace")[-1500:]
        finally:
            os.close(saved[0])
            os.close(saved[1])
    if error is not None:
        raise RuntimeError(f"{type(error).__name__}: {error}\n—— 数据集库 / 编码器输出末尾 ——\n{tail}"
                           ) from error
    return result


class LeRobotWriter:
    """往一个目录追加条目。训练集和作废区各用一个实例（后者 root 多一层 rejected/）。"""

    def __init__(self, root, vcodec: str = DEFAULT_VCODEC, task: str = TASK, fps: int = FPS,
                 image_writer_threads: int = 0):
        """image_writer_threads：并行写临时图像的线程数（0 = 在调用线程里写）；实测见 README「写盘用时」。"""
        if vcodec not in CODECS:
            raise ValueError(f"vcodec 只支持 {CODECS}，收到 {vcodec!r}")
        self.root = Path(root)
        self.vcodec = vcodec
        self.task = task
        self.fps = fps
        self.image_writer_threads = int(image_writer_threads)

    @property
    def n_episodes(self) -> int:
        return self._read_info().get("total_episodes", 0)

    def warmup(self, cameras: dict = None) -> None:
        """启动时就做两件事：把编码器查一遍（第一条录完才发现用不了就晚了）；目录里还没有数据集就先建一个
        空的（之后往里追加、往里写日志都行；LeRobot 只肯在不存在的目录里新建数据集）。
        cameras 缺省 = 两路各 480×848（高×宽）。录制器启动时会把各路相机第一帧的实际尺寸传进来。"""
        from lerobot.configs.video import RGBEncoderConfig
        try:
            RGBEncoderConfig(vcodec=self.vcodec)
        except ValueError as e:
            raise RuntimeError(f"编码器 {self.vcodec} 在这个环境里用不了：{e}") from e
        cameras = cameras or {c: (480, 848) for c in CAMERAS}
        if not (self.root / "meta" / "info.json").exists():
            _run_quiet(lambda: self._open(cameras).finalize())

    def _read_info(self) -> dict:
        path = self.root / "meta" / "info.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _open(self, cameras: dict):
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        repo_id = repo_id_for(self.root)
        try:
            encoder = RGBEncoderConfig(vcodec=self.vcodec)
        except ValueError as e:
            raise RuntimeError(f"编码器 {self.vcodec} 在这个环境里用不了：{e}") from e
        if (self.root / "meta" / "info.json").exists():
            ds = LeRobotDataset.resume(repo_id, root=self.root, rgb_encoder=encoder,
                                       image_writer_threads=self.image_writer_threads)
            old = dataset_codec(ds)      # 元数据里记的是码流名：libsvtav1 记成 av1
            if old is not None and old != self.vcodec:
                raise RuntimeError(f"{self.root} 已有 {old} 编码的数据，不能混着写 {self.vcodec}；"
                                   "换个目录，或 --vcodec 用回原来的")
            have = cameras_of(ds.meta.features)
            if have != cameras:
                raise RuntimeError(f"{self.root} 已有的相机是 {have}，现在要写 {cameras}：不能混；换个目录")
            return ds
        return LeRobotDataset.create(repo_id, fps=self.fps, features=features(cameras),
                                     root=self.root, robot_type=ROBOT_TYPE, rgb_encoder=encoder,
                                     image_writer_threads=self.image_writer_threads)

    def save_episode(self, episode) -> dict:
        """写一条（recorder.Episode）。返回条号、帧数、用时和这次新增的字节数。"""
        before = _dir_bytes(self.root)
        t0 = time.perf_counter()
        cameras = {c: episode.images[c][0].shape[:2] for c in episode.cameras}

        def write():
            ds = self._open(cameras)
            try:
                for i in range(len(episode)):
                    frame = {
                        STATE_KEY: np.asarray(episode.states[i], np.float32),
                        ACTION_KEY: np.asarray(episode.actions[i], np.float32),
                        Q_TARGET_KEY: np.asarray(episode.q_target[i], np.float32),
                        T_ARM_KEY: np.array([episode.t_arm[i]], np.int64),
                        "task": self.task,
                    }
                    for c in episode.cameras:
                        frame[image_key(c)] = episode.images[c][i]
                        frame[t_cam_key(c)] = np.array([episode.t_cam[c][i]], np.int64)
                    ds.add_frame(frame)
                ds.save_episode()
            finally:
                ds.finalize()      # 每条写完就收口：中途断电 / 崩溃，之前的条目仍是完整可读的数据集
            return ds.meta.total_episodes - 1

        index = _run_quiet(write)
        return {"episode_index": index, "frames": len(episode), "duration_s": episode.duration_s,
                "save_s": time.perf_counter() - t0, "bytes": _dir_bytes(self.root) - before}


def dataset_codec(ds) -> str:
    """数据集用的编码器名（libsvtav1 / h264 / …）；没有视频特征时 None。"""
    for key in ds.meta.features:
        if key.startswith(IMAGE_PREFIX):
            info = ds.meta.features[key].get("info", {})
            return {"av1": "libsvtav1"}.get(info.get("video.codec"), info.get("video.codec"))
    return None


def _dir_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file()) if Path(root).exists() else 0
