#!/usr/bin/env bash
# setup_env.sh — 建录制器的 Python 3.12 环境 ~/.venvs/lerobot-0.7.0（uv）。
#
# 用法（上位机）：bash tools/recorder/setup_env.sh            # 重跑安全：venv 已存在就跳过创建，包按下面的清单补齐
#   环境变量：VENV=/别/的/路径（默认 ~/.venvs/lerobot-0.7.0）
# 前提：已装 uv（没有：curl -LsSf https://astral.sh/uv/install.sh | sh）、gcc、
#       /usr/local/lib 下有控制器的 libddsc（Cyclone DDS 0.10.2；bash deploy/setup_host.sh 会认到它）。
#
# 为什么这么装：
# - LeRobot 0.7.0 要 Python ≥ 3.12；torch 装 CPU 版（录制和检查只用 CPU，省几个 GB）。
# - DDS 绑定必须是 cyclonedds 0.10.2：PyPI 上 0.10.2 没有 3.12 的轮子，而 3.12 能装的 11.x 一连上控制器，
#   控制器就段错误。所以源码编 0.10.2，链接系统里控制器用的那份 libddsc；装完硬校验版本号。
# - 相机：腕部画面来自 TeleRobot（JPEG，用 OpenCV 解），第二路是 OpenCV V4L2，都不需要 pyrealsense2。
# - 视频：编码库在 av 轮子里自带（libsvtav1、libx264），不依赖系统 ffmpeg；解码 torchcodec 找不到系统
#   FFmpeg 时 LeRobot 自动回退 pyav，只打一条告警。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="${VENV:-$HOME/.venvs/lerobot-0.7.0}"
PY="$VENV/bin/python"
LEROBOT_PKG="lerobot[dataset,av-dep,accelerate-dep]==0.7.0"   # 读写数据集、解码、训练冒烟验证要的

command -v uv >/dev/null || { echo "没装 uv：curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
[ -x "$PY" ] || uv venv "$VENV" --python 3.12

if ls /usr/local/lib/libddsc.so* >/dev/null 2>&1; then
  echo "== DDS 绑定：源码编 cyclonedds 0.10.2（链接 /usr/local/lib 的 libddsc）=="
  CYCLONEDDS_HOME=/usr/local uv pip install --python "$PY" --no-binary cyclonedds "cyclonedds==0.10.2"
else
  echo "警告：/usr/local/lib 下没有 libddsc，跳过 DDS 绑定。录制器连不上臂；先 bash deploy/setup_host.sh" >&2
fi
echo "== torch（CPU 版）=="
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cpu torch torchvision torchcodec
echo "== LeRobot 0.7.0 和其余依赖 =="
uv pip install --python "$PY" "$LEROBOT_PKG" matplotlib pyzmq numpy scipy

echo "== 自检 =="
"$PY" - <<'PY'
import importlib.metadata as m
import lerobot, torch
print("python", ".".join(map(str, __import__("sys").version_info[:3])), "| lerobot", lerobot.__version__,
      "| torch", torch.__version__, "| numpy", m.version("numpy"))
try:
    import cyclonedds
    v = m.version("cyclonedds")
    assert v == "0.10.2", v
    print("cyclonedds", v, "（OK：与控制器一致）")
except AssertionError:
    raise SystemExit(f"cyclonedds 是 {v}，必须是 0.10.2：11.x 会让控制器段错误。"
                     "uv pip uninstall cyclonedds 后重跑本脚本")
except ImportError:
    print("cyclonedds 未装（这台机器不用连臂就没关系）")
import av
enc = av.codecs_available
print("av", av.__version__, "| 编码器:", {c: (c in enc) for c in ("libsvtav1", "libx264")})
import cv2, zmq
print("cv2", cv2.__version__, "| pyzmq", zmq.__version__)
PY
echo "== 离线测试（不连臂、不开相机）=="
rc=0
for t in test_recorder.py test_compare_replay.py test_replay.py test_lock_status.py; do
  out="$("$PY" "tools/recorder/$t" 2>&1)" || rc=1
  echo "$t：$(echo "$out" | grep -a "^Ran \|^OK\|^FAILED" | tr '\n' ' ')"
done
[ "$rc" = 0 ] || { echo "离线测试没全过：单个重跑看细节，例 $PY tools/recorder/test_recorder.py" >&2; exit 1; }
echo "完成：$PY"
