#!/usr/bin/env bash
# setup_env.sh — 建上位机的推理环境 ~/.venvs/lerobot-0.7.0-cu130（uv；Python 3.12 + CUDA 版 PyTorch + LeRobot 0.7.0）。
#
# 用法（上位机）：bash tools/act/setup_env.sh            # 重跑安全：venv 已存在就跳过创建，包按下面的清单补齐
#   环境变量：VENV=/别/的/路径（默认 ~/.venvs/lerobot-0.7.0-cu130）
#             TORCH_INDEX=PyTorch 轮子源（默认 https://download.pytorch.org/whl/cu130）
# 前提：已装 uv（~/.local/bin/uv）、gcc、/usr/local/lib 下有控制器的 libddsc（同 tools/recorder/setup_env.sh）。
#
# 为什么另建一个环境、不换录制器环境里的 torch：
# - 录制器环境 ~/.venvs/lerobot-0.7.0 装的是 CPU 版 torch，录示范靠它。动它等于拿录制链路冒险；
#   这里的一切都装在新目录里，录制器环境一个包都不碰。
# - 也不借用视觉分支的 ~/.venvs/yoloe：它是 Python 3.10，LeRobot 0.7.0 要 Python ≥ 3.12。
#
# 装什么（和录制器环境同一套清单，只有 torch 换成 CUDA 版）：
# - DDS 绑定必须是 cyclonedds 0.10.2。PyPI 上 0.10.2 没有
#   3.12 的轮子，所以源码编，链接系统里控制器用的那份 libddsc；装完硬校验版本号。
# - torch 走 cu130 源：这台机器（RTX 5060 Laptop，算力 12.0，驱动 580.178）上 cu130 轮子已由视觉分支证明可用。
#   该源 cp312 可用 torch 2.14.1+cu130（torchvision 0.29.1、torchcodec 0.17.0）；
#   4090 工作站是 torch 2.15.0+cu132。checkpoint 是 safetensors + JSON 配置，两边 torch 小版本不同不影响加载。
# - 视频：训练读数据集要解码，torchcodec 找不到系统 FFmpeg 时 LeRobot 自动回退 pyav（av 轮子里自带解码库）。
#   推理只看实时画面，不解码视频。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="${VENV:-$HOME/.venvs/lerobot-0.7.0-cu130}"
PY="$VENV/bin/python"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
LEROBOT_PKG="lerobot[dataset,av-dep,accelerate-dep]==0.7.0"   # 读数据集、解码、上位机上训几步要的

if ! command -v uv >/dev/null && [ -x "$HOME/.local/bin/uv" ]; then
  export PATH="$HOME/.local/bin:$PATH"        # 非登录 shell（ssh 直接执行命令）里 uv 不在 PATH 上
fi
command -v uv >/dev/null || { echo "没装 uv：curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
[ -x "$PY" ] || uv venv "$VENV" --python 3.12

if ls /usr/local/lib/libddsc.so* >/dev/null 2>&1; then
  echo "== DDS 绑定：源码编 cyclonedds 0.10.2（链接 /usr/local/lib 的 libddsc）=="
  CYCLONEDDS_HOME=/usr/local uv pip install --python "$PY" --no-binary cyclonedds "cyclonedds==0.10.2"
else
  echo "警告：/usr/local/lib 下没有 libddsc，跳过 DDS 绑定。推理脚本连不上臂；先 bash deploy/setup_host.sh" >&2
fi
echo "== torch（CUDA 版，源 $TORCH_INDEX）=="
uv pip install --python "$PY" --index-url "$TORCH_INDEX" torch torchvision torchcodec
echo "== LeRobot 0.7.0 和其余依赖 =="
uv pip install --python "$PY" "$LEROBOT_PKG" matplotlib pyzmq numpy scipy

echo "== 自检 =="
"$PY" - <<'PY'
import importlib.metadata as m
import lerobot, torch
cuda = torch.cuda.is_available()
print("python", ".".join(map(str, __import__("sys").version_info[:3])), "| lerobot", lerobot.__version__,
      "| torch", torch.__version__, "| numpy", m.version("numpy"))
print("torch.cuda.is_available():", cuda)
if cuda:
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print(f"GPU：{p.name}，算力 {p.major}.{p.minor}，显存 {total / 2**30:.2f} GiB（空闲 {free / 2**30:.2f} GiB），"
          f"驱动 {torch.version.cuda} 运行时")
    x = torch.randn(1024, 1024, device="cuda")
    print("GPU 矩阵乘自检：", float((x @ x).sum()))
else:
    print("警告：torch.cuda.is_available() 是 False，推理会退回 CPU（见 README 已知限制）")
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
ran=0
pat="test_*.py"
"$PY" -c "import cyclonedds" 2>/dev/null || { pat="test_train_run.py"; echo "没有 DDS（只训练的机器）：只跑训练测试"; }
for t in "$ROOT"/tools/act/$pat; do
  [ -e "$t" ] || continue
  ran=$((ran + 1))
  out="$("$PY" "$t" 2>&1)" || rc=1
  echo "$(basename "$t")：$(echo "$out" | grep -a "^Ran \|^OK\|^FAILED" | tr '\n' ' ')"
done
[ "$ran" = 0 ] && echo "（$ROOT/tools/act 下还没有 test_*.py，跳过）"
[ "$rc" = 0 ] || { echo "离线测试没全过：单个重跑看细节，例 $PY tools/act/test_policy_loop.py" >&2; exit 1; }
echo "完成：$PY"
