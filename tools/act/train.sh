#!/usr/bin/env bash
# train.sh — ACT 训练（4090 工作站）：包一层 lerobot-train。主体在 train_run.py，这里只负责用当前环境的 Python 跑它。
#
# 用法（先激活训练环境：source ~/venvs/lerobot/bin/activate，再 cd 到仓库根目录）：
#   bash tools/act/train.sh <数据集目录> <输出目录> --probe            # 先跑：只训 200 步，看每步耗时、显存峰值、估总时长
#   bash tools/act/train.sh <数据集目录> <输出目录> [--steps N] [--batch B]   # 正式训：其余全是 LeRobot 默认超参
#   其它选项和「-- 之后原样透传」见 train_run.py 的说明（bash tools/act/train.sh --help）。
# 输出目录必须还不存在（lerobot-train 不覆盖）。ALL_PROXY=socks:// 的坑在 train_run.py 里自动处理。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
exec "${PYTHON:-python3}" "$ROOT/tools/act/train_run.py" "$@"
