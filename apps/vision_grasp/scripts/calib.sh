#!/usr/bin/env bash
# 手眼标定：机械臂自动走 32 个点。中止：预览窗按 q 或终端 Ctrl-C。
cd "$(dirname "$0")/../../.."
source deploy/env.sh real "${D1T_IFACE:-enp5s0}" "" sdk
export DISPLAY=:0
exec ~/vg-venv/bin/python -W ignore apps/vision_grasp/handeye.py --config apps/vision_grasp/config/charuco.yaml
