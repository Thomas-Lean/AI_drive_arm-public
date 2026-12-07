#!/usr/bin/env bash
# 实时检测三种饮料，带 BAS 坐标。按 q 退出。
cd "$(dirname "$0")/../../.."
source deploy/env.sh real "${D1T_IFACE:-enp5s0}" "" record
export DISPLAY=:0
exec ~/vg-venv/bin/python -W ignore apps/vision_grasp/yolo_detect.py --config apps/vision_grasp/config/drinks.yaml
