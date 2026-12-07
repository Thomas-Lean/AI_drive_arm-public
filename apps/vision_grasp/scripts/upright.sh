#!/usr/bin/env bash
# 竖抓饮料（会动）：1 可乐 / 2 雪碧 / 3 水，r 松爪，q 退出。
cd "$(dirname "$0")/../../.."
source deploy/env.sh real "${D1T_IFACE:-enp5s0}" "" sdk
export DISPLAY=:0
exec ~/vg-venv/bin/python -W ignore apps/vision_grasp/grasp_upright.py --config apps/vision_grasp/config/drinks.yaml
