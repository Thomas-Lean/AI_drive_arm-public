#!/usr/bin/env bash
# 只读记录拉瓶信号，不发运动命令。
cd "$(dirname "$0")/../../.."
source deploy/env.sh real "${D1T_IFACE:-enp5s0}" "" sdk
exec ~/vg-venv/bin/python apps/vision_grasp/scripts/pull_probe.py --role 8 --out-dir apps/vision_grasp/data/pull-new
