#!/usr/bin/env bash
# 机械臂走到拍照姿态（会动）。
cd "$(dirname "$0")/../../.."
source deploy/env.sh real "${D1T_IFACE:-enp5s0}" "" sdk
exec ~/vg-venv/bin/python -m d1t_sdk joint 0,-70,70,0,15,0
