#!/usr/bin/env bash
# 张开夹爪，再走到递交位（会动）。
cd "$(dirname "$0")/../../.."
source deploy/env.sh real "${D1T_IFACE:-enp5s0}" "" sdk
~/vg-venv/bin/python -m d1t_sdk gripper 70
exec ~/vg-venv/bin/python -m d1t_sdk joint 0,-20,20,0,20,0
