#!/usr/bin/env bash
# 松爪测试（夹爪会动，手臂不动）。
cd "$(dirname "$0")/../../.."
source deploy/env.sh real "${D1T_IFACE:-enp5s0}" "" sdk
exec ~/vg-venv/bin/python apps/vision_grasp/scripts/release_test.py
