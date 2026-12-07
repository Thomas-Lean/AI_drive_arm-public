#!/usr/bin/env bash
# 夹住饮料（夹爪会动）。
cd "$(dirname "$0")/../../.."
source deploy/env.sh real "${D1T_IFACE:-enp5s0}" "" sdk
exec ~/vg-venv/bin/python -m d1t_sdk gripper 49
