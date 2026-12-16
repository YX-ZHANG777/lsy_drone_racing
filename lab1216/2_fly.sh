#!/bin/bash
# 第 2 步：飞 u32 + 记日志。每飞一次运行一次：bash lab1216/2_fly.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p lab1216/logs
echo "u32 md5: $(md5sum lsy_drone_racing/control/race_ppo.npz | cut -c1-8)   $(date +%H:%M:%S)" | tee -a lab1216/logs/flights.txt
if command -v pixi >/dev/null; then PY="pixi run -e deploy python"; else PY=python; fi
RL_LOG=$PWD/lab1216/logs/run $PY scripts/deploy.py --config level3.toml 2>&1 | tee -a lab1216/logs/terminal.txt
