#!/bin/bash
# 第 2 步：飞 + 完整记录。每飞一次运行一次：bash lab1216/2_fly.sh
# 默认 level3.toml；用别的配置：bash lab1216/2_fly.sh level2.toml
cd "$(dirname "$0")/.." || exit 1
mkdir -p lab1216/logs
if command -v pixi >/dev/null; then PY="pixi run -e deploy python"; else PY=python; fi
$PY -u lab1216/deploy_log.py --config "${1:-level3.toml}" 2>&1 | tee -a lab1216/logs/terminal.txt
