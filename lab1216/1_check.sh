#!/bin/bash
# 第 1 步：检查（不会飞）。在仓库文件夹里运行：bash lab1216/1_check.sh
cd "$(dirname "$0")/.." || exit 1
C=lsy_drone_racing/control
echo "======== 文件夹：$PWD    分支：$(git branch --show-current 2>/dev/null)（应为 u33-1223）"
echo "======== 权重 md5（必须以 a2b27d7c 开头 = u33）："
md5sum $C/race_ppo.npz
echo "======== 无人机编号（要和助教给的一样）："
grep -A2 "deploy.drones" config/level3.toml | grep -E "id =|channel ="
grep -E '^file|^control_mode' config/level3.toml
echo "======== 测试控制器能不能加载："
if command -v pixi >/dev/null; then PY="pixi run -e deploy python"; else PY=python; fi
$PY -c "import lsy_drone_racing.control.race_ppo as m; print('OK 没问题')" || echo "!!!!!!!! 出错了：拍照"
echo "======== 测试记录脚本能不能加载："
$PY -c "import ast; ast.parse(open('lab1216/deploy_log.py').read()); print('OK 没问题')"
