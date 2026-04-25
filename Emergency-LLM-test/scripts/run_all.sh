#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "[1/4] 准备 Python 虚拟环境..."
if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate

echo "[2/4] 安装依赖..."
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "[3/4] 构建知识图谱索引..."
python generateData.py

echo "[4/4] 启动后端服务..."
echo "服务地址: http://0.0.0.0:5666"
python app.py
