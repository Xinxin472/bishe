#!/usr/bin/env bash
set -euo pipefail

# Conda-only one-click runner:
# - does NOT create/use .venv
# - auto configures local jieba cache dir
# - installs requirements in current conda env
# - builds KG index
# - starts FastAPI app

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Optional: pass env name as first arg, default emergencykg
CONDA_ENV_NAME="${1:-emergencykg}"

echo "[INFO] Project root: $PROJECT_ROOT"

# If conda command exists and env is not active, try to activate.
if command -v conda >/dev/null 2>&1; then
  if [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV_NAME" ]]; then
    echo "[INFO] Activating conda env: $CONDA_ENV_NAME"
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV_NAME"
  fi
else
  echo "[ERROR] conda not found in PATH. Please install/initialize conda first."
  exit 1
fi

echo "[INFO] Python: $(which python)"
python -V

echo "[1/4] 安装依赖到当前 conda 环境..."
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "[2/4] 配置 jieba 缓存目录..."
mkdir -p ".jieba_cache"
export TMPDIR="$PROJECT_ROOT/.jieba_cache"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
echo "[INFO] TMPDIR=$TMPDIR"

echo "[3/5] 自动探测模型 API 端口并设置 OPENAI_API_BASE..."
if [[ -z "${OPENAI_API_BASE:-}" ]]; then
  if curl -s --max-time 2 "http://127.0.0.1:8000/v1/models" >/dev/null 2>&1; then
    export OPENAI_API_BASE="http://127.0.0.1:8000/v1"
    echo "[INFO] Detected model API on 8000 -> OPENAI_API_BASE=$OPENAI_API_BASE"
  elif curl -s --max-time 2 "http://127.0.0.1:8888/v1/models" >/dev/null 2>&1; then
    export OPENAI_API_BASE="http://127.0.0.1:8888/v1"
    echo "[INFO] Detected model API on 8888 -> OPENAI_API_BASE=$OPENAI_API_BASE"
  else
    echo "[WARN] Could not auto-detect model API on 8000/8888."
    echo "[WARN] You can manually set: export OPENAI_API_BASE=http://127.0.0.1:8000/v1"
  fi
else
  echo "[INFO] OPENAI_API_BASE already set: $OPENAI_API_BASE"
fi
export OPENAI_API_KEY="${OPENAI_API_KEY:-token-abc123}"
export OPENAI_CHAT_MODEL="${OPENAI_CHAT_MODEL:-qwen}"

echo "[4/5] 构建知识图谱索引..."
python generateData.py

echo "[5/5] 启动后端服务..."
APP_PORT="${APP_PORT:-5666}"
echo "[INFO] 服务地址: http://0.0.0.0:${APP_PORT}"
python -m uvicorn app:app --host 0.0.0.0 --port "${APP_PORT}"
