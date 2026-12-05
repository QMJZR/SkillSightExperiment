#!/usr/bin/env bash
# 从零恢复工作环境：代码 + 模型 + 缓存 + venv。
# 适用于服务器被清空、换机器、或新同学接手。
set -euo pipefail

ROOT="${SKILLRET_ROOT:-/root/skillret}"
REPO_URL="${SKILLRET_REPO:-git@github.com:QMJZR/SkillSightExperiment.git}"
PY="${PYTHON_BIN:-python3}"

mkdir -p "$ROOT"
cd "$ROOT"

echo "==> [1/4] 代码"
if [ ! -d repo/.git ]; then
  git clone "$REPO_URL" repo
else
  git -C repo pull --ff-only
fi

echo "==> [2/4] 模型与缓存"
export SKILLRET_ROOT="$ROOT"
"$ROOT/repo/scripts/cos_sync.sh" pull

echo "==> [3/4] 虚拟环境"
if [ ! -d venv ]; then
  "$PY" -m venv --system-site-packages venv
fi
if [ -f repo/requirements.txt ]; then
  venv/bin/pip install -q -r repo/requirements.txt
else
  echo "warn: 没有 requirements.txt，跳过 pip install"
fi

echo "==> [4/4] 自检"
venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"  gpu{i}", torch.cuda.get_device_name(i))
PY

echo
echo "bootstrap 完成。注意设置 CUDA_VISIBLE_DEVICES 避开别人的卡。"
