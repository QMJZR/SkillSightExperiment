#!/usr/bin/env bash
# 备份本地工作区到腾讯云 COS，或从 COS 恢复。
# 用法:
#   ./scripts/cos_sync.sh push    本地 -> COS（只增不删）
#   ./scripts/cos_sync.sh pull    COS -> 本地
#   ./scripts/cos_sync.sh size    查看云端占用
#   ./scripts/cos_sync.sh ls      查看云端目录
set -euo pipefail

REMOTE="${COS_REMOTE:-cos}"
BUCKET="${COS_BUCKET:-skillsight-1551317033}"
ROOT="${SKILLRET_ROOT:-/root/skillret}"

ACTION="${1:-push}"

# 需要备份的目录（相对于 ROOT）。runs 体积小但价值高，也一起传。
ITEMS=(models cache runs data)

need_rclone() {
  command -v rclone >/dev/null 2>&1 || {
    echo "rclone 未安装。见 docs/cos_setup.md" >&2
    exit 1
  }
}

push() {
  for it in "${ITEMS[@]}"; do
    src="$ROOT/$it"
    if [ ! -d "$src" ]; then
      echo "skip $it (不存在)"
      continue
    fi
    echo "==> push $it"
    rclone copy "$src" "$REMOTE:$BUCKET/$it" \
      --transfers 4 --checkers 8 --progress
  done
}

pull() {
  for it in "${ITEMS[@]}"; do
    echo "==> pull $it"
    mkdir -p "$ROOT/$it"
    rclone copy "$REMOTE:$BUCKET/$it" "$ROOT/$it" \
      --transfers 4 --checkers 8 --progress
  done
}

need_rclone

case "$ACTION" in
  push) push ;;
  pull) pull ;;
  size) rclone size "$REMOTE:$BUCKET" ;;
  ls)   rclone lsd "$REMOTE:$BUCKET" ;;
  *)
    echo "usage: $0 [push|pull|size|ls]" >&2
    exit 1
    ;;
esac
