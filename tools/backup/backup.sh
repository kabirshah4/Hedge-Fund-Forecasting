#!/bin/bash
# Mirror everything costly to recreate into ~/Research-Backups/hedge-fund-paper/latest
# (incremental; safe to run any time). Raw SEC/news downloads are not copied:
# they can be re-downloaded, and they are too large for the disk.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/../.." && pwd)"
DST="$HOME/Research-Backups/hedge-fund-paper/latest"
mkdir -p "$DST"
rsync -a --delete \
  --include='/data/' --include='/data/processed***' --include='/data/fund_list*' \
  --include='/data/raw/' --include='/data/raw/13f_legacy***' --include='/data/raw/frames***' \
  --include='/experiments***' --include='/paper***' --include='/src***' --include='/tools***' \
  --include='/docs***' --include='/STATUS.md' --include='/README.md' \
  --exclude='*' "$SRC/" "$DST/"
LOGS=/private/tmp/claude-501/s/009225825101/scratchpad/rebuild
[ -d "$LOGS" ] && rsync -a "$LOGS/" "$DST/logs/"
date > "$DST/LAST_BACKUP.txt"
echo "backup ok: $DST ($(du -sh "$DST" | cut -f1))"
