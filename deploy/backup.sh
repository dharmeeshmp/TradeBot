#!/usr/bin/env bash
set -euo pipefail

BOT_DIR="${BOT_DIR:-$HOME/flattrade_bot}"
DB_FILE="$BOT_DIR/data/tradebot.db"
BACKUP_DIR="$BOT_DIR/data/backups"
RETENTION_DAYS="${RETENTION_DAYS:-14}"

if [[ ! -f "$DB_FILE" ]]; then
  echo "Database not found: $DB_FILE" >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_FILE="$BACKUP_DIR/tradebot_${STAMP}.db"

# Safe online SQLite WAL backup
sqlite3 "$DB_FILE" ".backup '$OUT_FILE'"
chmod 0600 "$OUT_FILE"

# Prune backups older than RETENTION_DAYS
find "$BACKUP_DIR" -type f -name 'tradebot_*.db' -mtime +"$RETENTION_DAYS" -delete

echo "Backup created: $OUT_FILE"
