#!/usr/bin/env bash
# ------------------------------------------------------------------
# Verify Alembic migrations are up-to-date with SQLAlchemy models.
# Exit 0 = clean, exit 1 = pending schema drift detected.
#
# Usage:
#   bash scripts/check_migrations.sh          # from project root
#   pre-commit run alembic-check              # via pre-commit hook
#
# Both code paths require a live database connection — Alembic needs
# to compare SQLAlchemy model metadata against the actual DB schema.
# Set DATABASE_URL or DB_HOST/DB_PORT/DB_NAME/DB_USER/DB_PASSWORD
# env vars before running.
#
# The script tries `alembic check` first (requires alembic >=1.12).
# When that command is unavailable it falls back to a dry-run
# autogenerate and inspects the output for pending changes.
# ------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

_cleanup_drift_files() {
    find alembic/versions -name "*_ci_drift_check*" -delete 2>/dev/null || true
    find alembic/versions -name "*_ci_check*" -delete 2>/dev/null || true
}

# ── Attempt 1: `alembic check` (fast, requires alembic >=1.12) ──
if alembic check 2>/dev/null; then
    echo "Alembic migrations are up-to-date"
    exit 0
fi

# ── Attempt 2: dry-run autogenerate ──────────────────────────────
echo "alembic check unavailable or failed — running autogenerate comparison"

TMPFILE=$(mktemp)
trap 'rm -f "$TMPFILE"; _cleanup_drift_files' EXIT

if alembic revision --autogenerate -m "_ci_drift_check" --rev-id _ci_check >"$TMPFILE" 2>&1; then
    if grep -qi "No changes" "$TMPFILE" 2>/dev/null; then
        echo "No schema drift detected"
        exit 0
    fi
fi

echo "Schema drift detected — run: alembic revision --autogenerate -m 'describe your change'"
exit 1
