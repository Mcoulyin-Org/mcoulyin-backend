#!/usr/bin/env bash
# Fresh-clone reproducibility check for P3 (PRD §9: Sat 10:30 / pre-submission).
# Clones the repo into a clean temp dir, verifies git hygiene, runs `uv sync --locked`,
# `make models`, `make fetch-index`, `make check`, `./run` on a small smoke task file,
# and `scripts/validate_answers.py`.
#
# Usage:
#   scripts/fresh_clone_check.sh [options]
#
# Options:
#   --repo URL          Git URL or local path to clone (default: current repo root)
#   --branch NAME       Branch or tag to clone (default: current HEAD)
#   --env FILE          Env file to copy as .env (default: .env.submission if present, else .env)
#   --index-url URL     Prebuilt Qdrant tarball URL/path for `make fetch-index`
#   --release TAG       GitHub Release tag for `make fetch-index` (e.g. h4.2-corpus-layout)
#   --reuse-models      Symlink local ./models instead of running `make models` (fast/offline)
#   --reuse-index       Pack local ./data/qdrant to a temp tarball and test `make fetch-index`
#   --tasks FILE        Tasks JSON file to run (default: built-in 2-task FR+AR smoke file)
#   --no-bootstrap      Pass --no-bootstrap to ./run (offline schema-only smoke test)
#   --skip-check        Skip `make check` inside the fresh clone
#   --keep              Do not delete the temporary clone directory on exit
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$ROOT"
BRANCH=""
ENV_FILE=""
INDEX_URL_ARG="${INDEX_URL:-}"
INDEX_RELEASE_ARG=""
REUSE_MODELS=0
REUSE_INDEX=0
TASKS_FILE=""
NO_BOOTSTRAP=0
SKIP_CHECK=0
KEEP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --env) ENV_FILE="$2"; shift 2 ;;
    --index-url) INDEX_URL_ARG="$2"; shift 2 ;;
    --release) INDEX_RELEASE_ARG="$2"; shift 2 ;;
    --reuse-models) REUSE_MODELS=1; shift ;;
    --reuse-index) REUSE_INDEX=1; shift ;;
    --tasks) TASKS_FILE="$2"; shift 2 ;;
    --no-bootstrap) NO_BOOTSTRAP=1; shift ;;
    --skip-check) SKIP_CHECK=1; shift ;;
    --keep) KEEP=1; shift ;;
    -h|--help)
      sed -n '2,22p' "$0"
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$ENV_FILE" ]]; then
  if [[ -f "$ROOT/.env.submission" ]]; then
    ENV_FILE="$ROOT/.env.submission"
  elif [[ -f "$ROOT/.env" ]]; then
    ENV_FILE="$ROOT/.env"
  fi
fi

WORK="$(mktemp -d -t fresh-clone-check.XXXXXX)"
cleanup() {
  if [[ "$KEEP" -eq 0 ]]; then
    rm -rf "$WORK"
  else
    echo "kept temporary clone at $WORK"
  fi
}
trap cleanup EXIT

CLONE_DIR="$WORK/repo"
echo "==> [1/7] Cloning $REPO -> $CLONE_DIR"
CLONE_ARGS=(git clone --depth 1)
if [[ -n "$BRANCH" ]]; then
  CLONE_ARGS+=(--branch "$BRANCH")
fi
"${CLONE_ARGS[@]}" "$REPO" "$CLONE_DIR"

cd "$CLONE_DIR"

echo "==> [2/7] Checking git hygiene (no secrets, PDFs, passages, vectors, or models tracked)"
FORBIDDEN="$(git ls-files | grep -E '^(\.env$|\.env\.submission$|models/|data/(pdf|passages|vectors|qdrant)/)' || true)"
if [[ -n "$FORBIDDEN" ]]; then
  echo "FAIL: forbidden files are tracked in git:" >&2
  echo "$FORBIDDEN" >&2
  exit 1
fi
echo "OK: tracked file list is clean"

if [[ -n "$ENV_FILE" && -f "$ENV_FILE" ]]; then
  cp "$ENV_FILE" "$CLONE_DIR/.env"
  echo "Copied $(basename "$ENV_FILE") -> .env"
else
  echo "No .env.submission / .env provided; running without API keys"
fi

echo "==> [3/7] Installing locked dependencies (uv sync --locked)"
uv sync --locked

echo "==> [4/7] Preparing local models"
if [[ "$REUSE_MODELS" -eq 1 && -d "$ROOT/models" ]]; then
  ln -s "$ROOT/models" "$CLONE_DIR/models"
  echo "Reused local models via symlink"
else
  make models
fi

echo "==> [5/7] Fetching Qdrant index"
if [[ -n "$INDEX_URL_ARG" ]]; then
  INDEX_URL="$INDEX_URL_ARG" make fetch-index
elif [[ -n "$INDEX_RELEASE_ARG" ]]; then
  INDEX_RELEASE="$INDEX_RELEASE_ARG" make fetch-index
elif [[ -f "$CLONE_DIR/.env" ]] && grep -qE '^INDEX_URL=.+' "$CLONE_DIR/.env"; then
  ENV_INDEX_URL="$(grep -E '^INDEX_URL=' "$CLONE_DIR/.env" | tail -n 1 | cut -d= -f2-)"
  INDEX_URL="$ENV_INDEX_URL" make fetch-index
elif [[ "$REUSE_INDEX" -eq 1 && -f "$ROOT/data/qdrant/meta.json" ]]; then
  LOCAL_TAR="$WORK/local_qdrant.tar.gz"
  tar -czf "$LOCAL_TAR" -C "$ROOT/data" qdrant
  INDEX_URL="$LOCAL_TAR" make fetch-index
elif [[ -f "$CLONE_DIR/.env" ]] && grep -qE '^INDEX_RELEASE=.+' "$CLONE_DIR/.env"; then
  ENV_INDEX_RELEASE="$(grep -E '^INDEX_RELEASE=' "$CLONE_DIR/.env" | tail -n 1 | cut -d= -f2-)"
  INDEX_RELEASE="$ENV_INDEX_RELEASE" make fetch-index
else
  echo "SKIP: neither INDEX_URL nor INDEX_RELEASE set (pass --release, --index-url, or --reuse-index)"
fi

if [[ "$SKIP_CHECK" -eq 0 ]]; then
  echo "==> [6/7] Running make check"
  make check
else
  echo "==> [6/7] Skipping make check (--skip-check)"
fi

echo "==> [7/7] Running ./run smoke test + validate_answers.py"
SMOKE_TASKS="$WORK/smoke_tasks.json"
SMOKE_OUT="$WORK/smoke_answers.json"
if [[ -n "$TASKS_FILE" ]]; then
  cp "$TASKS_FILE" "$SMOKE_TASKS"
else
  cat > "$SMOKE_TASKS" <<'JSON'
[
  {
    "id": "smoke-fr-1",
    "question": "Quel est le délai de recours prévu par la loi sur les marchés publics ?"
  },
  {
    "id": "smoke-ar-1",
    "question": "ما هي مدة العطلة السنوية في قانون العمل؟"
  }
]
JSON
fi

RUN_ARGS=("$SMOKE_TASKS" "$SMOKE_OUT" --no-resume)
if [[ "$NO_BOOTSTRAP" -eq 1 ]]; then
  RUN_ARGS+=(--no-bootstrap)
fi

./run "${RUN_ARGS[@]}"
uv run python scripts/validate_answers.py "$SMOKE_OUT" --tasks "$SMOKE_TASKS"

echo "PASS: fresh-clone check succeeded."
