#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"
LOG_DIR="$PROJECT_ROOT/runs"

DATASET="${1:-yolo_dataset_v2}"
RUN_NAME="${2:-luma_yolo11n_640}"
EPOCHS="${3:-80}"
IMGSZ="${4:-640}"
BATCH="${5:-16}"
LOG_FILE="$LOG_DIR/${RUN_NAME}_train.log"

mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"

# Pick a Python interpreter that has working _lzma (required by torchvision)
PYTHON_BIN=""
for cand in \
  "$HOME/.pyenv/versions/3.12.8/bin/python3" \
  "/opt/homebrew/bin/python3.12" \
  "/opt/homebrew/bin/python3.11" \
  "/opt/homebrew/bin/python3" \
  "$(command -v python3)"; do
  if [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c "import lzma" >/dev/null 2>&1; then
    PYTHON_BIN="$cand"
    break
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "ERROR: No python3 with _lzma support found." >&2
  exit 1
fi

if [ -x "$VENV_DIR/bin/python" ] && ! "$VENV_DIR/bin/python" -c "import lzma" >/dev/null 2>&1; then
  echo "=== Recreating venv because existing Python lacks _lzma ==="
  rm -rf "$VENV_DIR"
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "=== [1/3] Creating isolated venv with $PYTHON_BIN ==="
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

echo "=== [2/3] Ensuring dependencies from requirements.txt ==="
pip install --upgrade pip
pip install -r "$PROJECT_ROOT/requirements.txt"

echo "=== [3/3] Starting YOLO11n MPS Training (logs -> $LOG_FILE) ==="
python -u "$PROJECT_ROOT/scripts/train_local_mps.py" \
  --dataset "$DATASET" \
  --name "$RUN_NAME" \
  --epochs "$EPOCHS" \
  --imgsz "$IMGSZ" \
  --batch "$BATCH" \
  2>&1 | tee "$LOG_FILE"
