#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source .venv/bin/activate

# venv 내장 Qt5 라이브러리를 시스템 Qt5보다 우선 사용 (버전 충돌 방지)
QT5_LIB="$SCRIPT_DIR/.venv/lib/python3.10/site-packages/PyQt5/Qt5/lib"
export LD_LIBRARY_PATH="$QT5_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python3 annotator.py "${@:-./datasets/techno_tl/images/}" \
  --label-dir ./datasets/techno_tl/labels/
