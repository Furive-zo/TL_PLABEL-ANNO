#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source .venv/bin/activate

# Suppress onnxruntime DRM device discovery warning (harmless, iGPU card0 has no vendor file)
export ORT_LOGGING_LEVEL=3

# ── 모드 선택 ──────────────────────────────────────────────────────────────────
# debug  : 이미지 한 장씩 표시, 아무 키나 누르면 다음 이미지 (q/ESC 종료)
# auto   : 화면 없이 전체 자동 처리, pseudo-label 저장
MODE="${1:-debug}"   # ./run.sh        → debug 모드
                     # ./run.sh auto   → auto  모드

COMMON_ARGS=(
  --weights            ckpts/yoloe-26x-seg.pt
  --source             ./datasets/techno_tl/images/
  --use-vp-roi
  --refer-dir          refer_images
  --conf               0.05
  --classifier-weights ./ckpts/model-20000.onnx
  --classifier-input-w 256
  --classifier-input-h 128
  --classifier-threshold 0.5
  --classifier-swap-rb
  --classifier-max-unknown 10
  --min-ar             2.0
  --max-ar             4.5
  --pseudo-label-dir   ./datasets/techno_tl/labels
  --refs-per-class 1
  --imgsz 960
)

if [[ "$MODE" == "auto" ]]; then
  echo "[AUTO] 전체 자동 pseudo-labeling 시작..."
  python3 realtime_traffic_light.py "${COMMON_ARGS[@]}" --headless
  echo "[AUTO] 완료"
else
  echo "[DEBUG] 한 프레임씩 디버그 모드 (아무 키 → 다음, q/ESC → 종료)"
  python3 realtime_traffic_light.py "${COMMON_ARGS[@]}" --view-scale 0.5
fi
