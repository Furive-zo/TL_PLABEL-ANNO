#!/usr/bin/env python3
import argparse
import glob
import os
import time
from dataclasses import dataclass
from itertools import chain
from typing import List, Optional

import cv2
import numpy as np
from ultralytics import YOLO, YOLOE


@dataclass
class LightState:
    label: str
    confidence: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time traffic light detection + state classification using a YOLOE checkpoint"
    )
    parser.add_argument(
        "--weights",
        default="ckpts/yoloe-26x-seg.pt",
        help="Path to YOLOE checkpoint (.pt)",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or video file path (default: webcam 0)",
    )
    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument(
        "--device",
        default="",
        help="Device for inference (e.g. 'cpu', '0', '0,1'). Empty=auto",
    )
    parser.add_argument(
        "--show-all",
        action="store_true",
        help="Show all detections. Default: only traffic-light detections are drawn",
    )
    parser.add_argument(
        "--traffic-class-id",
        type=int,
        default=None,
        help="Traffic-light class id override (e.g. COCO uses 9).",
    )
    parser.add_argument(
        "--list-classes",
        action="store_true",
        help="Print model class names and exit.",
    )
    parser.add_argument(
        "--camera-scan-max",
        type=int,
        default=10,
        help="Max camera index for --source auto scan.",
    )
    parser.add_argument(
        "--use-text-prompt",
        action="store_true",
        help="Use YOLOE text prompts for state classification (red/yellow/green/green_left).",
    )
    parser.add_argument(
        "--prompt-classes",
        nargs="+",
        default=["red traffic light", "yellow traffic light", "green traffic light", "green left arrow traffic light"],
        help="Text prompt classes for YOLOE. Example: --prompt-classes 'red traffic light' 'green left arrow traffic light'",
    )
    # --- ROI-only / external-classifier mode ---
    parser.add_argument(
        "--roi-only",
        action="store_true",
        help="Skip inline state classification. Detected bboxes are passed to classify_roi() (external model hook).",
    )
    # --- Visual-prompt ROI detection ---
    parser.add_argument(
        "--use-vp-roi",
        action="store_true",
        help=(
            "Use YOLOE visual prompts for ROI detection instead of class-id / text-prompt. "
            "All refer_images references are merged into a single 'traffic_light' class."
        ),
    )
    parser.add_argument(
        "--refer-dir",
        default="refer_images",
        help="Directory containing reference images + labels/ subfolder for VP-ROI mode.",
    )
    parser.add_argument(
        "--refs-per-class",
        type=int,
        default=1,
        help="Max reference images per class loaded for VP-ROI mode (default: 1).",
    )
    parser.add_argument(
        "--view-scale",
        type=float,
        default=1.0,
        help="Display scale factor (e.g. 0.5 = half size). Default: 1.0 (no scaling).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Headless mode: skip display, auto-process all images, print progress to stdout.",
    )
    parser.add_argument(
        "--min-ar",
        type=float,
        default=2.0,
        help="Minimum aspect ratio (width/height) for accepted detections. 0 = disabled. "
             "Default 1.0: width > height (가로형만 통과)",
    )
    parser.add_argument(
        "--max-ar",
        type=float,
        default=4.5,
        help="Maximum aspect ratio (width/height) for accepted detections. 0 = disabled.",
    )
    # --- Pseudo-labeling ---
    parser.add_argument(
        "--pseudo-label-dir",
        default="",
        help="If set, save YOLO pseudo-labels (class cx cy bw bh) for conf>=0.5 detections "
             "with valid classifier state. Only applies to image dataset sources.",
    )
    # --- ONNX classifier ---
    parser.add_argument(
        "--classifier-weights",
        default="",
        help="Path to ONNX classifier (.onnx). If omitted, classify_roi() returns 'pending'.",
    )
    parser.add_argument("--classifier-input-w", type=int, default=80,
                        help="Classifier input width (default: 80)")
    parser.add_argument("--classifier-input-h", type=int, default=40,
                        help="Classifier input height (default: 40)")
    parser.add_argument("--classifier-threshold", type=float, default=0.9,
                        help="Classifier confidence threshold (default: 0.9)")
    parser.add_argument("--classifier-swap-rb", action="store_true",
                        help="Swap R/B channels before classifier inference (BGR→RGB). "
                             "Use if colors are misclassified.")
    parser.add_argument("--classifier-max-unknown", type=int, default=10,
                        help="Max consecutive unknown frames before giving up on holdover. "
                             "Default: 10")
    return parser.parse_args()


def to_source(source: str):
    return int(source) if source.isdigit() else source


def to_name_map(names) -> dict:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {int(i): str(v) for i, v in enumerate(names)}


def find_traffic_light_class_id(names) -> Optional[int]:
    for idx, name in to_name_map(names).items():
        text = str(name).lower()
        if "traffic light" in text or "traffic_light" in text or text == "trafficlight":
            return int(idx)

    # Common COCO id fallback when class names are not populated (e.g. names are "0"..."79")
    name_map = to_name_map(names)
    if 9 in name_map:
        return 9
    return None


def find_first_camera(max_index: int) -> Optional[int]:
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, _ = cap.read()
            cap.release()
            if ok:
                return idx
        else:
            cap.release()
    return None


def classify_light_state(bgr_roi: np.ndarray, mask_roi: Optional[np.ndarray] = None) -> LightState:
    if bgr_roi.size == 0:
        return LightState("unknown", 0.0)

    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, (0, 80, 70), (12, 255, 255))
    red2 = cv2.inRange(hsv, (160, 80, 70), (179, 255, 255))
    red = cv2.bitwise_or(red1, red2)
    yellow = cv2.inRange(hsv, (15, 80, 80), (40, 255, 255))
    green = cv2.inRange(hsv, (45, 70, 60), (95, 255, 255))

    if mask_roi is not None:
        if mask_roi.dtype != np.uint8:
            mask_roi = (mask_roi > 0.5).astype(np.uint8) * 255
        red = cv2.bitwise_and(red, red, mask=mask_roi)
        yellow = cv2.bitwise_and(yellow, yellow, mask=mask_roi)
        green = cv2.bitwise_and(green, green, mask=mask_roi)

    counts = {
        "red": int(cv2.countNonZero(red)),
        "yellow": int(cv2.countNonZero(yellow)),
        "green": int(cv2.countNonZero(green)),
    }

    best_label = max(counts, key=counts.get)
    total = counts["red"] + counts["yellow"] + counts["green"]

    if total < 30:
        return LightState("unknown", 0.0)

    confidence = counts[best_label] / max(total, 1)
    if confidence < 0.45:
        return LightState("unknown", confidence)

    return LightState(best_label, confidence)


def color_for_state(label: str):
    if label == "red":
        return (30, 30, 220)
    if label == "yellow":
        return (20, 200, 230)
    if label == "green_left":
        return (20, 170, 20)
    if label == "green":
        return (20, 200, 20)
    if label == "red_left":
        return (255, 0, 255)
    return (210, 210, 210)


def parse_state_from_class_name(name: str) -> str:
    text = name.lower().replace("_", " ")
    if "green" in text and ("left" in text or "arrow" in text):
        return "green_left"
    if "red" in text:
        return "red"
    if "yellow" in text or "amber" in text:
        return "yellow"
    if "green" in text:
        return "green"
    return "unknown"


# ---------------------------------------------------------------------------
# ONNX classifier
# ---------------------------------------------------------------------------
_ONNX_IDX_TO_LABEL = {
    0: "unknown",
    1: "green",
    2: "red",
    3: "yellow",
    4: "green_left",
    5: "red_left",
}

class OnnxClassifier:
    """Wraps the DGIST traffic-light ONNX model.

    Input : BGR ROI (any size) → resized to (input_h, input_w), float32, NHWC
    Output: LightState(label, confidence)
    """

    def __init__(self, onnx_path: str, input_w: int, input_h: int,
                 threshold: float = 0.9, swap_rb: bool = False, max_unknown: int = 10):
        import onnxruntime as ort
        available = ort.get_available_providers()
        providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in available]
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.input_w = input_w
        self.input_h = input_h
        self.threshold = threshold
        self.swap_rb = swap_rb
        self.max_unknown = max_unknown   # unknown 허용 연속 프레임 수
        self._last_valid: Optional[LightState] = None  # 직전 유효 결과
        self._unknown_count: int = 0                   # 연속 unknown 카운터
        self._no_det_count: int = 0                    # bbox 없는 연속 프레임 카운터
        print(f"[INFO] Classifier loaded: {onnx_path}  input=({input_w}x{input_h})  "
              f"threshold={threshold}  swap_rb={swap_rb}  max_unknown={max_unknown}")

    def classify(self, bgr_roi: np.ndarray) -> LightState:
        if bgr_roi is None or bgr_roi.size == 0:
            return self._handle_unknown()
        img = cv2.resize(bgr_roi, (self.input_w, self.input_h), interpolation=cv2.INTER_CUBIC)
        if self.swap_rb:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        batch = np.expand_dims(img, 0).astype(np.float32)   # (1, H, W, 3)
        outputs = self.session.run(None, {self.input_name: batch})[0]  # (1, num_classes)
        softmax = outputs[0]
        cls_idx = int(np.argmax(softmax))
        conf = float(softmax[cls_idx])
        if conf <= self.threshold:
            cls_idx = 0  # Unknown
        label = _ONNX_IDX_TO_LABEL.get(cls_idx, "unknown")
        result = LightState(label, conf)

        if label == "unknown":
            return self._handle_unknown()

        # 유효 결과 → 카운터 초기화 & 캐시 갱신
        self._unknown_count = 0
        self._last_valid = result
        return result

    def notify_no_detection(self) -> None:
        """bbox가 없는 프레임마다 호출. max_unknown 초과 시 캐시 리셋."""
        self._no_det_count += 1
        if self._no_det_count > self.max_unknown:
            self._last_valid = None
            self._unknown_count = 0

    def notify_detection(self) -> None:
        """bbox가 있는 프레임마다 호출. no-det 카운터 리셋."""
        self._no_det_count = 0

    def _handle_unknown(self) -> LightState:
        """unknown 결과 처리: max_unknown 프레임 이내면 직전 유효 결과 반환."""
        if self._last_valid is not None and self._unknown_count < self.max_unknown:
            self._unknown_count += 1
            return self._last_valid   # 직전 유효 결과 유지
        return LightState("unknown", 0.0)


# Module-level classifier instance — set in main() when --classifier-weights is provided.
_classifier: Optional[OnnxClassifier] = None

# label string → YOLO class id
_LABEL_TO_CLS = {"red": 0, "yellow": 1, "green": 2, "green_left": 3, "red_left": 4}


def _save_pseudo_label(label_dir: str, img_name: str,
                       detections: list, img_w: int, img_h: int) -> None:
    """Write YOLO-format pseudo-label file for one image.

    detections: list of (x1, y1, x2, y2, class_id)
    """
    if not detections:
        return
    os.makedirs(label_dir, exist_ok=True)
    stem = os.path.splitext(img_name)[0]
    out_path = os.path.join(label_dir, stem + ".txt")
    lines = []
    for x1, y1, x2, y2, cls_id in detections:
        cx = ((x1 + x2) / 2) / img_w
        cy = ((y1 + y2) / 2) / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        bw = max(0.0, min(1.0, bw))
        bh = max(0.0, min(1.0, bh))
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def classify_roi(bgr_roi: np.ndarray) -> LightState:
    """Run the ONNX classifier on a cropped ROI.
    Returns LightState("pending", 0.0) if no classifier is loaded.
    """
    if _classifier is None:
        return LightState("pending", 0.0)
    return _classifier.classify(bgr_roi)


# ---------------------------------------------------------------------------
# Visual-prompt (VP) reference loading
# ---------------------------------------------------------------------------
def load_vp_references(refer_dir: str, max_per_class: int = 1, swap_rb: bool = False) -> List[dict]:
    """Load reference image crops for YOLOE visual-prompt ROI detection.

    All traffic-light classes are merged into class 0 so YOLOE searches for
    "any traffic light" rather than a specific state.

    Returns a list of dicts: {image, bbox, name}
    """
    classes_file = os.path.join(refer_dir, "classes.txt")
    label_dir = os.path.join(refer_dir, "labels")

    if not os.path.exists(classes_file):
        print(f"[WARN] VP refer: classes.txt not found in {refer_dir}")
        return []

    with open(classes_file, "r", encoding="utf-8") as f:
        class_names = [l.strip() for l in f if l.strip()]

    from collections import defaultdict
    by_class: dict = defaultdict(list)

    for img_path in sorted(glob.glob(os.path.join(refer_dir, "*.jpg"))):
        name = os.path.splitext(os.path.basename(img_path))[0]
        lab_path = os.path.join(label_dir, name + ".txt")
        if not os.path.exists(lab_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        if swap_rb:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        with open(lab_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue
            cid = int(float(parts[0]))
            if cid < 0 or cid >= len(class_names):
                continue
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            by_class[class_names[cid]].append({"image": img, "bbox": [x1, y1, x2, y2], "name": name})
            break  # one annotation per image

    refs = []
    for cls_name, items in by_class.items():
        for item in items[:max_per_class]:
            refs.append(item)

    print(f"[INFO] VP references loaded: {len(refs)} (from {list(by_class.keys())})")
    return refs


def _nms_boxes(candidates: list, iou_thresh: float = 0.5) -> list:
    """Simple greedy NMS over a list of {box, conf, ...} dicts."""
    candidates = sorted(candidates, key=lambda x: x["conf"], reverse=True)
    selected = []
    for c in candidates:
        x1, y1, x2, y2 = c["box"]
        a1 = max(1, (x2 - x1) * (y2 - y1))
        keep = True
        for s in selected:
            sx1, sy1, sx2, sy2 = s["box"]
            ix1, iy1 = max(x1, sx1), max(y1, sy1)
            ix2, iy2 = min(x2, sx2), min(y2, sy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            a2 = max(1, (sx2 - sx1) * (sy2 - sy1))
            if inter / max(1, a1 + a2 - inter) > iou_thresh:
                keep = False
                break
        if keep:
            selected.append(c)
    return selected


def detect_roi_vp(model, frame: np.ndarray, refs: list, imgsz: int, conf: float, device: str) -> list:
    """Run YOLOE visual-prompt inference for each reference and NMS the results.

    Returns list of {box: (x1,y1,x2,y2), conf, ref_name}.
    All references are treated as class 0 so the model searches for
    "anything that looks like a traffic light" regardless of state.
    """
    try:
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
    except ImportError:
        print("[ERROR] YOLOEVPSegPredictor not available. Install the ultralytics YOLOE branch.")
        return []

    candidates = []
    for ref in refs:
        vp = {
            "bboxes": np.array([ref["bbox"]], dtype=np.float32),
            "cls": np.array([0], dtype=np.int64),  # all refs → class 0 "traffic_light"
        }
        try:
            results = model.predict(
                source=[frame],
                imgsz=imgsz,
                conf=conf,
                device=device,
                verbose=False,
                visual_prompts=vp,
                refer_image=ref["image"],
                predictor=YOLOEVPSegPredictor,
            )
        except Exception as exc:
            print(f"[WARN] VP infer failed for ref '{ref['name']}': {exc}")
            continue
        if not results or results[0].boxes is None:
            continue
        for b in results[0].boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            candidates.append({"box": (x1, y1, x2, y2), "conf": float(b.conf.item()), "ref_name": ref["name"]})

    return _nms_boxes(candidates)


_CONF_HIGH_THRESH = 0.48
_COLOR_HIGH_CONF = (0, 255, 128)   # 밝은 초록  — conf >= 0.5
_COLOR_LOW_CONF  = (180, 180, 180) # 회색       — conf <  0.5


def _draw_roi(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
              det_conf: float, light_state: LightState, det_name: str = "") -> None:
    """Draw a single ROI bounding box with label onto frame (in-place).

    conf >= 0.5 : 밝은 초록 (high-conf)
    conf <  0.5 : 회색      (low-conf)
    state가 분류된 경우에는 state 색상이 우선합니다.
    """
    if light_state.label in ("unknown", "pending"):
        color = _COLOR_LOW_CONF   # 항상 회색
    else:
        color = color_for_state(light_state.label)

    thickness = 2 if det_conf < _CONF_HIGH_THRESH else 3
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    if det_name:
        label = f"{det_name} {det_conf:.2f} | {light_state.label} {light_state.confidence:.2f}"
    else:
        label = f"TL {det_conf:.2f} | {light_state.label} {light_state.confidence:.2f}"
    cv2.putText(
        frame, label, (x1, max(y1 - 8, 16)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
    )


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def _ar_ok(x1: int, y1: int, x2: int, y2: int, min_ar: float, max_ar: float) -> bool:
    """Return True if the box's aspect ratio (w/h) is within [min_ar, max_ar].
    Either bound is skipped when set to 0.
    """
    h = y2 - y1
    if h <= 0:
        return False
    ar = (x2 - x1) / h
    if min_ar > 0 and ar < min_ar:
        return False
    if max_ar > 0 and ar > max_ar:
        return False
    return True


def _iter_frames(source):
    """Yield (frame_bgr, is_image, label) from any source type.

    Supports:
      - int               : webcam index
      - video file path   : .mp4 / .avi / etc.
      - image file path   : single image
      - directory path    : all images inside (sorted)
      - glob pattern      : e.g. "dataset/*.jpg"
    """
    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise SystemExit(f"[ERROR] Cannot open camera index {source}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, False, f"cam{source}"
        finally:
            cap.release()
        return

    # Expand glob or directory to a sorted image list
    img_paths: List[str] = []
    if os.path.isdir(source):
        img_paths = sorted(
            p for p in glob.glob(os.path.join(source, "**", "*"), recursive=True)
            if os.path.splitext(p)[1].lower() in _IMAGE_EXTS
        )
    elif any(c in source for c in ("*", "?", "[")):
        img_paths = sorted(
            p for p in glob.glob(source, recursive=True)
            if os.path.splitext(p)[1].lower() in _IMAGE_EXTS
        )
    elif os.path.splitext(source)[1].lower() in _IMAGE_EXTS:
        img_paths = [source]

    if img_paths:
        print(f"[INFO] Dataset mode: {len(img_paths)} images from '{source}'")
        for path in img_paths:
            frame = cv2.imread(path)
            if frame is None:
                print(f"[WARN] Cannot read image: {path}")
                continue
            yield frame, True, os.path.basename(path)
        return

    # Fallback: video file
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Cannot open source: {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame, False, source
    finally:
        cap.release()


def _run_vp_roi_loop(model, source, args) -> None:
    """Main loop for --use-vp-roi mode.

    Iterates over any source (dataset dir, image glob, video, camera) and runs
    YOLOE visual-prompt detection to find traffic-light ROIs (all reference
    classes merged into class 0), then calls classify_roi() for state labelling.
    """
    refs = load_vp_references(args.refer_dir, max_per_class=args.refs_per_class)
    if not refs:
        raise SystemExit("[ERROR] No VP references loaded. Check --refer-dir.")

    fps_t0 = time.time()
    frame_count = 0

    print(f"[INFO] VP-ROI mode: {len(refs)} references, source={source}")

    for frame, is_image, label in _iter_frames(source):
        rois = detect_roi_vp(model, frame, refs, args.imgsz, args.conf, args.device)

        # conf/AR 필터 통과한 유효 검출만 추림
        valid_dets = []
        for det in rois:
            x1, y1, x2, y2 = det["box"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1] - 1, x2), min(frame.shape[0] - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            if not _ar_ok(x1, y1, x2, y2, args.min_ar, args.max_ar):
                continue
            if det["conf"] < _CONF_HIGH_THRESH:
                continue
            valid_dets.append((x1, y1, x2, y2, det["conf"]))

        # bbox 유무로 no-detection 카운터 갱신
        if _classifier is not None:
            if valid_dets:
                _classifier.notify_detection()
            else:
                _classifier.notify_no_detection()

        pseudo_dets = []
        for x1, y1, x2, y2, det_conf in valid_dets:
            roi_bgr = frame[y1:y2, x1:x2]
            light_state = classify_roi(roi_bgr)
            _draw_roi(frame, x1, y1, x2, y2, det_conf, light_state)
            if args.pseudo_label_dir and is_image:
                cls_id = _LABEL_TO_CLS.get(light_state.label)
                if cls_id is not None:
                    pseudo_dets.append((x1, y1, x2, y2, cls_id))

        if pseudo_dets:
            H, W = frame.shape[:2]
            _save_pseudo_label(args.pseudo_label_dir, label, pseudo_dets, W, H)

        frame_count += 1
        fps = frame_count / max(time.time() - fps_t0, 1e-6)
        total = len(_iter_frames.__doc__ and [] or [])  # placeholder
        saved_tag = f"  [저장:{len(pseudo_dets)}]" if pseudo_dets else ""

        if args.headless:
            n_total = len(glob.glob(os.path.join(source, "**", "*"), recursive=True)) if os.path.isdir(source) else "?"
            print(f"\r[{frame_count}]  {label}  det={len(valid_dets)}  saved={len(pseudo_dets)}  FPS:{fps:.1f}",
                  end="", flush=True)
        else:
            cv2.putText(frame, f"VP-ROI  {label}  FPS:{fps:.1f}{saved_tag}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            disp = cv2.resize(frame, None, fx=args.view_scale, fy=args.view_scale) if args.view_scale != 1.0 else frame
            cv2.imshow("YOLOE VP-ROI Detection", disp)
            # Image dataset: any key to advance, q/ESC to quit
            wait_ms = 0 if is_image else 1
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (27, ord("q")):
                break

    if args.headless:
        print()  # newline after progress


def main() -> None:
    args = parse_args()

    # VP mode requires YOLOE; standard mode works with YOLO
    model = YOLOE(args.weights) if args.use_vp_roi else YOLO(args.weights)

    # ONNX classifier (optional)
    global _classifier
    if args.classifier_weights:
        w_path = args.classifier_weights
        if not w_path.endswith(".onnx"):
            w_path += ".onnx"
        _classifier = OnnxClassifier(
            w_path,
            input_w=args.classifier_input_w,
            input_h=args.classifier_input_h,
            threshold=args.classifier_threshold,
            swap_rb=args.classifier_swap_rb,
            max_unknown=args.classifier_max_unknown,
        )

    # --use-vp-roi: visual-prompt based ROI detection (separate loop)
    if args.use_vp_roi:
        if args.source == "auto":
            cam_idx = find_first_camera(args.camera_scan_max)
            if cam_idx is None:
                raise SystemExit("[ERROR] No usable camera found.")
            source = cam_idx
        else:
            source = to_source(args.source)
        try:
            _run_vp_roi_loop(model, source, args)
        finally:
            cv2.destroyAllWindows()
        return

    # -----------------------------------------------------------------------
    # Standard mode (class-id / text-prompt / HSV) with optional --roi-only
    # -----------------------------------------------------------------------
    use_text_prompt = args.use_text_prompt
    if use_text_prompt:
        # ROI-only: detection only → single generic prompt is sufficient and faster.
        # Classification mode: keep full 4-state prompts so class name carries state info.
        prompt_classes = ["traffic light"] if args.roi_only else args.prompt_classes
        try:
            model.set_classes(prompt_classes)
            print("[INFO] YOLOE text prompts: {}".format(prompt_classes))
        except Exception as exc:
            use_text_prompt = False
            print("[WARN] Failed to enable text prompts ({}). Fallback to class-id + HSV.".format(exc))

    name_map = to_name_map(model.names)

    if args.list_classes:
        for class_idx in sorted(name_map):
            print("{}: {}".format(class_idx, name_map[class_idx]))
        return

    if args.source == "auto":
        cam_idx = find_first_camera(args.camera_scan_max)
        if cam_idx is None:
            raise SystemExit(
                "[ERROR] No usable camera found. Check device connection/permissions or pass --source <video file>."
            )
        source = cam_idx
        print("[INFO] Using camera index {}".format(cam_idx))
    else:
        source = to_source(args.source)

    class_id = args.traffic_class_id if args.traffic_class_id is not None else find_traffic_light_class_id(model.names)
    if not use_text_prompt:
        if class_id is None and not args.show_all:
            print("[WARN] Could not find a traffic-light class name in model.names")
            print("[WARN] Use --traffic-class-id (COCO is usually 9) or --show-all.")
        elif class_id is not None:
            print("[INFO] Traffic-light class id: {} ({})".format(class_id, name_map.get(class_id, "unknown")))

    if args.roi_only:
        print("[INFO] ROI-only mode: inline classification disabled; using classify_roi() hook.")

    fps_t0 = time.time()
    frame_count = 0

    try:
        prediction_stream = model.predict(
            source=source,
            stream=True,
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            verbose=False,
        )
    except Exception as exc:
        raise SystemExit("[ERROR] Failed to initialize prediction source: {}".format(exc))

    try:
        result_iter = iter(prediction_stream)
        first_result = next(result_iter)
    except StopIteration:
        raise SystemExit("[ERROR] No frames were produced from source '{}'.".format(source))
    except Exception as exc:
        hint = ""
        if isinstance(source, int):
            hint = " Check camera index, permissions, or use --source auto / --source <video file>."
        raise SystemExit("[ERROR] Failed to open source '{}': {}.{}".format(source, exc, hint))

    for result in chain([first_result], result_iter):
        frame = result.orig_img.copy()
        # Show filename in overlay when source is a dataset (path string, not camera int)
        src_label = os.path.basename(str(result.path)) if hasattr(result, "path") and result.path else ""

        boxes = result.boxes
        masks = result.masks

        has_valid_det = False
        if boxes is not None and len(boxes) > 0:
            for i, box in enumerate(boxes):
                cls_id = int(box.cls.item())

                if (not use_text_prompt) and (not args.show_all) and class_id is not None and cls_id != class_id:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1] - 1, x2)
                y2 = min(frame.shape[0] - 1, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                if not _ar_ok(x1, y1, x2, y2, args.min_ar, args.max_ar):
                    continue

                roi = frame[y1:y2, x1:x2]
                det_conf = float(box.conf.item())
                det_name = name_map.get(cls_id, str(cls_id))

                if args.roi_only:
                    if det_conf < _CONF_HIGH_THRESH:
                        continue
                    has_valid_det = True
                    light_state = classify_roi(roi)
                elif use_text_prompt:
                    has_valid_det = True
                    light_state = LightState(parse_state_from_class_name(det_name), det_conf)
                else:
                    mask_roi = None
                    if masks is not None and masks.data is not None and i < len(masks.data):
                        mask = masks.data[i].cpu().numpy()
                        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                        mask_roi = mask[y1:y2, x1:x2]
                    has_valid_det = True
                    light_state = classify_light_state(roi, mask_roi)

                _draw_roi(frame, x1, y1, x2, y2, det_conf, light_state, det_name)

        if _classifier is not None:
            if has_valid_det:
                _classifier.notify_detection()
            else:
                _classifier.notify_no_detection()

        frame_count += 1
        fps = frame_count / max(time.time() - fps_t0, 1e-6)
        mode_tag = "ROI-only" if args.roi_only else ""
        parts = [f"FPS:{fps:.1f}"]
        if mode_tag:
            parts.append(f"[{mode_tag}]")
        if src_label:
            parts.append(src_label)
        cv2.putText(frame, "  ".join(parts), (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        disp = cv2.resize(frame, None, fx=args.view_scale, fy=args.view_scale) if args.view_scale != 1.0 else frame
        cv2.imshow("YOLOE Traffic Light Detection", disp)
        # Image dataset: any key to advance; video/camera: waitKey(1)
        is_image_src = isinstance(source, str) and os.path.splitext(source)[1].lower() in _IMAGE_EXTS
        is_dir_src = isinstance(source, str) and (os.path.isdir(source) or any(c in source for c in ("*", "?")))
        wait_ms = 0 if (is_image_src or is_dir_src) else 1
        if cv2.waitKey(wait_ms) & 0xFF in (27, ord("q")):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
