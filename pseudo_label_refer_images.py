#!/usr/bin/env python3
import argparse
import glob
import os
from typing import List, Tuple

import cv2
from ultralytics import YOLO

CLASSES = ["red", "yellow", "green", "green_left", "red_left"]
PROMPTS = [
    "red traffic light",
    "yellow traffic light",
    "green traffic light",
    "green left arrow traffic light",
    "red left arrow traffic light",
]


def parse_state_from_name(name: str) -> str:
    t = name.lower().replace("_", " ")
    if "green" in t and ("left" in t or "arrow" in t):
        return "green_left"
    if "red" in t:
        return "red"
    if "yellow" in t or "amber" in t:
        return "yellow"
    if "green" in t:
        return "green"
    return "unknown"


def yolo_line(cls_idx: int, xyxy: Tuple[float, float, float, float], w: int, h: int) -> str:
    x1, y1, x2, y2 = xyxy
    cx = ((x1 + x2) / 2.0) / w
    cy = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def collect_images(image_dir: str, names: List[str]) -> List[str]:
    if names:
        out = []
        for n in names:
            p = os.path.join(image_dir, n)
            if os.path.exists(p):
                out.append(p)
            else:
                print(f"[WARN] missing: {p}")
        return out
    patterns = ["red_*.jpg", "yellow_*.jpg", "green_left_*.jpg"]
    out = []
    for pat in patterns:
        out.extend(glob.glob(os.path.join(image_dir, pat)))
    return sorted(out)


def expected_state_from_filename(path: str) -> str:
    b = os.path.basename(path).lower()
    if b.startswith("green_left_"):
        return "green_left"
    if b.startswith("red_"):
        return "red"
    if b.startswith("yellow_"):
        return "yellow"
    return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="Pseudo-label refer images with YOLOE prompt inference")
    ap.add_argument("--weights", default="ckpts/yoloe-26x-seg.pt")
    ap.add_argument("--image-dir", default="refer_images")
    ap.add_argument("--out-dir", default="refer_images/labels")
    ap.add_argument("--preview-dir", default="refer_images/label_preview")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device", default="")
    ap.add_argument("--match-prefix", action="store_true", help="Prefer detections matching filename prefix state")
    ap.add_argument("--max-boxes", type=int, default=2, help="Maximum number of boxes to write per image")
    ap.add_argument("--min-conf", type=float, default=0.05, help="Minimum confidence for kept boxes")
    ap.add_argument("--images", nargs="*", default=[], help="Specific filenames inside --image-dir")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.preview_dir, exist_ok=True)

    with open(os.path.join(os.path.dirname(args.out_dir), "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(CLASSES) + "\n")

    model = YOLO(args.weights)
    model.set_classes(PROMPTS)

    images = collect_images(args.image_dir, args.images)
    if not images:
        print("[ERROR] no images found")
        return

    for img_path in images:
        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARN] failed to read: {img_path}")
            continue
        h, w = img.shape[:2]

        results = model.predict(source=img, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            print(f"[WARN] no detection: {img_path}")
            continue

        r = results[0]
        names = r.names if hasattr(r, "names") else model.names
        expected = expected_state_from_filename(img_path)

        candidates = []
        for b in r.boxes:
            cls_id = int(b.cls.item())
            conf = float(b.conf.item())
            cname = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(names[cls_id])
            state = parse_state_from_name(cname)
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            candidates.append((state, conf, (x1, y1, x2, y2), cname))

        selected = []
        if args.match_prefix and expected != "unknown":
            filtered = [c for c in candidates if c[0] == expected and c[1] >= args.min_conf]
            filtered = sorted(filtered, key=lambda x: x[1], reverse=True)
            selected = filtered[: max(1, args.max_boxes)]
            if not selected:
                # Fallback: keep top-k boxes, weakly supervise class with filename prefix.
                fallback = sorted([c for c in candidates if c[1] >= args.min_conf], key=lambda x: x[1], reverse=True)
                selected = [(expected, c[1], c[2], c[3]) for c in fallback[: max(1, args.max_boxes)]]
                print(
                    f"[WARN] no '{expected}' detections in {os.path.basename(img_path)}; "
                    f"using top-{len(selected)} box(es) + prefix class"
                )
        else:
            selected = sorted([c for c in candidates if c[1] >= args.min_conf], key=lambda x: x[1], reverse=True)[
                : max(1, args.max_boxes)
            ]

        if not selected:
            print(f"[WARN] no candidate above min-conf in {img_path}")
            continue

        label_path = os.path.join(args.out_dir, os.path.splitext(os.path.basename(img_path))[0] + ".txt")
        with open(label_path, "w", encoding="utf-8") as f:
            for state, conf, box, cname in selected:
                if state not in CLASSES:
                    continue
                f.write(yolo_line(CLASSES.index(state), box, w, h) + "\n")

        vis = img.copy()
        for i, (state, conf, box, cname) in enumerate(selected):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                vis,
                f"{i}:{state} {conf:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        prev_path = os.path.join(args.preview_dir, os.path.basename(img_path))
        cv2.imwrite(prev_path, vis)

        print(f"[OK] {os.path.basename(img_path)} -> {os.path.basename(label_path)} ({len(selected)} box(es))")


if __name__ == "__main__":
    main()
