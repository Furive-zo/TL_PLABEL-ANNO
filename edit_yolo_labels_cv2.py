#!/usr/bin/env python3
import argparse
import glob
import os
from dataclasses import dataclass

import cv2


@dataclass
class Box:
    cls_id: int
    x1: int
    y1: int
    x2: int
    y2: int


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def yolo_to_box(line: str, w: int, h: int):
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    c, cx, cy, bw, bh = map(float, parts)
    x1 = int((cx - bw / 2) * w)
    y1 = int((cy - bh / 2) * h)
    x2 = int((cx + bw / 2) * w)
    y2 = int((cy + bh / 2) * h)
    return Box(int(c), x1, y1, x2, y2)


def box_to_yolo(b: Box, w: int, h: int):
    x1 = clamp(min(b.x1, b.x2), 0, w - 1)
    y1 = clamp(min(b.y1, b.y2), 0, h - 1)
    x2 = clamp(max(b.x1, b.x2), 0, w - 1)
    y2 = clamp(max(b.y1, b.y2), 0, h - 1)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx = x1 + bw / 2
    cy = y1 + bh / 2
    return f"{b.cls_id} {cx / w:.6f} {cy / h:.6f} {bw / w:.6f} {bh / h:.6f}"


def load_boxes(label_path: str, w: int, h: int):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            b = yolo_to_box(line, w, h)
            if b is not None:
                boxes.append(b)
    return boxes


def save_boxes(label_path: str, boxes, w: int, h: int):
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    with open(label_path, "w", encoding="utf-8") as f:
        for b in boxes:
            f.write(box_to_yolo(b, w, h) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Simple YOLO label editor (OpenCV)")
    ap.add_argument("--image-dir", default="refer_images")
    ap.add_argument("--label-dir", default="refer_images/labels")
    ap.add_argument("--pattern", default="red_000*.jpg")
    ap.add_argument("--class-id", type=int, default=0)
    ap.add_argument("--scale", type=float, default=0.6)
    args = ap.parse_args()

    images = sorted(glob.glob(os.path.join(args.image_dir, args.pattern)))
    if not images:
        print("No images found")
        return

    idx = 0
    drawing = {"active": False, "sx": 0, "sy": 0, "ex": 0, "ey": 0}

    cv2.namedWindow("editor", cv2.WINDOW_NORMAL)

    current = {"img": None, "boxes": [], "w": 0, "h": 0, "label_path": ""}

    def load_current(i):
        path = images[i]
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError(f"Failed to read: {path}")
        h, w = img.shape[:2]
        label_path = os.path.join(args.label_dir, os.path.splitext(os.path.basename(path))[0] + ".txt")
        boxes = load_boxes(label_path, w, h)
        current.update({"img": img, "boxes": boxes, "w": w, "h": h, "label_path": label_path, "path": path})

    def render():
        vis = current["img"].copy()
        for bi, b in enumerate(current["boxes"]):
            x1, y1 = min(b.x1, b.x2), min(b.y1, b.y2)
            x2, y2 = max(b.x1, b.x2), max(b.y1, b.y2)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, f"{bi}:cls{b.cls_id}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if drawing["active"]:
            cv2.rectangle(vis, (drawing["sx"], drawing["sy"]), (drawing["ex"], drawing["ey"]), (0, 255, 255), 2)

        txt = (
            f"{os.path.basename(current['path'])} [{idx + 1}/{len(images)}] "
            "Drag: new box | s:save | d:del last | n:next | p:prev | q:quit"
        )
        cv2.putText(vis, txt, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if args.scale != 1.0:
            vis = cv2.resize(vis, dsize=None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        cv2.imshow("editor", vis)

    def on_mouse(event, x, y, flags, param):
        if args.scale != 1.0:
            x = int(x / args.scale)
            y = int(y / args.scale)
        x = clamp(x, 0, current["w"] - 1)
        y = clamp(y, 0, current["h"] - 1)

        if event == cv2.EVENT_LBUTTONDOWN:
            drawing["active"] = True
            drawing["sx"], drawing["sy"] = x, y
            drawing["ex"], drawing["ey"] = x, y
        elif event == cv2.EVENT_MOUSEMOVE and drawing["active"]:
            drawing["ex"], drawing["ey"] = x, y
        elif event == cv2.EVENT_LBUTTONUP and drawing["active"]:
            drawing["ex"], drawing["ey"] = x, y
            drawing["active"] = False
            if abs(drawing["ex"] - drawing["sx"]) >= 3 and abs(drawing["ey"] - drawing["sy"]) >= 3:
                current["boxes"].append(Box(args.class_id, drawing["sx"], drawing["sy"], drawing["ex"], drawing["ey"]))

    cv2.setMouseCallback("editor", on_mouse)
    load_current(idx)

    while True:
        render()
        k = cv2.waitKey(16) & 0xFF
        if k == ord("q"):
            break
        if k == ord("d"):
            if current["boxes"]:
                current["boxes"].pop()
        elif k == ord("s"):
            save_boxes(current["label_path"], current["boxes"], current["w"], current["h"])
            print("saved:", current["label_path"], "boxes:", len(current["boxes"]))
        elif k == ord("n"):
            idx = min(len(images) - 1, idx + 1)
            load_current(idx)
        elif k == ord("p"):
            idx = max(0, idx - 1)
            load_current(idx)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
