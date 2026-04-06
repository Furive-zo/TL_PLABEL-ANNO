#!/usr/bin/env python3
import glob
import os
import threading
import time
from collections import deque
import logging

import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
from ultralytics.utils import LOGGER as ULTRA_LOGGER


def ros_image_to_bgr(msg: Image) -> np.ndarray:
    if msg.height == 0 or msg.width == 0:
        raise ValueError("Empty image")
    if msg.is_bigendian not in (0, False):
        raise ValueError("Big-endian images are not supported")

    enc = msg.encoding.lower()
    if enc == "bgr8":
        ch = 3
    elif enc == "rgb8":
        ch = 3
    elif enc == "bgra8":
        ch = 4
    elif enc == "rgba8":
        ch = 4
    elif enc == "mono8":
        ch = 1
    elif enc in ("bayer_rggb8", "bayer_bggr8", "bayer_gbrg8", "bayer_grbg8"):
        ch = 1
    else:
        raise ValueError(f"Unsupported image encoding: {msg.encoding}")

    raw = np.frombuffer(msg.data, dtype=np.uint8)
    step_min = int(msg.width) * ch
    if msg.step < step_min:
        raise ValueError(f"Invalid step={msg.step}, expected >= {step_min}")

    rows = raw.reshape((int(msg.height), int(msg.step)))
    img = rows[:, :step_min].reshape((int(msg.height), int(msg.width), ch))

    if enc == "bgr8":
        return img.copy()
    if enc == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if enc == "mono8":
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if enc == "bayer_rggb8":
        return cv2.cvtColor(img, cv2.COLOR_BayerRG2BGR)
    if enc == "bayer_bggr8":
        return cv2.cvtColor(img, cv2.COLOR_BayerBG2BGR)
    if enc == "bayer_gbrg8":
        return cv2.cvtColor(img, cv2.COLOR_BayerGB2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BayerGR2BGR)


def prompt_for_state(state: str) -> str:
    if state == "red":
        return "red traffic light"
    if state == "yellow":
        return "yellow traffic light"
    if state == "green_left":
        return "green left arrow traffic light"
    return "green traffic light"


class TrafficLightReferNode(Node):
    def __init__(self):
        super().__init__("traffic_light_refer_node")

        self.declare_parameter("weights", "ckpts/yoloe-26x-seg.pt")
        self.declare_parameter("image_topic", "/sensing/camera/camera6/image_raw")
        self.declare_parameter("result_topic", "/traffic_light/state")
        self.declare_parameter("imgsz", 512)
        self.declare_parameter("conf", 0.40)
        self.declare_parameter("device", "", ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("swap_rb", True)
        self.declare_parameter("visualize", True)
        self.declare_parameter("debug_view_scale", 0.5)
        self.declare_parameter("smooth_window", 3)

        self.declare_parameter("crop_x", 0)
        self.declare_parameter("crop_y", 0)
        self.declare_parameter("crop_w", 2448)
        self.declare_parameter("crop_h", 2048)
        self.declare_parameter("crop_center_ratio", 0.5)

        self.declare_parameter("refer_image_dir", "refer_images")
        self.declare_parameter("refer_label_dir", "refer_images/labels")
        self.declare_parameter("refer_classes_file", "refer_images/classes.txt")
        self.declare_parameter("target_states", ["red", "yellow", "green_left"])
        self.declare_parameter("use_visual_prompt", True)
        self.declare_parameter("refs_per_class", 2)
        self.declare_parameter("use_all_refs", False)
        self.declare_parameter("infer_stride", 2)
        self.declare_parameter("state_conf_threshold", 0.25)
        self.declare_parameter("reload_refer_topic", "/traffic_light/reload_refer")
        self.declare_parameter("debug_log_refer_infer", False)
        self.declare_parameter("quiet_ultralytics", True)

        self.declare_parameter("save_refer_topic", "/traffic_light/save_refer")
        self.declare_parameter("save_refer_name_topic", "/traffic_light/save_refer_name")
        self.declare_parameter("save_refer_dir", "refer_images")
        self.declare_parameter("save_crop_only", True)

        self.weights = self.get_parameter("weights").get_parameter_value().string_value
        self.image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        self.result_topic = self.get_parameter("result_topic").get_parameter_value().string_value
        self.imgsz = int(self.get_parameter("imgsz").get_parameter_value().integer_value)
        self.conf = float(self.get_parameter("conf").get_parameter_value().double_value)
        device_value = self.get_parameter("device").value
        self.device = "" if device_value is None else str(device_value)
        self.swap_rb = bool(self.get_parameter("swap_rb").get_parameter_value().bool_value)
        self.visualize = bool(self.get_parameter("visualize").get_parameter_value().bool_value)
        self.debug_view_scale = float(self.get_parameter("debug_view_scale").get_parameter_value().double_value)
        self.smooth_window = max(1, int(self.get_parameter("smooth_window").get_parameter_value().integer_value))

        self.crop_x = int(self.get_parameter("crop_x").get_parameter_value().integer_value)
        self.crop_y = int(self.get_parameter("crop_y").get_parameter_value().integer_value)
        self.crop_w = int(self.get_parameter("crop_w").get_parameter_value().integer_value)
        self.crop_h = int(self.get_parameter("crop_h").get_parameter_value().integer_value)
        self.crop_center_ratio = float(self.get_parameter("crop_center_ratio").get_parameter_value().double_value)

        self.refer_image_dir = self.get_parameter("refer_image_dir").get_parameter_value().string_value
        self.refer_label_dir = self.get_parameter("refer_label_dir").get_parameter_value().string_value
        self.refer_classes_file = self.get_parameter("refer_classes_file").get_parameter_value().string_value
        self.target_states = list(self.get_parameter("target_states").get_parameter_value().string_array_value)
        self.use_visual_prompt = bool(self.get_parameter("use_visual_prompt").get_parameter_value().bool_value)
        self.refs_per_class = max(1, int(self.get_parameter("refs_per_class").get_parameter_value().integer_value))
        self.use_all_refs = bool(self.get_parameter("use_all_refs").get_parameter_value().bool_value)
        self.infer_stride = max(1, int(self.get_parameter("infer_stride").get_parameter_value().integer_value))
        self.state_conf_threshold = float(self.get_parameter("state_conf_threshold").get_parameter_value().double_value)
        self.reload_refer_topic = self.get_parameter("reload_refer_topic").get_parameter_value().string_value
        self.debug_log_refer_infer = bool(self.get_parameter("debug_log_refer_infer").get_parameter_value().bool_value)
        self.quiet_ultralytics = bool(self.get_parameter("quiet_ultralytics").get_parameter_value().bool_value)

        self.save_refer_topic = self.get_parameter("save_refer_topic").get_parameter_value().string_value
        self.save_refer_name_topic = self.get_parameter("save_refer_name_topic").get_parameter_value().string_value
        self.save_refer_dir = self.get_parameter("save_refer_dir").get_parameter_value().string_value
        self.save_crop_only = bool(self.get_parameter("save_crop_only").get_parameter_value().bool_value)

        if self.debug_view_scale <= 0:
            self.debug_view_scale = 0.5

        if self.quiet_ultralytics:
            ULTRA_LOGGER.setLevel(logging.ERROR)

        self.get_logger().info(f"Loading YOLOE: {self.weights}")
        self.model = YOLOE(self.weights, verbose=False)

        self.qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.sub = self.create_subscription(Image, self.image_topic, self.image_callback, self.qos)
        self.pub = self.create_publisher(String, self.result_topic, 10)
        self.save_trigger_sub = self.create_subscription(Bool, self.save_refer_topic, self.save_trigger_callback, 10)
        self.save_name_sub = self.create_subscription(String, self.save_refer_name_topic, self.save_name_callback, 10)
        self.reload_sub = self.create_subscription(Bool, self.reload_refer_topic, self.reload_refer_callback, 10)

        self.lock = threading.Lock()
        self.pending_save = 0
        self.pending_name = ""
        self.save_index = 0
        self.state_hist = deque(maxlen=self.smooth_window)
        self.left_state_hist = deque(maxlen=self.smooth_window)
        self.right_state_hist = deque(maxlen=self.smooth_window)
        self.t0 = time.time()
        self.frames = 0
        self.last_unknown_warn_t = 0.0
        self.last_best = {"state": "unknown", "conf": 0.0, "box": None, "ref": "", "detections": []}

        os.makedirs(self.save_refer_dir, exist_ok=True)

        self.ref_bank = {}
        self.load_reference_bank()

        self.get_logger().info(f"image_topic={self.image_topic}")
        self.get_logger().info(f"result_topic={self.result_topic}")
        self.get_logger().info(
            f"target_states={self.target_states}, refs_per_class={self.refs_per_class}, "
            f"use_visual_prompt={self.use_visual_prompt}, use_all_refs={self.use_all_refs}, "
            f"infer_stride={self.infer_stride}, state_conf_threshold={self.state_conf_threshold:.2f}"
        )
        self.get_logger().info(f"device={self.device}, swap_rb={self.swap_rb}")

    def load_reference_bank(self):
        if not os.path.exists(self.refer_classes_file):
            raise RuntimeError(f"Missing classes file: {self.refer_classes_file}")

        with open(self.refer_classes_file, "r", encoding="utf-8") as f:
            class_names = [line.strip() for line in f if line.strip()]

        bank = {s: [] for s in self.target_states}
        image_paths = sorted(glob.glob(os.path.join(self.refer_image_dir, "*.jpg")))

        for img_path in image_paths:
            name = os.path.splitext(os.path.basename(img_path))[0]
            lab_path = os.path.join(self.refer_label_dir, name + ".txt")
            if not os.path.exists(lab_path):
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue
            if self.swap_rb:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]

            with open(lab_path, "r", encoding="utf-8") as f:
                lines = [x.strip() for x in f if x.strip()]

            for line in lines:
                parts = line.split()
                if len(parts) != 5:
                    continue
                cid = int(float(parts[0]))
                if cid < 0 or cid >= len(class_names):
                    continue
                state = class_names[cid]
                if state not in bank:
                    continue

                cx, cy, bw, bh = map(float, parts[1:])
                x1 = int((cx - bw / 2.0) * w)
                y1 = int((cy - bh / 2.0) * h)
                x2 = int((cx + bw / 2.0) * w)
                y2 = int((cy + bh / 2.0) * h)
                x1 = max(0, min(w - 1, x1))
                y1 = max(0, min(h - 1, y1))
                x2 = max(0, min(w - 1, x2))
                y2 = max(0, min(h - 1, y2))
                if x2 <= x1 or y2 <= y1:
                    continue

                bank[state].append(
                    {
                        "image": img,
                        "bbox": [x1, y1, x2, y2],
                        "name": os.path.basename(img_path),
                        "area": (x2 - x1) * (y2 - y1),
                    }
                )

        for state in bank:
            bank[state] = sorted(bank[state], key=lambda x: x["area"], reverse=True)[: self.refs_per_class]
            self.get_logger().info(f"ref[{state}]={len(bank[state])}")

        if not any(bank.values()):
            raise RuntimeError("No valid reference labels found")

        self.ref_bank = bank

    @staticmethod
    def state_from_filename_tag(tag: str) -> str:
        t = tag.lower().strip()
        if t.startswith("green_left"):
            return "green_left"
        if t.startswith("red"):
            return "red"
        if t.startswith("yellow"):
            return "yellow"
        if t.startswith("green"):
            return "green"
        return ""

    @staticmethod
    def parse_state_from_name(name: str) -> str:
        t = str(name).lower().replace("_", " ")
        if "green" in t and ("left" in t or "arrow" in t):
            return "green_left"
        if "red" in t:
            return "red"
        if "yellow" in t or "amber" in t:
            return "yellow"
        if "green" in t:
            return "green"
        return "unknown"

    @staticmethod
    def sanitize_name(name: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name.strip())
        while "__" in safe:
            safe = safe.replace("__", "_")
        return safe.strip("_")[:80]

    def save_name_callback(self, msg: String):
        with self.lock:
            name = self.sanitize_name(msg.data)
            if not name:
                return
            self.pending_name = name
            self.pending_save += 1
        self.get_logger().info(f"Save trigger requested with name='{name}'")

    def save_trigger_callback(self, msg: Bool):
        if not msg.data:
            return
        with self.lock:
            self.pending_save += 1
        self.get_logger().info("Save trigger requested")

    def reload_refer_callback(self, msg: Bool):
        if not msg.data:
            return
        try:
            self.load_reference_bank()
            self.get_logger().info("Reference bank reloaded")
        except Exception as exc:
            self.get_logger().error(f"Failed to reload reference bank: {exc}")

    def get_crop(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        if self.crop_w > 0 and self.crop_h > 0 and self.crop_x >= 0 and self.crop_y >= 0:
            x1 = min(max(0, self.crop_x), w - 1)
            y1 = min(max(0, self.crop_y), h - 1)
            x2 = min(w, x1 + self.crop_w)
            y2 = min(h, y1 + self.crop_h)
            return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

        ratio = min(max(self.crop_center_ratio, 0.05), 1.0)
        cw = int(w * ratio)
        ch = int(h * ratio)
        x1 = (w - cw) // 2
        y1 = (h - ch) // 2
        x2 = x1 + cw
        y2 = y1 + ch
        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

    def infer_with_reference(self, crop: np.ndarray):
        best = {"state": "unknown", "conf": 0.0, "box": None, "ref": "", "detections": []}
        first_exception = None
        candidates = []

        if self.use_visual_prompt:
            for state, refs in self.ref_bank.items():
                refs_to_use = refs if self.use_all_refs else refs[:1]
                for ref in refs_to_use:
                    # YOLOE VP path expects numeric cls indices (not strings).
                    visual_prompts = {
                        "bboxes": np.array([ref["bbox"]], dtype=np.float32),
                        "cls": np.array([0], dtype=np.int64),
                    }
                    try:
                        results = self.model.predict(
                            source=[crop],
                            imgsz=self.imgsz,
                            conf=self.conf,
                            device=self.device,
                            verbose=False,
                            visual_prompts=visual_prompts,
                            refer_image=ref["image"],
                            predictor=YOLOEVPSegPredictor,
                        )
                    except Exception as exc:
                        if first_exception is None:
                            first_exception = f"{type(exc).__name__}: {exc}"
                        continue

                    if not results:
                        continue
                    r = results[0]
                    if r.boxes is None or len(r.boxes) == 0:
                        continue

                    for b in r.boxes:
                        conf = float(b.conf.item())
                        bx1, by1, bx2, by2 = map(int, b.xyxy[0].tolist())
                        candidates.append(
                            {"state": state, "conf": conf, "box": (bx1, by1, bx2, by2), "ref": ref["name"]}
                        )

        if best["state"] == "unknown":
            # Fallback to plain prompt classification to avoid all-unknown outputs when VP path is unstable.
            prompts = [prompt_for_state(s) for s in self.target_states]
            try:
                self.model.set_classes(prompts)
                r = self.model.predict(
                    source=crop,
                    imgsz=self.imgsz,
                    conf=max(0.05, self.conf),
                    device=self.device,
                    verbose=False,
                )
                if r and r[0].boxes is not None and len(r[0].boxes) > 0:
                    names = r[0].names if hasattr(r[0], "names") else self.model.names
                    for b in r[0].boxes:
                        cls_id = int(b.cls.item())
                        cls_name = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(names[cls_id])
                        state = self.parse_state_from_name(cls_name)
                        conf = float(b.conf.item())
                        bx1, by1, bx2, by2 = map(int, b.xyxy[0].tolist())
                        if state in self.target_states:
                            candidates.append(
                                {
                                    "state": state,
                                    "conf": conf,
                                    "box": (bx1, by1, bx2, by2),
                                    "ref": "prompt_fallback",
                                }
                            )
            except Exception:
                pass

        # deduplicate and keep top2
        candidates = sorted(candidates, key=lambda x: x["conf"], reverse=True)
        selected = []
        for c in candidates:
            keep = True
            x1, y1, x2, y2 = c["box"]
            a1 = max(1, (x2 - x1) * (y2 - y1))
            for s in selected:
                sx1, sy1, sx2, sy2 = s["box"]
                ix1 = max(x1, sx1)
                iy1 = max(y1, sy1)
                ix2 = min(x2, sx2)
                iy2 = min(y2, sy2)
                iw = max(0, ix2 - ix1)
                ih = max(0, iy2 - iy1)
                inter = iw * ih
                a2 = max(1, (sx2 - sx1) * (sy2 - sy1))
                iou = inter / max(1, a1 + a2 - inter)
                if iou > 0.5:
                    keep = False
                    break
            if keep:
                selected.append(c)
            if len(selected) >= 2:
                break

        if selected:
            best = dict(selected[0])
            best["detections"] = selected

        if self.debug_log_refer_infer and best["state"] == "unknown":
            now = time.time()
            if now - self.last_unknown_warn_t > 1.0:
                if first_exception:
                    self.get_logger().warn(f"refer infer unknown, first exception: {first_exception}")
                else:
                    self.get_logger().warn("refer infer unknown, no boxes from references")
                self.last_unknown_warn_t = now

        return best

    def image_callback(self, msg: Image):
        if not self.lock.acquire(blocking=False):
            return

        try:
            frame = ros_image_to_bgr(msg)
            if self.swap_rb:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            crop, (x1, y1, x2, y2) = self.get_crop(frame)
            if crop.size == 0:
                return

            if self.pending_save > 0:
                stamp = f"{msg.header.stamp.sec}_{msg.header.stamp.nanosec}"
                base = self.pending_name if self.pending_name else "refer"
                filename = f"{base}_{stamp}_{self.save_index:04d}.jpg"
                full_path = os.path.join(self.save_refer_dir, filename)
                save_img = crop if self.save_crop_only else frame
                if cv2.imwrite(full_path, save_img):
                    self.get_logger().info(f"Saved refer image: {full_path}")
                    self.save_index += 1
                self.pending_save -= 1
                self.pending_name = ""

            if self.frames % self.infer_stride == 0:
                best = self.infer_with_reference(crop)
                self.last_best = best
            else:
                best = self.last_best
            dets = best.get("detections", [])
            dets_lr = sorted(dets, key=lambda d: (d["box"][0] + d["box"][2]) * 0.5)[:2]
            left_raw = dets_lr[0] if len(dets_lr) >= 1 else {"state": "unknown", "conf": 0.0}
            right_raw = dets_lr[1] if len(dets_lr) >= 2 else {"state": "unknown", "conf": 0.0}

            if left_raw["conf"] < self.state_conf_threshold:
                left_raw = {"state": "unknown", "conf": left_raw["conf"]}
            if right_raw["conf"] < self.state_conf_threshold:
                right_raw = {"state": "unknown", "conf": right_raw["conf"]}

            vis_dets = [d for d in dets_lr if d.get("conf", 0.0) >= self.state_conf_threshold]

            self.left_state_hist.append(left_raw["state"])
            self.right_state_hist.append(right_raw["state"])
            left_state = max(set(self.left_state_hist), key=self.left_state_hist.count)
            right_state = max(set(self.right_state_hist), key=self.right_state_hist.count)

            out = String()
            out.data = (
                f"left_state={left_state},left_raw={left_raw['state']},left_conf={left_raw['conf']:.3f},"
                f"right_state={right_state},right_raw={right_raw['state']},right_conf={right_raw['conf']:.3f},"
                f"stamp={msg.header.stamp.sec}.{msg.header.stamp.nanosec}"
            )
            self.pub.publish(out)

            if self.visualize:
                vis = frame.copy()
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 0), 2)
                for i, d in enumerate(vis_dets):
                    bx1, by1, bx2, by2 = d["box"]
                    cv2.rectangle(vis, (x1 + bx1, y1 + by1), (x1 + bx2, y1 + by2), (0, 255, 0), 2)
                    cv2.putText(
                        vis,
                        f"{i}:{d['state']} {d['conf']:.2f}",
                        (x1 + bx1, max(20, y1 + by1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )
                self.frames += 1
                fps = self.frames / max(time.time() - self.t0, 1e-6)
                cv2.putText(
                    vis,
                    f"L:{left_state} R:{right_state} FPS:{fps:.1f}",
                    (20, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                if self.debug_view_scale != 1.0:
                    vis = cv2.resize(
                        vis,
                        dsize=None,
                        fx=float(self.debug_view_scale),
                        fy=float(self.debug_view_scale),
                        interpolation=cv2.INTER_AREA,
                    )
                cv2.imshow("TrafficLight Refer Inference", vis)
                cv2.waitKey(1)

        except Exception as e:
            self.get_logger().error(f"callback error: {e}")
        finally:
            self.lock.release()


def main(args=None):
    rclpy.init(args=args)
    node = TrafficLightReferNode()
    try:
        rclpy.spin(node)
    finally:
        if node.visualize:
            cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
