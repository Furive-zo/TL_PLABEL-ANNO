# YOLOE Real-time Traffic Light Detection

## 1) Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you already installed with NumPy 2.x, fix ABI mismatch:
```bash
pip install --force-reinstall "numpy<2"
```

To use YOLOE text prompts, install CLIP once:
```bash
pip install "git+https://github.com/ultralytics/CLIP.git"
```

## 2) Run (webcam)
```bash
python3 realtime_traffic_light.py \
  --weights ckpts/yoloe-11l-seg.pt \
  --source auto \
  --use-text-prompt \
  --prompt-classes "red traffic light" "yellow traffic light" "green traffic light" "green left arrow traffic light"
```

## 3) Run (video file)
```bash
python3 realtime_traffic_light.py \
  --weights ckpts/yoloe-11l-seg.pt \
  --source path/to/video.mp4 \
  --use-text-prompt \
  --prompt-classes "red traffic light" "yellow traffic light" "green traffic light" "green left arrow traffic light"
```

## 4) Inspect model classes
```bash
python3 realtime_traffic_light.py --weights ckpts/yoloe-11l-seg.pt --list-classes
```

## 5) ROS2 topic subscription inference
Subscribe `/sensing/camera/camera6/image_raw` and run YOLOE inference:
```bash
source /opt/ros/$ROS_DISTRO/setup.bash
python3 ros2_traffic_light_node.py \
  --ros-args \
  -p weights:=ckpts/yoloe-11l-seg.pt \
  -p image_topic:=/sensing/camera/camera6/image_raw \
  -p use_text_prompt:=true \
  -p prompt_classes:="['red traffic light','yellow traffic light','green traffic light','green left arrow traffic light']" \
  -p enable_vp_verify:=true \
  -p vp_prompt_class:='traffic light' \
  -p visualize:=false \
  -p result_topic:=/traffic_light/state
```

To inspect the exact frame fed into the model:
```bash
python3 ros2_traffic_light_node.py \
  --ros-args \
  -p image_topic:=/sensing/camera/camera6/image_raw \
  -p debug_show_input:=true \
  -p debug_save_input:=true \
  -p debug_save_dir:=debug_model_inputs \
  -p debug_save_interval:=10 \
  -p debug_view_scale:=0.5 \
  -p swap_rb:=true
```

Read output state:
```bash
ros2 topic echo /traffic_light/state
```

## Options
- `--conf 0.25` : detection confidence threshold
- `--imgsz 960` : inference size
- `--device cpu` or `--device 0` : run on CPU/GPU
- `--show-all` : draw all classes (useful if traffic-light class name isn't recognized)
- `--traffic-class-id 9` : force traffic-light class id (COCO typically 9)
- `--source auto` : automatically select the first available camera
- `--camera-scan-max 10` : max camera index to probe when using `--source auto`
- `--use-text-prompt` : enable prompt-based 4-state classification
- `--prompt-classes ...` : custom prompt list (e.g. red/yellow/green/green-left)

## Notes
- This script first detects traffic lights with YOLOE, then estimates light state (`red`, `yellow`, `green`, `unknown`) using HSV color ratios inside each detected region.
- Prompt mode can output 4 states: `red`, `yellow`, `green`, `green_left`.
- If your checkpoint class names are numeric (`0..79`), set `--traffic-class-id 9`.
- If webcam open fails, verify camera device permissions or test with a video file source first.
- ROS2 node converts `sensor_msgs/Image` directly with NumPy/OpenCV (no `cv_bridge` dependency in runtime path).
- ROS2 node supports YOLOE text prompts via `use_text_prompt` + `prompt_classes`.
- ROS2 node supports 2-stage verification: HSV max-blob center -> YOLOE visual prompt (`enable_vp_verify`).
- Quit with `q` or `ESC`.

HSV 분리 결과 3개를 보려면 `-p debug_show_hsv_masks:=true` 를 추가하세요.
