# Vision Agent — Real-Time Object Detection on Samsung Tab

Point your Samsung Tab camera at anything and see **live bounding boxes + labels** drawn
directly on the camera feed, powered by YOLOv8 running on your laptop.

---

## How it works

```
Samsung Tab (browser)
  ├─ Opens camera
  ├─ Sends JPEG frames via WebSocket → Laptop
  └─ Receives bounding box coords → draws boxes on canvas over video

Laptop (Python)
  ├─ HTTP server  — serves index.html to the Tab
  ├─ WebSocket server — receives frames
  └─ YOLOv8 — detects objects, returns box coords + labels
```

No app install needed on the Tab — just a browser.

---

## Setup (one time)

### 1. Install dependencies
```bash
conda activate <your-env>
pip install -r requirements.txt
```

YOLOv8 will auto-download `yolov8n.pt` (~6 MB) on first run.

### 2. Connect to the same Wi-Fi
Your laptop and Samsung Tab must be on the **same Wi-Fi network**.

---

## Run

```bash
cd "D:\allen\Agents\vision-agent"
python launch.py
```

You will see output like:
```
Open this URL on your Samsung Tab browser:
  http://192.168.1.10:8764

In the app, set server to:
  ws://192.168.1.10:8765
```

### On the Samsung Tab
1. Open **Chrome** (or Samsung Internet)
2. Navigate to `http://192.168.1.10:8764`  ← use the IP shown above
3. Tap **CAMERA** → allow camera permission
4. Type the WebSocket address in the SERVER field: `ws://192.168.1.10:8765`
5. Tap **DETECT**

Bounding boxes and labels appear live on the camera screen.

---

## Controls

| Button | Action |
|--------|--------|
| CAMERA | Start / stop camera |
| DETECT | Start / stop detection (connects to server) |
| FLIP   | Switch front ↔ rear camera |

---

## Tuning

| Setting | File | Default | Notes |
|---------|------|---------|-------|
| Send FPS | `index.html` → `SEND_FPS` | 10 | Higher = smoother but more CPU |
| Confidence | `server.py` → `CONFIDENCE` | 0.40 | Lower = more detections |
| Model size | `server.py` → `MODEL_PATH` | `yolov8n.pt` | `yolov8s.pt` = more accurate, slower |

---

## Models

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| yolov8n.pt | 6 MB  | fastest | good |
| yolov8s.pt | 22 MB | fast    | better |
| yolov8m.pt | 50 MB | medium  | best for laptop |

Change `MODEL_PATH` in `server.py`.

---

## Troubleshooting

**Tab can't reach the server**
- Check both devices are on same Wi-Fi
- Check Windows Firewall — allow Python on ports 8764 and 8765
- Try pinging `192.168.x.x` from the Tab browser

**Camera permission denied**
- Chrome requires HTTPS for camera except on `localhost`
- If blocked: go to `chrome://flags` → search "insecure origins" → add `http://192.168.x.x:8764`

**Boxes are mirrored/offset**
- If using front camera, mirroring is applied automatically
- Switch cameras with the FLIP button

**Slow / laggy**
- Lower `SEND_FPS` in `index.html` (try 6–8)
- Use `yolov8n.pt` (default, fastest)
- Close other apps on laptop
