"""
Vision Agent Server — YOLO-World + Llama3.1 Edition
─────────────────────────────────────────────────────
How it works:
  1. YOLO-World detects objects every frame in real-time (fast)
  2. For each detected object, llama3.1 (text only, no image)
     generates a more specific, natural label based on:
       - The YOLO class name
       - All other objects visible in the same scene
       - Confidence score
  3. Labels are cached so llama only runs once per unique object

Result: labels go from "bottle" → "glass water bottle"
        or "cereal box" → "breakfast cereal cardboard box"
        Much faster than LLaVA (2-3 sec vs 30-60 sec)
"""

import asyncio
import websockets
import json
import numpy as np
import cv2
import socket
import logging
import time
import base64
import threading
from collections import OrderedDict
from ultralytics import YOLOWorld
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────
YOLO_MODEL    = "yolov8s-worldv2.pt"
CONFIDENCE    = 0.28
MAX_DETS      = 15
PORT          = 8765

OLLAMA_URL    = "http://localhost:11434/api/generate"
OLLAMA_MODEL  = "llama3.1:latest"   # text-only, fast (~2-3 sec on CPU)

CACHE_TTL     = 20.0    # seconds before re-describing same object
MAX_QUEUE     = 8       # max pending llama jobs
# ──────────────────────────────────────────────────────────────────────────────

VOCABULARY = [
    # People & body
    "person", "man", "woman", "child", "hand", "face", "finger",
    # Fresh food & fruit
    "apple", "banana", "orange", "grape", "strawberry", "lemon",
    "watermelon", "mango", "avocado", "peach", "pear",
    "carrot", "broccoli", "potato", "tomato", "cucumber", "corn",
    "onion", "garlic", "pepper", "lettuce", "mushroom",
    "bread", "toast", "croissant", "bagel",
    "pizza", "burger", "hot dog", "sandwich", "wrap",
    "pasta", "rice", "noodles", "soup", "salad", "egg",
    "cake", "cookie", "donut", "muffin", "chocolate bar",
    "cheese", "butter", "yogurt", "ice cream",
    # Packaged food & snacks
    "pringles can", "chips bag", "cereal box", "instant noodles packet",
    "rice packet", "snack bag", "candy", "granola bar",
    "biscuit packet", "chocolate box", "popcorn bag",
    "fish tin", "canned food", "jar",
    # Drinks & containers
    "water bottle", "plastic bottle", "glass bottle", "wine bottle",
    "beer can", "soda can", "energy drink can",
    "cup", "mug", "coffee cup", "tea cup", "drinking glass",
    "wine glass", "juice box", "milk carton",
    "thermos", "flask", "kettle", "pitcher",
    # Kitchen & dining
    "plate", "bowl", "tray", "pan", "pot", "cutting board",
    "spoon", "fork", "knife", "chopsticks", "spatula",
    "toaster", "microwave", "blender", "coffee machine",
    "refrigerator", "oven", "sink",
    # Electronics
    "laptop", "computer monitor", "keyboard", "mouse",
    "smartphone", "mobile phone", "tablet",
    "headphones", "earphones", "bluetooth speaker",
    "camera", "television", "remote control",
    "charger", "power bank", "usb cable", "usb drive",
    "printer", "router", "smartwatch", "calculator",
    # Furniture & room
    "chair", "sofa", "couch", "stool", "bench",
    "table", "desk", "shelf", "bookcase",
    "bed", "pillow", "blanket",
    "door", "window", "curtain", "lamp",
    "mirror", "clock", "picture frame", "vase", "plant",
    "trash can", "box", "basket",
    # Personal items
    "backpack", "handbag", "wallet", "suitcase",
    "glasses", "sunglasses", "watch", "ring",
    "hat", "cap", "helmet",
    "shoe", "sneaker", "boot", "sandal",
    "jacket", "coat", "shirt", "hoodie", "scarf", "umbrella",
    # Stationery & books
    "book", "notebook", "magazine", "newspaper",
    "pen", "pencil", "marker", "highlighter",
    "scissors", "tape", "ruler", "eraser", "folder",
    # Tools
    "hammer", "screwdriver", "wrench", "drill", "flashlight", "battery",
    # Health & hygiene
    "toothbrush", "toothpaste", "soap", "shampoo",
    "medicine bottle", "thermometer", "tissue box", "toilet paper", "towel",
    # Outdoor & vehicles
    "car", "bicycle", "motorcycle", "bus", "truck",
    "traffic light", "stop sign", "tree", "flower", "rock",
    "bird", "cat", "dog", "rabbit",
    # Sports
    "ball", "football", "basketball", "tennis ball", "dumbbell", "yoga mat",
    # Misc
    "key", "coin", "banknote", "credit card",
    "lighter", "candle", "toy", "stuffed animal", "guitar", "headset",
]

# ─── Load YOLO-World ──────────────────────────────────────────────────────────
log.info(f"Loading YOLO-World: {YOLO_MODEL}")
yolo = YOLOWorld(YOLO_MODEL)
yolo.set_classes(VOCABULARY)
log.info(f"YOLO-World ready — {len(VOCABULARY)} classes.")

# ─── Label cache ──────────────────────────────────────────────────────────────
description_cache: OrderedDict = OrderedDict()
cache_lock = threading.Lock()

def make_cache_key(label: str, x1: int, y1: int, x2: int, y2: int, fw: int, fh: int) -> str:
    """Coarse grid so nearby same-class boxes share a description."""
    gx = int(((x1 + x2) / 2) / fw * 5)
    gy = int(((y1 + y2) / 2) / fh * 4)
    return f"{label}|{gx}|{gy}"

def get_cached(key: str):
    with cache_lock:
        entry = description_cache.get(key)
        if entry and (time.time() - entry["ts"]) < CACHE_TTL:
            return entry["desc"]
    return None

def set_cached(key: str, desc: str):
    with cache_lock:
        description_cache[key] = {"desc": desc, "ts": time.time()}
        if len(description_cache) > 300:
            description_cache.popitem(last=False)

# ─── Llama worker ─────────────────────────────────────────────────────────────
llama_queue: asyncio.Queue = None

async def llama_worker():
    log.info("Llama3.1 label worker started.")
    loop = asyncio.get_event_loop()
    while True:
        item = await llama_queue.get()
        target_label, scene_labels, cache_key = item
        try:
            desc = await loop.run_in_executor(None, query_llama, target_label, scene_labels)
            set_cached(cache_key, desc)
            log.info(f"Llama [{target_label}] → [{desc}]")
        except Exception as e:
            log.warning(f"Llama error for '{target_label}': {e}")
            set_cached(cache_key, target_label)   # fall back to YOLO label
        finally:
            llama_queue.task_done()

def query_llama(target_label: str, scene_labels: list) -> str:
    """
    Ask llama3.1 for a more specific label.
    Text-only — fast on CPU (2-3 seconds).
    """
    scene_context = ", ".join(scene_labels) if scene_labels else "unknown scene"

    prompt = (
        f"You are a smart object labeler for a real-time camera detection system.\n"
        f"An AI vision model detected: '{target_label}'\n"
        f"Other objects visible in the same scene: {scene_context}\n\n"
        f"Give a SHORT, specific label (3-5 words max) that best describes "
        f"what this '{target_label}' most likely is, considering the scene context.\n"
        f"Be specific but realistic. Examples:\n"
        f"  bottle + kitchen scene → 'glass water bottle'\n"
        f"  bottle + desk scene → 'plastic sports bottle'\n"
        f"  cereal box + kitchen → 'breakfast cereal cardboard box'\n"
        f"  person + gym → 'person exercising'\n"
        f"  cup + office desk → 'ceramic coffee mug'\n\n"
        f"Reply with ONLY the short label. No explanation. No punctuation."
    )

    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 15,
            "num_gpu": 0,       # force CPU
        },
    }

    resp = requests.post(OLLAMA_URL, json=payload, timeout=30)
    resp.raise_for_status()
    text = resp.json().get("response", "").strip()

    # Strip quotes if model wraps the answer
    text = text.strip('"\'')

    # If response is too long or weird, fall back
    if len(text) > 60 or "\n" in text:
        return target_label

    return text or target_label

# ─── Colour palette ───────────────────────────────────────────────────────────
PALETTE = [
    "#ff3838","#ff9d97","#ff701f","#ffb21d","#cfdc32","#48f90a","#92dc17",
    "#3ddb86","#1a9334","#00d4c8","#2c99a8","#00c2ff","#344593","#6473ff",
    "#0018ec","#8438ff","#520085","#cb38ff","#ff95cd","#ff37c7",
]

def get_colour(cls_id: int) -> list:
    h = PALETTE[cls_id % len(PALETTE)].lstrip("#")
    return [int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)]

# ─── WebSocket handler ────────────────────────────────────────────────────────
connected_clients = set()

async def handle_client(websocket):
    addr = websocket.remote_address
    log.info(f"Client connected: {addr}")
    connected_clients.add(websocket)

    try:
        async for message in websocket:
            # Decode frame
            if isinstance(message, (bytes, bytearray)):
                img_bytes = message
            else:
                payload   = json.loads(message)
                img_bytes = base64.b64decode(payload.get("image",""))

            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            fh, fw = frame.shape[:2]

            # ── YOLO-World ─────────────────────────────────────────────────
            t0      = time.time()
            results = yolo(frame, conf=CONFIDENCE, max_det=MAX_DETS, verbose=False)[0]
            ms      = round((time.time() - t0) * 1000)

            raw_detections = []
            if results.boxes is not None:
                boxes  = results.boxes.xyxy.cpu().numpy()
                confs  = results.boxes.conf.cpu().numpy()
                clsids = results.boxes.cls.cpu().numpy().astype(int)
                for box, conf, cls_id in zip(boxes, confs, clsids):
                    x1, y1, x2, y2 = map(int, box)
                    label = VOCABULARY[cls_id] if cls_id < len(VOCABULARY) else "object"
                    raw_detections.append({
                        "label": label, "conf": float(conf),
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "cls_id": int(cls_id),
                    })

            # All YOLO labels in this frame = scene context for llama
            scene_labels = list({d["label"] for d in raw_detections})

            # ── Enrich each detection ──────────────────────────────────────
            detections = []
            queued = 0
            for d in raw_detections:
                cache_key  = make_cache_key(
                    d["label"], d["x1"], d["y1"], d["x2"], d["y2"], fw, fh
                )
                rich_label = get_cached(cache_key)

                if rich_label is None:
                    rich_label = d["label"]   # show YOLO label immediately
                    # Queue llama enrichment
                    if queued < MAX_QUEUE and not llama_queue.full():
                        other_labels = [s for s in scene_labels if s != d["label"]]
                        set_cached(cache_key, d["label"])  # placeholder
                        await llama_queue.put((d["label"], other_labels, cache_key))
                        queued += 1

                detections.append({
                    "label":  rich_label,
                    "conf":   round(d["conf"], 2),
                    "x1": d["x1"], "y1": d["y1"],
                    "x2": d["x2"], "y2": d["y2"],
                    "colour": get_colour(d["cls_id"]),
                    "cls_id": d["cls_id"],
                })

            await websocket.send(json.dumps({
                "detections": detections,
                "count":      len(detections),
                "ms":         ms,
            }))

    except websockets.exceptions.ConnectionClosedOK:
        log.info(f"Disconnected: {addr}")
    except websockets.exceptions.ConnectionClosedError as e:
        log.warning(f"Connection error {addr}: {e}")
    except Exception as e:
        log.error(f"Error {addr}: {e}", exc_info=True)
    finally:
        connected_clients.discard(websocket)


def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"


async def main():
    global llama_queue
    llama_queue = asyncio.Queue(maxsize=20)

    ip = get_local_ip()
    log.info("=" * 60)
    log.info("  Vision Agent — YOLO-World + Llama3.1 Edition")
    log.info("=" * 60)
    log.info(f"  WebSocket : ws://{ip}:{PORT}")
    log.info(f"  Tab UI    : http://{ip}:8764")
    log.info(f"  LLM       : {OLLAMA_MODEL} (text enrichment)")
    log.info("=" * 60)
    log.info("  YOLO detects instantly → Llama enriches label in ~2-3s")
    log.info("  'bottle' → 'glass water bottle'")
    log.info("  'cereal box' → 'breakfast cereal cardboard box'")
    log.info("=" * 60)

    # Check Ollama
    try:
        requests.get("http://localhost:11434", timeout=3)
        log.info("Ollama is running ✓")
    except Exception:
        log.warning("Ollama not found — labels will stay as YOLO names.")
        log.warning("Make sure Ollama is running in the background.")

    asyncio.create_task(llama_worker())

    async with websockets.serve(
        handle_client, "0.0.0.0", PORT,
        max_size=10_000_000,
        ping_interval=20,
        ping_timeout=30,
    ):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
