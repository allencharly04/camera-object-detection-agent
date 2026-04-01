"""
launch.py — starts the HTTP server and WebSocket/YOLO server together.
Run:  python launch.py
"""
import subprocess
import sys
import os
import socket
import time
import threading

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"

def run_http():
    subprocess.run([sys.executable, "http_server.py"], cwd=os.path.dirname(__file__))

if __name__ == "__main__":
    ip = get_local_ip()

    print("=" * 58)
    print("  VISION AGENT — Real-Time Object Detection")
    print("=" * 58)
    print()
    print("  Step 1 — Make sure your laptop and Samsung Tab")
    print("           are on the SAME Wi-Fi network.")
    print()
    print(f"  Step 2 — Open this URL on your Samsung Tab browser:")
    print(f"           http://{ip}:8764")
    print()
    print(f"  Step 3 — In the app, set server to:")
    print(f"           ws://{ip}:8765")
    print()
    print("  Step 4 — Tap CAMERA, then tap DETECT.")
    print()
    print("  (Ctrl+C to stop)")
    print("=" * 58)
    print()

    # Start HTTP server in background thread
    t = threading.Thread(target=run_http, daemon=True)
    t.start()
    time.sleep(0.5)

    # Start WebSocket + YOLO server (blocking)
    import asyncio
    import sys
    sys.path.insert(0, os.path.dirname(__file__))

    # Inline the server main so we get one clean process
    from server import main
    asyncio.run(main())
