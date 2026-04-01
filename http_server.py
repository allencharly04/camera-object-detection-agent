"""
Simple HTTP server to serve index.html to the Samsung Tab.
Run this alongside server.py (in a second terminal, or as a thread).
"""
import http.server
import socketserver
import os

PORT = 8764
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def log_message(self, format, *args):
        pass  # suppress noisy access logs

if __name__ == "__main__":
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        print(f"[HTTP] Serving tab UI at http://0.0.0.0:{PORT}")
        httpd.serve_forever()
