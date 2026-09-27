"""One-click Python launcher for SkyGuard AI.
Starts the server and automatically opens the browser.
Usage:
    python launch.py
"""
import os
import sys
import time
import webbrowser
import subprocess
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

print("====================================================================")
print("             SkyGuard AI: One-Click System Launcher                ")
print("====================================================================")

# Check if server is already responding
server_running = False
try:
    with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=1) as res:
        if res.status == 200:
            server_running = True
except Exception:
    server_running = False

server_proc = None
if not server_running:
    print("[*] Starting SkyGuard backend server on port 8000...")
    py_exec = sys.executable
    server_proc = subprocess.Popen([py_exec, os.path.join(ROOT, "src", "serve.py"), "--port", "8000"])
    time.sleep(1.5)
else:
    print("[*] Server already running on port 8000.")

print("[*] Opening SkyGuard AI Dashboard in your browser...")
webbrowser.open("http://127.0.0.1:8000")

print("\n" + "=" * 68)
print("  SkyGuard AI Dashboard is LIVE!")
print("  URL: http://127.0.0.1:8000")
print("  - GIS Map:            http://127.0.0.1:8000/map")
print("  - Fault Simulator:    http://127.0.0.1:8000/simulator")
print("  - Trend Analytics:    http://127.0.0.1:8000/trends")
print("=" * 68)
print("\n[NOTE] Keep this window open. Press Ctrl+C to stop.\n")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\nShutting down SkyGuard AI...")
    if server_proc:
        server_proc.terminate()
    print("Done.")
