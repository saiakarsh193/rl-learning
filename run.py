"""Start the RL Lab server.

    .venv\\Scripts\\python.exe run.py

Settings (environment variables): HOST, PORT, RL_LAB_RELOAD. See README.md.
"""
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # rllab (the RL package) and backend (its web wrapper)

import uvicorn  # noqa: E402

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))
RELOAD = os.environ.get("RL_LAB_RELOAD", "") in ("1", "true", "yes")


def lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return None


if __name__ == "__main__":
    built = (ROOT / "frontend" / "dist").is_dir()
    print("RL Lab is running")
    print(f"  API + app:          http://127.0.0.1:{PORT}" + ("" if built else "   (API only: frontend not built)"))
    if HOST == "0.0.0.0" and (ip := lan_ip()):
        print(f"  on your network:    http://{ip}:{PORT}")
    if not built:
        print("  dev frontend:       run `npm run dev` in frontend/, then open http://127.0.0.1:5173")
    uvicorn.run("backend.server:app", host=HOST, port=PORT, reload=RELOAD,
                reload_dirs=[str(ROOT / "rllab"), str(ROOT / "backend")] if RELOAD else None, log_level="warning")
