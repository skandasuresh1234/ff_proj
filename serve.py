"""FastAPI server that serves roster pages and provides a sync endpoint.

Local usage:
    python serve.py [--port PORT]

Production (Render):
    uvicorn serve:app --host 0.0.0.0 --port $PORT

POST /api/sync   — triggers roster_graph.py regeneration.
GET  /api/sync-status — returns JSON with sync state and last-sync time.
Static files served from data/roster_graphs/.
"""

import os
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "data" / "roster_graphs"
SYNC_STATE_FILE = ROOT / "data" / ".last_sync"

_sync_status = {"running": False, "last_sync": None, "last_error": None}


def _load_last_sync():
    if SYNC_STATE_FILE.exists():
        try:
            ts = float(SYNC_STATE_FILE.read_text().strip())
            _sync_status["last_sync"] = ts
        except ValueError:
            pass


def _run_sync():
    if _sync_status["running"]:
        return
    _sync_status["running"] = True
    _sync_status["last_error"] = None
    try:
        python = sys.executable
        result = subprocess.run(
            [python, str(ROOT / "roster_graph.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            _sync_status["last_error"] = result.stderr[-500:] if result.stderr else "Unknown error"
        else:
            ts = time.time()
            _sync_status["last_sync"] = ts
            SYNC_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            SYNC_STATE_FILE.write_text(str(ts))
    except subprocess.TimeoutExpired:
        _sync_status["last_error"] = "Sync timed out (>5 min)"
    except Exception as e:
        _sync_status["last_error"] = str(e)
    finally:
        _sync_status["running"] = False


@asynccontextmanager
async def lifespan(application: FastAPI):
    _load_last_sync()
    yield


app = FastAPI(lifespan=lifespan)


SYNC_COOLDOWN = 3600  # seconds (1 hour)


@app.post("/api/sync")
async def trigger_sync():
    if _sync_status["running"]:
        return JSONResponse({"ok": False, "message": "Sync already running"}, status_code=409)
    last = _sync_status.get("last_sync")
    if last and (time.time() - last) < SYNC_COOLDOWN:
        mins_left = int((SYNC_COOLDOWN - (time.time() - last)) / 60)
        return JSONResponse(
            {"ok": False, "message": f"Synced recently — wait ~{mins_left}m"},
            status_code=429,
        )
    t = threading.Thread(target=_run_sync, daemon=True)
    t.start()
    return {"ok": True, "message": "Sync started"}


@app.get("/api/sync-status")
async def sync_status():
    return {
        "running": _sync_status["running"],
        "last_sync": _sync_status["last_sync"],
        "last_error": _sync_status["last_error"],
    }


# Serve static files from data/roster_graphs/ at root
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8080))
    # Allow --port override for local dev
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=port)
    args = parser.parse_args()
    uvicorn.run("serve:app", host="0.0.0.0", port=args.port, reload=False)
