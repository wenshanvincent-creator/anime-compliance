from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def is_api_up(base_url: str = "http://127.0.0.1:8000") -> bool:
    try:
        r = httpx.get(f"{base_url.rstrip('/')}/health", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


def ensure_server(
    base_url: str = "http://127.0.0.1:8000",
    *,
    wait_s: float = 90.0,
) -> subprocess.Popen | None:
    """若本地 API 未就绪则拉起 uvicorn；返回子进程（已存在则 None）。"""
    if is_api_up(base_url):
        return None
    python = sys.executable
    proc = subprocess.Popen(
        [
            python,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if is_api_up(base_url):
            return proc
        if proc.poll() is not None:
            raise RuntimeError("uvicorn failed to start; run: uvicorn app.main:app")
        time.sleep(0.5)
    raise RuntimeError("Timed out waiting for API to become ready")
