from __future__ import annotations

from typing import Any

import httpx


class ApiClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 360.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self) -> dict[str, Any]:
        with httpx.Client(timeout=10.0) as client:
            r = client.get(f"{self.base_url}/health")
            r.raise_for_status()
            return r.json()

    def warmup(self) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            r = client.post(f"{self.base_url}/warmup")
            r.raise_for_status()
            return r.json()

    def detect_jpeg(
        self,
        jpeg_bytes: bytes,
        *,
        filename: str = "capture.jpg",
        upload_mode: str = "original",
    ) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            r = client.post(
                f"{self.base_url}/detect",
                params={"upload_mode": upload_mode},
                files={"file": (filename, jpeg_bytes, "image/jpeg")},
            )
            if r.is_error:
                detail = (r.text or "").strip()[:500]
                raise httpx.HTTPStatusError(
                    f"{r.status_code} {r.reason_phrase} for {r.url}"
                    + (f" · {detail}" if detail else ""),
                    request=r.request,
                    response=r,
                )
            return r.json()

    def save_alert(self, payload: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=30.0) as client:
            r = client.post(f"{self.base_url}/monitor/alerts", json=payload)
            r.raise_for_status()
            return r.json()

    def report_url(self, alert_id: str) -> str:
        return f"{self.base_url}/monitor/report?id={alert_id}"
