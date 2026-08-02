from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from desktop.api_client import ApiClient
from desktop.capture import capture_window, image_to_jpeg_bytes
from desktop.dedupe import DedupeGate, alert_fingerprint
from desktop.window_enum import WindowInfo, find_window


StatusCallback = Callable[[str], None]
AlertCallback = Callable[[dict[str, Any], str, WindowInfo], None]


@dataclass
class MonitorScheduler:
    client: ApiClient
    get_config: Callable[[], dict[str, Any]]
    on_status: StatusCallback
    on_alert: AlertCallback
    dedupe: DedupeGate = field(default_factory=DedupeGate)
    _thread: threading.Thread | None = None
    _stop: threading.Event = field(default_factory=threading.Event)
    _busy: threading.Lock = field(default_factory=threading.Lock)
    last_result: dict[str, Any] | None = None
    last_error: str | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="monitor-loop")
        self._thread.start()
        self.on_status("Monitoring started")

    def stop(self) -> None:
        self._stop.set()
        self.on_status("Monitoring stopped")

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop.is_set())

    def _resolve_window(self, cfg: dict[str, Any]) -> WindowInfo | None:
        hwnd = int(cfg.get("window_hwnd") or 0)
        substr = str(cfg.get("window_title_substr") or "")
        return find_window(hwnd=hwnd or None, title_substr=substr or None)

    def _loop(self) -> None:
        while not self._stop.is_set():
            cfg = self.get_config()
            interval = max(int(cfg.get("min_interval_sec", 30)), int(cfg.get("interval_sec", 60)))
            self.dedupe.cooldown_sec = int(cfg.get("cooldown_sec", 600))
            alert_levels = set(cfg.get("alert_levels") or ["medium", "high"])

            if not self._busy.acquire(blocking=False):
                self.on_status("Previous inference still running · skip this capture")
                self._sleep(interval)
                continue

            try:
                self._tick(cfg, alert_levels)
            except Exception as exc:
                self.last_error = str(exc)
                self.on_status(f"Error: {exc}")
                traceback.print_exc()
            finally:
                self._busy.release()

            self._sleep(interval)

    def _sleep(self, seconds: int) -> None:
        end = time.time() + seconds
        while time.time() < end:
            if self._stop.is_set():
                return
            time.sleep(0.25)

    def _tick(self, cfg: dict[str, Any], alert_levels: set[str]) -> None:
        window = self._resolve_window(cfg)
        if window is None:
            self.on_status("Target window not found · reselect in Settings")
            return
        if not window.visible:
            self.on_status(f"Window hidden · skip: {window.title[:40]}")
            return

        self.on_status(f"Capturing · {window.title[:40]}")
        captured = capture_window(window, max_side=int(cfg.get("max_image_side", 1280)))
        if captured is None:
            self.on_status("Capture failed (window may be minimized)")
            return
        image, live = captured

        self.on_status("Inferring…")
        jpeg = image_to_jpeg_bytes(image)
        payload = self.client.detect_jpeg(
            jpeg,
            filename=f"monitor_{live.hwnd}.jpg",
            upload_mode=str(cfg.get("upload_mode") or "original"),
        )
        payload["_capture_meta"] = {
            "hwnd": live.hwnd,
            "title": live.title,
            "left": live.left,
            "top": live.top,
            "width": live.width,
            "height": live.height,
            "image_width": image.size[0],
            "image_height": image.size[1],
        }
        self.last_result = payload
        risk = str(payload.get("risk_level") or "low")
        self.on_status(f"Done · risk={risk} · {live.title[:32]}")

        if risk not in alert_levels:
            return
        if payload.get("compliance_status") == "selective_reject":
            return

        fp = alert_fingerprint(payload)
        if not self.dedupe.should_alert(fp, risk):
            self.on_status(f"Cooldownoldown · skip duplicate alert ({fp})")
            return

        saved = self.client.save_alert(payload)
        alert_id = str(saved.get("id") or "")
        self.dedupe.mark_fired(fp)
        payload["_fingerprint"] = fp
        payload["_alert_id"] = alert_id
        self.on_alert(payload, alert_id, live)
