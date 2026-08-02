from __future__ import annotations

import threading
import tkinter as tk
from typing import Any

import pystray
from PIL import Image, ImageDraw

from desktop.dpi import enable_dpi_awareness

enable_dpi_awareness()

from desktop.alert_ui import AlertUI
from desktop.api_client import ApiClient
from desktop.config_store import load_config, save_config
from desktop.scheduler import MonitorScheduler
from desktop.server_embed import ensure_server
from desktop.settings_ui import SettingsWindow
from desktop.window_enum import WindowInfo


def _make_icon(color: str = "#22c55e") -> Image.Image:
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((8, 8, 56, 56), fill=color)
    draw.rectangle((28, 20, 36, 44), fill="white")
    return img


class MonitorApp:
    def __init__(self) -> None:
        self.cfg = load_config()
        self.client = ApiClient(self.cfg.get("api_base", "http://127.0.0.1:8000"))
        self.status_text = "Starting…"
        self._server_proc = None
        self.alert_ui = AlertUI(
            report_url_fn=self.client.report_url,
            on_mute=self._mute,
        )
        self.scheduler = MonitorScheduler(
            client=self.client,
            get_config=self._get_cfg,
            on_status=self._set_status,
            on_alert=self._on_alert,
        )
        self.settings = SettingsWindow(
            get_config=self._get_cfg,
            save_config=self._save_cfg,
            on_start=self.start_monitor,
            on_stop=self.stop_monitor,
            get_status=lambda: self.status_text,
            is_running=lambda: self.scheduler.running,
        )
        self.icon: pystray.Icon | None = None

    def _get_cfg(self) -> dict[str, Any]:
        return dict(self.cfg)

    def _save_cfg(self, cfg: dict[str, Any]) -> None:
        self.cfg = dict(cfg)
        save_config(self.cfg)
        self.client = ApiClient(self.cfg.get("api_base", "http://127.0.0.1:8000"))
        self.scheduler.client = self.client
        self.alert_ui.report_url_fn = self.client.report_url

    def _set_status(self, text: str) -> None:
        self.status_text = text
        if self.icon is not None:
            self.icon.title = f"Anime Compliance · {text[:48]}"

    def _mute(self, fingerprint: str, seconds: int) -> None:
        self.scheduler.dedupe.mute(fingerprint, seconds)
        self._set_status(f"Alert snoozed for {seconds // 60} min")

    def _on_alert(self, payload: dict[str, Any], alert_id: str, window: WindowInfo) -> None:
        self._set_status(f"Alert · {payload.get('risk_level')} · popup shown")
        self.alert_ui.show_alert(
            payload,
            alert_id,
            window,
            overlay_seconds=int(self.cfg.get("overlay_seconds", 12)),
        )

    def open_settings(self, _icon=None, _item=None) -> None:
        root = self.alert_ui.ensure_root()

        def _open():
            self.settings.open(master=root)

        try:
            root.after(0, _open)
        except tk.TclError:
            _open()

    def start_monitor(self) -> None:
        if not self.cfg.get("window_hwnd") and not self.cfg.get("window_title_substr"):
            self._set_status("Select a target window first")
            return
        self.scheduler.start()
        if self.icon:
            self.icon.icon = _make_icon("#3b82f6")

    def stop_monitor(self) -> None:
        self.scheduler.stop()
        if self.icon:
            self.icon.icon = _make_icon("#9ca3af")

    def quit_app(self, icon=None, _item=None) -> None:
        self.stop_monitor()
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
            except Exception:
                pass
        try:
            if icon is not None:
                icon.stop()
            elif self.icon is not None:
                self.icon.stop()
        except Exception:
            pass
        root = self.alert_ui._root
        if root is not None:
            try:
                root.after(0, root.quit)
            except tk.TclError:
                pass

    def run(self) -> None:
        self._set_status("Checking local API…")

        def boot_api():
            try:
                self._server_proc = ensure_server(
                    self.cfg.get("api_base", "http://127.0.0.1:8000")
                )
                self._set_status("API ready · warming up model…")
                try:
                    self.client.warmup()
                except Exception:
                    pass
                self._set_status("Model ready · open Settings to start")
            except Exception as exc:
                self._set_status(f"API failed to start: {exc}")

        threading.Thread(target=boot_api, daemon=True, name="api-boot").start()

        menu = pystray.Menu(
            pystray.MenuItem("Open settings", self.open_settings, default=True),
            pystray.MenuItem("Start monitoring", lambda: self.start_monitor()),
            pystray.MenuItem("Stop monitoring", lambda: self.stop_monitor()),
            pystray.MenuItem("Quit", self.quit_app),
        )
        self.icon = pystray.Icon(
            "anime_compliance_monitor",
            _make_icon("#9ca3af"),
            "Anime Compliance Monitor",
            menu,
        )

        # Windows：tk 必须在主线程；pystray 放后台线程
        root = self.alert_ui.ensure_root()
        threading.Thread(target=self.icon.run, daemon=True, name="tray").start()
        root.after(900, self.open_settings)

        def _on_close():
            self.quit_app(self.icon)

        try:
            root.protocol("WM_DELETE_WINDOW", lambda: root.withdraw())
        except tk.TclError:
            pass

        try:
            root.mainloop()
        finally:
            self.stop_monitor()
            if self.icon is not None:
                try:
                    self.icon.stop()
                except Exception:
                    pass
            if self._server_proc is not None:
                try:
                    self._server_proc.terminate()
                except Exception:
                    pass


def main() -> None:
    MonitorApp().run()


if __name__ == "__main__":
    main()
