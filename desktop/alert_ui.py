from __future__ import annotations

import threading
import webbrowser
from typing import Any, Callable

import tkinter as tk

from desktop.window_enum import WindowInfo

MuteCallback = Callable[[str, int], None]


REGION_COLORS = {
    "hair": "#f59e0b",
    "face": "#ef4444",
    "eyes": "#ec4899",
    "upper": "#3b82f6",
    "lower": "#8b5cf6",
}


class AlertUI:
    """告警弹窗 + 屏幕部位标注层（tk 透明置顶）。"""

    def __init__(
        self,
        *,
        report_url_fn: Callable[[str], str],
        on_mute: MuteCallback | None = None,
    ):
        self.report_url_fn = report_url_fn
        self.on_mute = on_mute
        self._root: tk.Tk | None = None
        self._lock = threading.Lock()

    def ensure_root(self) -> tk.Tk:
        with self._lock:
            if self._root is None:
                root = tk.Tk()
                root.withdraw()
                root.title("Anime Compliance Monitor")
                self._root = root
            return self._root

    def pump(self) -> None:
        root = self.ensure_root()
        try:
            root.update_idletasks()
            root.update()
        except tk.TclError:
            self._root = None

    def show_alert(
        self,
        payload: dict[str, Any],
        alert_id: str,
        window: WindowInfo,
        *,
        overlay_seconds: int = 12,
    ) -> None:
        root = self.ensure_root()
        root.after(
            0,
            lambda: self._show_alert_ui(payload, alert_id, window, overlay_seconds),
        )

    def _show_alert_ui(
        self,
        payload: dict[str, Any],
        alert_id: str,
        window: WindowInfo,
        overlay_seconds: int,
    ) -> None:
        risk = str(payload.get("risk_level") or "medium")
        ar = payload.get("artist_report") or {}
        name = ar.get("primary_display_name") or (
            (payload.get("top_matches") or [{}])[0].get("character_name") or "reference character"
        )
        regions = [
            str(f.get("region_label") or f.get("region"))
            for f in (payload.get("exceeded_features") or [])
        ]
        region_text = " · ".join(regions[:5]) if regions else "(see report)"
        fp = str(payload.get("_fingerprint") or "")

        canvas_bg = "#F7F6F3"
        surface = "#FFFFFF"
        text = "#2F3437"
        muted = "#787774"
        border = "#EAEAEA"
        if risk == "high":
            badge_bg, badge_fg = "#FDEBEC", "#9F2F2D"
            title = "High-risk similarity alert"
        else:
            badge_bg, badge_fg = "#FBF3DB", "#956400"
            title = "Medium-risk similarity alert"

        popup = tk.Toplevel(self.ensure_root())
        popup.title("Similarity alert")
        popup.attributes("-topmost", True)
        popup.resizable(False, False)
        popup.configure(bg=canvas_bg)

        body = tk.Frame(
            popup,
            bg=surface,
            highlightbackground=border,
            highlightthickness=1,
            padx=20,
            pady=18,
        )
        body.pack(padx=12, pady=12)

        tk.Label(
            body,
            text=title,
            font=("Segoe UI", 14, "bold"),
            fg=text,
            bg=surface,
            anchor="w",
        ).pack(fill="x")
        badge = tk.Label(
            body,
            text=risk.upper(),
            font=("Segoe UI", 9),
            fg=badge_fg,
            bg=badge_bg,
            padx=8,
            pady=2,
        )
        badge.pack(anchor="w", pady=(8, 0))
        tk.Label(
            body,
            text=f"Possible match  {name}",
            font=("Segoe UI", 11),
            fg=text,
            bg=surface,
            anchor="w",
        ).pack(fill="x", pady=(10, 0))
        tk.Label(
            body,
            text=f"Over-threshold regions  {region_text}",
            font=("Segoe UI", 10),
            fg=muted,
            bg=surface,
            anchor="w",
            wraplength=340,
            justify="left",
        ).pack(fill="x", pady=(6, 0))
        tk.Label(
            body,
            text=(
                "This result is a visual-similarity assistive hint only; "
                "it is not legal advice or a determination of infringement."
            ),
            font=("Segoe UI", 9),
            fg=muted,
            bg=surface,
            anchor="w",
            wraplength=340,
            justify="left",
        ).pack(fill="x", pady=(12, 14))

        btns = tk.Frame(body, bg=surface)
        btns.pack(fill="x")

        def open_report():
            if alert_id:
                webbrowser.open(self.report_url_fn(alert_id))

        def mute():
            if self.on_mute and fp:
                self.on_mute(fp, 600)
            popup.destroy()

        def false_positive():
            if self.on_mute and fp:
                self.on_mute(fp, 86400)
            popup.destroy()

        def mk_btn(parent, label, cmd, *, primary=False):
            return tk.Button(
                parent,
                text=label,
                command=cmd,
                font=("Segoe UI", 10),
                fg="#FFFFFF" if primary else text,
                bg="#111111" if primary else "#F7F6F3",
                activeforeground="#FFFFFF" if primary else text,
                activebackground="#333333" if primary else "#EFEFEA",
                relief="flat",
                borderwidth=0,
                highlightthickness=0 if primary else 1,
                highlightbackground=border,
                padx=12,
                pady=7,
                cursor="hand2",
            )

        mk_btn(btns, "View report", open_report, primary=True).pack(side="left")
        mk_btn(btns, "Snooze 10 min", mute).pack(side="left", padx=(8, 0))
        mk_btn(btns, "False positive", false_positive).pack(side="left", padx=(8, 0))

        popup.update_idletasks()
        sw = popup.winfo_screenwidth()
        sh = popup.winfo_screenheight()
        w, h = popup.winfo_reqwidth(), popup.winfo_reqheight()
        popup.geometry(f"+{sw - w - 28}+{sh - h - 80}")

        self._show_overlay(payload, window, overlay_seconds)

    def _show_overlay(
        self,
        payload: dict[str, Any],
        window: WindowInfo,
        seconds: int,
    ) -> None:
        boxes = payload.get("region_boxes") or {}
        exceeded = {
            str(f.get("region"))
            for f in (payload.get("exceeded_features") or [])
            if f.get("region")
        }
        meta = payload.get("_capture_meta") or {}
        img_w = int(meta.get("image_width") or window.width or 1)
        img_h = int(meta.get("image_height") or window.height or 1)
        left = int(meta.get("left") or window.left)
        top = int(meta.get("top") or window.top)
        win_w = int(meta.get("width") or window.width)
        win_h = int(meta.get("height") or window.height)
        if win_w <= 0 or win_h <= 0:
            return

        sx = win_w / float(img_w)
        sy = win_h / float(img_h)

        overlay = tk.Toplevel(self.ensure_root())
        overlay.overrideredirect(True)
        overlay.attributes("-topmost", True)
        try:
            overlay.attributes("-alpha", 0.35)
        except tk.TclError:
            pass
        overlay.geometry(f"{win_w}x{win_h}+{left}+{top}")
        overlay.configure(bg="black")
        try:
            # 点击穿透（Windows）
            overlay.wm_attributes("-transparentcolor", "black")
        except tk.TclError:
            pass

        canvas = tk.Canvas(overlay, width=win_w, height=win_h, highlightthickness=0, bg="black")
        canvas.pack(fill="both", expand=True)

        draw_regions = exceeded or set(boxes.keys())
        for region in draw_regions:
            box = boxes.get(region)
            if not box or len(box) != 4:
                continue
            x0, y0, x1, y1 = box
            color = REGION_COLORS.get(region, "#f97316")
            canvas.create_rectangle(
                int(x0 * sx),
                int(y0 * sy),
                int(x1 * sx),
                int(y1 * sy),
                outline=color,
                width=3,
            )
            canvas.create_text(
                int(x0 * sx) + 6,
                int(y0 * sy) + 6,
                text=region,
                anchor="nw",
                fill=color,
                font=("Segoe UI", 11, "bold"),
            )

        risk = str(payload.get("risk_level") or "")
        canvas.create_text(
            win_w - 12,
            win_h - 12,
            text=f"{risk} · click popup to view report",
            anchor="se",
            fill="#e8edf4",
            font=("Segoe UI", 10),
        )

        overlay.after(max(3, int(seconds)) * 1000, overlay.destroy)
