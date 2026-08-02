from __future__ import annotations

import tkinter as tk
from tkinter import messagebox
from typing import Any, Callable

from desktop.window_enum import list_windows

# minimalist-skill: warm off-white, charcoal CTA, hairline borders
C = {
    "canvas": "#F7F6F3",
    "surface": "#FFFFFF",
    "border": "#EAEAEA",
    "text": "#2F3437",
    "muted": "#787774",
    "cta": "#111111",
    "cta_hover": "#333333",
    "cta_fg": "#FFFFFF",
    "select_bg": "#EFEFEA",
    "pale_blue_bg": "#E1F3FE",
    "pale_blue_fg": "#1F6C9F",
    "pale_green_bg": "#EDF3EC",
    "pale_green_fg": "#346538",
    "pale_red_bg": "#FDEBEC",
    "pale_red_fg": "#9F2F2D",
}

FONT_EYEBROW = ("Segoe UI", 9)
FONT_TITLE = ("Segoe UI", 20, "bold")
FONT_BODY = ("Segoe UI", 11)
FONT_LABEL = ("Segoe UI", 10)
FONT_LIST = ("Segoe UI", 11)
FONT_BTN = ("Segoe UI", 11)
FONT_META = ("Consolas", 11)

DISCLAIMER_EN = (
    "This result is a visual-similarity assistive hint only; "
    "it is not legal advice or a determination of infringement."
)


class SettingsWindow:
    def __init__(
        self,
        *,
        get_config: Callable[[], dict[str, Any]],
        save_config: Callable[[dict[str, Any]], None],
        on_start: Callable[[], None],
        on_stop: Callable[[], None],
        get_status: Callable[[], str],
        is_running: Callable[[], bool],
    ):
        self.get_config = get_config
        self.save_config = save_config
        self.on_start = on_start
        self.on_stop = on_stop
        self.get_status = get_status
        self.is_running = is_running
        self._root: tk.Toplevel | tk.Tk | None = None
        self._windows: list[dict[str, Any]] = []
        self._status_var: tk.StringVar | None = None
        self._listbox: tk.Listbox | None = None
        self._interval: tk.IntVar | None = None
        self._mode: tk.StringVar | None = None
        self._levels: tk.StringVar | None = None
        self._badge: tk.Label | None = None

    def minimize(self) -> None:
        if self._root is None:
            return
        try:
            self._root.withdraw()
        except tk.TclError:
            pass

    def open(self, master: tk.Misc | None = None) -> None:
        if self._root is not None:
            try:
                self._root.deiconify()
                self._root.lift()
                self._root.focus_force()
                return
            except tk.TclError:
                self._root = None

        if master is None:
            root: tk.Misc = tk.Tk()
        else:
            root = tk.Toplevel(master)
        self._root = root  # type: ignore[assignment]
        root.title("Creation Monitor")
        root.geometry("480x520")
        root.minsize(440, 480)
        root.configure(bg=C["canvas"])
        root.resizable(True, True)

        cfg = self.get_config()
        self._status_var = tk.StringVar(value=self.get_status())
        self._interval = tk.IntVar(value=int(cfg.get("interval_sec", 60)))
        levels = cfg.get("alert_levels") or ["medium", "high"]
        self._levels = tk.StringVar(
            value="high" if levels == ["high"] else "medium_high"
        )
        self._mode = tk.StringVar(value=str(cfg.get("upload_mode") or "original"))

        footer = tk.Frame(root, bg=C["surface"], highlightbackground=C["border"], highlightthickness=1)
        footer.pack(side="bottom", fill="x")
        footer_inner = tk.Frame(footer, bg=C["surface"], padx=20, pady=14)
        footer_inner.pack(fill="x")

        self._btn(footer_inner, "Start monitoring", self._start, primary=True).pack(side="left")
        self._btn(footer_inner, "Stop", self._stop).pack(side="left", padx=(8, 0))
        self._btn(footer_inner, "Save", self._save_only, ghost=True).pack(side="right")

        header = tk.Frame(root, bg=C["canvas"], padx=24, pady=18)
        header.pack(side="top", fill="x")
        tk.Label(
            header,
            text="ANIME COMPLIANCE",
            font=FONT_EYEBROW,
            fg=C["muted"],
            bg=C["canvas"],
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            header,
            text="Creation Monitor",
            font=FONT_TITLE,
            fg=C["text"],
            bg=C["canvas"],
            anchor="w",
        ).pack(fill="x", pady=(2, 0))
        tk.Label(
            header,
            text="Pick a window and interval. Alerts only for medium/high risk. Assistive hints, not legal findings.",
            font=FONT_BODY,
            fg=C["muted"],
            bg=C["canvas"],
            anchor="w",
            wraplength=420,
            justify="left",
        ).pack(fill="x", pady=(6, 0))

        middle = tk.Frame(root, bg=C["canvas"])
        middle.pack(side="top", fill="both", expand=True)

        canvas = tk.Canvas(middle, bg=C["canvas"], highlightthickness=0, bd=0)
        scrollbar = tk.Scrollbar(middle, orient="vertical", command=canvas.yview)
        scroll_body = tk.Frame(canvas, bg=C["canvas"])

        scroll_body.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas_window = canvas.create_window((0, 0), window=scroll_body, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        def _sync_width(event):
            canvas.itemconfigure(canvas_window, width=event.width)

        canvas.bind("<Configure>", _sync_width)

        def _wheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            return "break"

        def _bind_wheel(_event=None):
            canvas.bind_all("<MouseWheel>", _wheel)

        def _unbind_wheel(_event=None):
            canvas.unbind_all("<MouseWheel>")

        canvas.bind("<Enter>", _bind_wheel)
        canvas.bind("<Leave>", _unbind_wheel)
        scroll_body.bind("<Enter>", _bind_wheel)
        scroll_body.bind("<Leave>", _unbind_wheel)

        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        pad = tk.Frame(scroll_body, bg=C["canvas"], padx=24, pady=4)
        pad.pack(fill="both", expand=True)

        self._label(pad, "Target window")
        card = self._card(pad)
        card.pack(fill="x", pady=(0, 14))
        tools = tk.Frame(card, bg=C["surface"])
        tools.pack(fill="x", padx=14, pady=(12, 4))
        tk.Label(
            tools,
            text="Select the app window you are drawing in",
            font=FONT_LABEL,
            fg=C["muted"],
            bg=C["surface"],
        ).pack(side="left")
        self._btn(tools, "Refresh", self._refresh_windows, ghost=True).pack(side="right")

        list_wrap = tk.Frame(card, bg=C["surface"])
        list_wrap.pack(fill="x", padx=10, pady=(0, 12))
        self._listbox = tk.Listbox(
            list_wrap,
            height=5,
            font=FONT_LIST,
            bg=C["surface"],
            fg=C["text"],
            selectbackground=C["select_bg"],
            selectforeground=C["text"],
            activestyle="none",
            highlightthickness=1,
            highlightbackground=C["border"],
            highlightcolor=C["border"],
            borderwidth=0,
            relief="flat",
            exportselection=False,
        )
        self._listbox.pack(fill="x")
        self._listbox.bind(
            "<MouseWheel>",
            lambda e: (self._listbox.yview_scroll(int(-1 * (e.delta / 120)), "units"), "break")[1],
        )

        self._label(pad, "Capture interval (seconds)")
        int_card = self._card(pad)
        int_card.pack(fill="x", pady=(0, 14))
        row = tk.Frame(int_card, bg=C["surface"], padx=14, pady=12)
        row.pack(fill="x")
        tk.Label(
            row,
            text="Min 30 · recommended ≥60",
            font=FONT_BODY,
            fg=C["text"],
            bg=C["surface"],
        ).pack(side="left")
        spin = tk.Spinbox(
            row,
            from_=30,
            to=600,
            textvariable=self._interval,
            width=5,
            font=FONT_META,
            bg=C["surface"],
            fg=C["text"],
            buttonbackground=C["canvas"],
            relief="solid",
            bd=1,
            highlightthickness=0,
            insertbackground=C["text"],
        )
        spin.pack(side="right")

        opts = tk.Frame(pad, bg=C["canvas"])
        opts.pack(fill="x", pady=(0, 14))
        left = self._card(opts)
        left.pack(side="left", fill="both", expand=True, padx=(0, 6))
        right = self._card(opts)
        right.pack(side="left", fill="both", expand=True, padx=(6, 0))

        tk.Label(
            left, text="Alert level", font=FONT_LABEL, fg=C["muted"], bg=C["surface"], anchor="w"
        ).pack(fill="x", padx=12, pady=(10, 4))
        self._radio(left, "Medium + high", self._levels, "medium_high")
        self._radio(left, "High only", self._levels, "high", bottom=10)

        tk.Label(
            right, text="Use case", font=FONT_LABEL, fg=C["muted"], bg=C["surface"], anchor="w"
        ).pack(fill="x", padx=12, pady=(10, 4))
        self._radio(right, "Original design", self._mode, "original")
        self._radio(right, "Fanart reference", self._mode, "doujin", bottom=10)

        status = self._card(pad)
        status.pack(fill="x", pady=(0, 12))
        st_inner = tk.Frame(status, bg=C["surface"], padx=12, pady=10)
        st_inner.pack(fill="x")
        self._badge = tk.Label(
            st_inner,
            text="Idle",
            font=("Segoe UI", 9),
            fg=C["pale_blue_fg"],
            bg=C["pale_blue_bg"],
            padx=8,
            pady=2,
        )
        self._badge.pack(side="left", padx=(0, 10))
        tk.Label(
            st_inner,
            textvariable=self._status_var,
            font=FONT_LABEL,
            fg=C["text"],
            bg=C["surface"],
            anchor="w",
            wraplength=320,
            justify="left",
        ).pack(side="left", fill="x", expand=True)

        tk.Label(
            pad,
            text=DISCLAIMER_EN,
            font=FONT_LABEL,
            fg=C["muted"],
            bg=C["canvas"],
            anchor="w",
            wraplength=400,
            justify="left",
        ).pack(fill="x", pady=(0, 16))

        self._refresh_windows()
        self._select_saved(cfg)

        def _tick():
            if self._status_var is None or self._root is None:
                return
            try:
                text = self.get_status()
                self._status_var.set(text)
                running = self.is_running()
                low = text.lower()
                if self._badge is not None:
                    if "error" in low or "fail" in low:
                        self._badge.configure(
                            text="Error", fg=C["pale_red_fg"], bg=C["pale_red_bg"]
                        )
                    elif running or "infer" in low or "captur" in low or "monitor" in low:
                        self._badge.configure(
                            text="Monitoring", fg=C["pale_green_fg"], bg=C["pale_green_bg"]
                        )
                    else:
                        self._badge.configure(
                            text="Idle", fg=C["pale_blue_fg"], bg=C["pale_blue_bg"]
                        )
                self._root.after(800, _tick)
            except tk.TclError:
                pass

        root.after(400, _tick)

    def _label(self, parent: tk.Misc, text: str) -> None:
        tk.Label(
            parent,
            text=text,
            font=("Segoe UI", 11),
            fg=C["text"],
            bg=C["canvas"],
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

    def _card(self, parent: tk.Misc) -> tk.Frame:
        return tk.Frame(
            parent,
            bg=C["surface"],
            highlightbackground=C["border"],
            highlightthickness=1,
        )

    def _radio(
        self,
        parent: tk.Misc,
        text: str,
        var: tk.StringVar,
        value: str,
        bottom: int = 2,
    ) -> None:
        tk.Radiobutton(
            parent,
            text=text,
            variable=var,
            value=value,
            font=FONT_BODY,
            fg=C["text"],
            bg=C["surface"],
            activebackground=C["surface"],
            activeforeground=C["text"],
            selectcolor=C["surface"],
            highlightthickness=0,
            anchor="w",
            padx=12,
            pady=1,
            cursor="hand2",
        ).pack(fill="x", pady=(0, bottom))

    def _btn(
        self,
        parent: tk.Misc,
        text: str,
        cmd: Callable[[], None],
        *,
        primary: bool = False,
        ghost: bool = False,
    ) -> tk.Button:
        if primary:
            return tk.Button(
                parent,
                text=text,
                command=cmd,
                font=FONT_BTN,
                fg=C["cta_fg"],
                bg=C["cta"],
                activeforeground=C["cta_fg"],
                activebackground=C["cta_hover"],
                relief="flat",
                borderwidth=0,
                padx=18,
                pady=8,
                cursor="hand2",
            )
        if ghost:
            try:
                bg = parent.cget("bg")
            except tk.TclError:
                bg = C["surface"]
            return tk.Button(
                parent,
                text=text,
                command=cmd,
                font=FONT_LABEL,
                fg=C["muted"],
                bg=bg,
                activeforeground=C["text"],
                activebackground=C["select_bg"],
                relief="flat",
                borderwidth=0,
                padx=10,
                pady=6,
                cursor="hand2",
            )
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            font=FONT_BTN,
            fg=C["text"],
            bg=C["canvas"],
            activeforeground=C["text"],
            activebackground=C["select_bg"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=C["border"],
            borderwidth=0,
            padx=14,
            pady=7,
            cursor="hand2",
        )

    def _refresh_windows(self) -> None:
        wins = list_windows()
        self._windows = [w.to_dict() for w in wins]
        if self._listbox is None:
            return
        prev = self._listbox.curselection()
        self._listbox.delete(0, tk.END)
        for w in self._windows:
            title = str(w["title"])
            if len(title) > 48:
                title = title[:46] + "…"
            mark = "" if w.get("visible") else "  (hidden)"
            self._listbox.insert(tk.END, f" {title}{mark}")
        if self._windows:
            idx = prev[0] if prev else 0
            idx = min(idx, len(self._windows) - 1)
            self._listbox.selection_clear(0, tk.END)
            self._listbox.selection_set(idx)
            self._listbox.see(idx)

    def _select_saved(self, cfg: dict[str, Any]) -> None:
        if self._listbox is None:
            return
        hwnd = int(cfg.get("window_hwnd") or 0)
        substr = str(cfg.get("window_title_substr") or "")
        for i, w in enumerate(self._windows):
            if hwnd and w["hwnd"] == hwnd:
                self._listbox.selection_clear(0, tk.END)
                self._listbox.selection_set(i)
                self._listbox.see(i)
                return
            if substr and substr.lower() in str(w["title"]).lower():
                self._listbox.selection_clear(0, tk.END)
                self._listbox.selection_set(i)
                self._listbox.see(i)
                return

    def _collect(self) -> dict[str, Any] | None:
        cfg = dict(self.get_config())
        if self._listbox is None or self._interval is None:
            return None
        sel = self._listbox.curselection()
        if not sel or sel[0] >= len(self._windows):
            messagebox.showwarning("Settings", "Please select a target window.")
            return None
        w = self._windows[sel[0]]
        interval = int(self._interval.get())
        if interval < 30:
            messagebox.showwarning("Settings", "Interval must be at least 30 seconds.")
            return None
        cfg["window_hwnd"] = int(w["hwnd"])
        cfg["window_title_substr"] = str(w["title"])
        cfg["interval_sec"] = interval
        cfg["upload_mode"] = self._mode.get() if self._mode else "original"
        if self._levels and self._levels.get() == "high":
            cfg["alert_levels"] = ["high"]
        else:
            cfg["alert_levels"] = ["medium", "high"]
        return cfg

    def _save_only(self) -> None:
        cfg = self._collect()
        if cfg:
            self.save_config(cfg)
            messagebox.showinfo("Settings", "Saved.")

    def _start(self) -> None:
        cfg = self._collect()
        if not cfg:
            return
        self.save_config(cfg)
        self.on_start()
        self.minimize()

    def _stop(self) -> None:
        self.on_stop()
