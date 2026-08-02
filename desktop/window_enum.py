from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import win32con
import win32gui


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    right: int
    bottom: int
    visible: bool

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hwnd": self.hwnd,
            "title": self.title,
            "left": self.left,
            "top": self.top,
            "right": self.right,
            "bottom": self.bottom,
            "width": self.width,
            "height": self.height,
            "visible": self.visible,
        }


def _is_real_window(hwnd: int) -> bool:
    if not win32gui.IsWindow(hwnd):
        return False
    if not win32gui.IsWindowVisible(hwnd):
        return False
    if win32gui.GetParent(hwnd):
        return False
    title = win32gui.GetWindowText(hwnd).strip()
    if not title:
        return False
    # 工具窗口 / 不可见样式
    ex = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
    if ex & win32con.WS_EX_TOOLWINDOW:
        return False
    return True


def list_windows() -> list[WindowInfo]:
    results: list[WindowInfo] = []

    def _enum(hwnd: int, _):
        if not _is_real_window(hwnd):
            return
        title = win32gui.GetWindowText(hwnd).strip()
        try:
            left, top, right, bottom = win32gui.GetClientRect(hwnd)
            # ClientRect 是相对坐标；转屏幕
            pt = win32gui.ClientToScreen(hwnd, (0, 0))
            left, top = int(pt[0]), int(pt[1])
            right = left + int(right)
            bottom = top + int(bottom)
        except Exception:
            try:
                left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            except Exception:
                return
        if (right - left) < 80 or (bottom - top) < 80:
            return
        visible = bool(win32gui.IsWindowVisible(hwnd)) and not win32gui.IsIconic(hwnd)
        results.append(
            WindowInfo(
                hwnd=int(hwnd),
                title=title,
                left=left,
                top=top,
                right=right,
                bottom=bottom,
                visible=visible,
            )
        )

    win32gui.EnumWindows(_enum, None)
    results.sort(key=lambda w: w.title.lower())
    return results


def find_window(
    *,
    hwnd: int | None = None,
    title_substr: str | None = None,
) -> WindowInfo | None:
    windows = list_windows()
    if hwnd:
        for w in windows:
            if w.hwnd == int(hwnd):
                return w
        # HWND 仍在但可能被过滤：直接读一次
        try:
            if win32gui.IsWindow(hwnd):
                title = win32gui.GetWindowText(hwnd).strip()
                pt = win32gui.ClientToScreen(hwnd, (0, 0))
                _, _, cw, ch = win32gui.GetClientRect(hwnd)
                left, top = int(pt[0]), int(pt[1])
                return WindowInfo(
                    hwnd=int(hwnd),
                    title=title or "(Untitled)",
                    left=left,
                    top=top,
                    right=left + int(cw),
                    bottom=top + int(ch),
                    visible=bool(win32gui.IsWindowVisible(hwnd))
                    and not win32gui.IsIconic(hwnd),
                )
        except Exception:
            return None
    if title_substr:
        key = title_substr.strip().lower()
        if not key:
            return None
        for w in windows:
            if key in w.title.lower():
                return w
    return None


def refresh_window_info(hwnd: int) -> WindowInfo | None:
    return find_window(hwnd=hwnd)
