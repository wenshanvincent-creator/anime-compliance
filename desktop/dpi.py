from __future__ import annotations

import ctypes
import sys


def enable_dpi_awareness() -> None:
    """减轻 Windows 下 Tk 文字发糊；必须在创建 Tk 之前调用。"""
    if sys.platform != "win32":
        return
    try:
        # 2 = PROCESS_PER_MONITOR_DPI_AWARE_V2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass
