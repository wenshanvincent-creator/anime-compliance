from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any


def alert_fingerprint(payload: dict[str, Any]) -> str:
    risk = str(payload.get("risk_level") or "low")
    top = ""
    matches = payload.get("top_matches") or []
    if matches:
        top = str(matches[0].get("character_name") or "")
    primary = ""
    ar = payload.get("artist_report") or {}
    primary = str(ar.get("primary_display_name") or primary)
    regions = sorted(
        {
            str(f.get("region"))
            for f in (payload.get("exceeded_features") or [])
            if f.get("region")
        }
    )
    raw = f"{risk}|{top}|{primary}|{','.join(regions)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class DedupeGate:
    cooldown_sec: int = 600
    _last_fire: dict[str, float] = field(default_factory=dict)
    _muted_until: dict[str, float] = field(default_factory=dict)

    def should_alert(self, fingerprint: str, risk_level: str) -> bool:
        now = time.time()
        muted = self._muted_until.get(fingerprint, 0.0)
        if now < muted:
            return False
        last = self._last_fire.get(fingerprint, 0.0)
        if now - last < self.cooldown_sec:
            return False
        if risk_level not in {"medium", "high"}:
            return False
        return True

    def mark_fired(self, fingerprint: str) -> None:
        self._last_fire[fingerprint] = time.time()

    def mute(self, fingerprint: str, seconds: int | None = None) -> None:
        sec = int(seconds if seconds is not None else self.cooldown_sec)
        self._muted_until[fingerprint] = time.time() + sec
