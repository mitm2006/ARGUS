"""Temporal smoothing, hysteresis, and per-camera cooldown state machine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class AlertDecision:
    triggered: bool
    violent_prob: float
    ema_prob: float
    subclass: Literal["normal", "violence", "weaponized"]
    confidence: float


class CameraAlertTracker:
    """Tracks per-camera EMA violence probability, k-consecutive trigger, and cooldown."""

    def __init__(
        self,
        threshold: float = 0.75,
        ema_alpha: float = 0.6,
        confirm_windows: int = 2,
        cooldown_seconds: float = 10.0,
    ) -> None:
        self.threshold = threshold
        self.ema_alpha = ema_alpha
        self.confirm_windows = confirm_windows
        self.cooldown_seconds = cooldown_seconds

        self._ema: float | None = None
        self._streak: int = 0
        self._last_alert_ts: float = -1e9

    def update(self, probs_3class: tuple[float, float, float], timestamp_sec: float) -> AlertDecision:
        p_norm, p_viol, p_weap = probs_3class
        p_violent = float(p_viol + p_weap)

        if self._ema is None:
            self._ema = p_violent
        else:
            self._ema = self.ema_alpha * p_violent + (1.0 - self.ema_alpha) * self._ema

        if self._ema >= self.threshold:
            self._streak += 1
        else:
            self._streak = 0

        in_cooldown = (timestamp_sec - self._last_alert_ts) < self.cooldown_seconds
        triggered = False
        if self._streak >= self.confirm_windows and not in_cooldown:
            triggered = True
            self._last_alert_ts = timestamp_sec

        if p_violent < 0.5:
            subclass: Literal["normal", "violence", "weaponized"] = "normal"
            conf = float(p_norm)
        elif p_weap >= p_viol:
            subclass = "weaponized"
            conf = float(p_violent)
        else:
            subclass = "violence"
            conf = float(p_violent)

        return AlertDecision(
            triggered=triggered,
            violent_prob=p_violent,
            ema_prob=float(self._ema),
            subclass=subclass,
            confidence=conf,
        )

