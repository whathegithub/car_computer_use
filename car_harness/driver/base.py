"""Base abstractions for Android Automotive device drivers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ScreenSize:
    width: int
    height: int


@dataclass
class ActionResult:
    ok: bool
    action: str
    detail: str = ""
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class DeviceDriver(Protocol):
    """Minimal controllable loop interface for an Android/AAOS head unit."""

    def screen_size(self) -> ScreenSize:
        ...

    def screencap(self) -> bytes:
        """Return PNG bytes of the current head-unit display."""
        ...

    def dump_ui_xml(self) -> str:
        """Return raw Android uiautomator hierarchy XML."""
        ...

    def tap(self, x: int, y: int) -> ActionResult:
        ...

    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300
    ) -> ActionResult:
        ...

    def input_text(self, text: str) -> ActionResult:
        ...

    def keyevent(self, key: str | int) -> ActionResult:
        ...
