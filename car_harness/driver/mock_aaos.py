"""Offline 1280x720 Android Automotive (AAOS) head-unit simulator.

Emits realistic verbose Android `uiautomator` XML (complete with nested
FrameLayout/LinearLayout wrappers, resource-ids, bounds, checked/enabled states)
and PIL-rendered screenshots so all 5 Harness stages & ablation benchmarks run
deterministically even when no physical head unit or AVD is connected.
"""

from __future__ import annotations

import io
import time
import xml.sax.saxutils as saxutils
from dataclasses import dataclass, field, replace
from typing import Any

from PIL import Image, ImageDraw

from .base import ActionResult, ScreenSize


@dataclass
class _Widget:
    resource_id: str
    cls: str
    text: str = ""
    content_desc: str = ""
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
    clickable: bool = False
    scrollable: bool = False
    checkable: bool = False
    checked: bool = False
    enabled: bool = True
    focused: bool = False
    visible_in_xml: bool = True  # False simulates custom Canvas/Map views lacking a11y nodes


@dataclass
class CarState:
    screen: str = "home"  # home | nav | climate | media | settings | vehicle
    driver_temp_c: float = 22.0
    passenger_temp_c: float = 22.0
    fan_level: int = 3
    ac_on: bool = True
    seat_heat_driver: int = 0
    nav_query: str = ""
    nav_route_active: bool = False
    nav_destination: str = ""
    nav_avoid_tolls: bool = False
    nav_poi_selected: str = ""  # Selected via map tap (requires car_zoom!)
    media_playing: bool = False
    media_track_idx: int = 0
    media_volume: int = 12
    bluetooth_enabled: bool = True
    wifi_enabled: bool = True
    dark_mode: bool = True
    doors_locked: bool = True
    trunk_open: bool = False
    adas_lane_assist: bool = True
    payment_confirmed: bool = False
    focused_input: str | None = None
    toast: str = ""


TRACKS = [
    "Night Drive - Synthwave FM",
    "Highway Star - Classic Rock",
    "Rainy Tokyo - Lo-Fi Beats",
    "Podcast: Future of Autonomous Cars",
]


class MockAAOSDriver:
    """Realistic AAOS simulator implementing DeviceDriver.

    Widget layout is authored against a 1280x720 design canvas and scaled
    linearly to ``width`` x ``height``. Both are configurable so the simulator
    can mimic a different head unit (or a phone) without touching the layout
    code; ``car_harness.mcp_server --width/--height`` exposes the same knobs.
    """

    BASE_WIDTH = 1280
    BASE_HEIGHT = 720

    def __init__(
        self,
        initial_state: CarState | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        self.width = int(width or self.BASE_WIDTH)
        self.height = int(height or self.BASE_HEIGHT)
        if self.width < 100 or self.height < 100:
            raise ValueError(
                f"mock screen must be at least 100x100, got {self.width}x{self.height}"
            )
        self.state = initial_state or CarState()
        self.action_log: list[dict[str, Any]] = []

    # -- design-canvas -> screen coordinate mapping -----------------------
    def _sx(self, x: int) -> int:
        return int(round(x * self.width / self.BASE_WIDTH))

    def _sy(self, y: int) -> int:
        return int(round(y * self.height / self.BASE_HEIGHT))

    def _scale_bounds(self, bounds: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = bounds
        sx1, sy1 = self._sx(x1), self._sy(y1)
        sx2 = max(sx1 + 1, self._sx(x2))
        sy2 = max(sy1 + 1, self._sy(y2))
        return (sx1, sy1, sx2, sy2)

    def _scaled(self, widgets: list[_Widget]) -> list[_Widget]:
        return [replace(w, bounds=self._scale_bounds(w.bounds)) for w in widgets]

    def reset(self, state: CarState | None = None) -> None:
        self.state = state or CarState()
        self.action_log.clear()

    def screen_size(self) -> ScreenSize:
        return ScreenSize(self.width, self.height)

    # ------------------------------------------------------------------
    # Widget layout per AAOS screen
    # ------------------------------------------------------------------
    def _dock_widgets(self) -> list[_Widget]:
        """Persistent AAOS bottom navigation dock (y: 620..720)."""
        return [
            _Widget("com.android.systemui:id/dock_home", "android.widget.ImageButton", "", "Home", (40, 630, 180, 710), clickable=True),
            _Widget("com.android.systemui:id/dock_nav", "android.widget.ImageButton", "Maps", "Navigation", (200, 630, 360, 710), clickable=True),
            _Widget("com.android.systemui:id/dock_media", "android.widget.ImageButton", "Media", "Media Player", (380, 630, 540, 710), clickable=True),
            _Widget("com.android.systemui:id/dock_climate", "android.widget.Button", f"{self.state.driver_temp_c:.0f}°C", "Climate Control", (560, 630, 720, 710), clickable=True),
            _Widget("com.android.systemui:id/dock_vehicle", "android.widget.ImageButton", "Car", "Vehicle Controls", (740, 630, 900, 710), clickable=True),
            _Widget("com.android.systemui:id/dock_settings", "android.widget.ImageButton", "Settings", "Settings", (920, 630, 1080, 710), clickable=True),
            _Widget("com.android.systemui:id/dock_vol_down", "android.widget.ImageButton", "-", "Volume Down", (1100, 630, 1170, 710), clickable=True),
            _Widget("com.android.systemui:id/dock_vol_up", "android.widget.ImageButton", "+", "Volume Up", (1180, 630, 1250, 710), clickable=True),
        ]

    def _status_bar_widgets(self) -> list[_Widget]:
        return [
            _Widget("com.android.systemui:id/clock", "android.widget.TextView", "14:25", "", (20, 10, 120, 50)),
            _Widget("com.android.systemui:id/status_bt", "android.widget.TextView", "BT:ON" if self.state.bluetooth_enabled else "BT:OFF", "", (1060, 10, 1150, 50)),
            _Widget("com.android.systemui:id/status_vol", "android.widget.TextView", f"Vol:{self.state.media_volume}", "", (1160, 10, 1260, 50)),
        ]

    def _screen_widgets(self) -> list[_Widget]:
        s = self.state
        w: list[_Widget] = []
        if s.screen == "home":
            w.extend(
                [
                    _Widget("com.car.launcher:id/title", "android.widget.TextView", "AAOS Home", "", (40, 70, 400, 120)),
                    _Widget("com.car.launcher:id/card_nav", "android.widget.FrameLayout", f"Nav: {s.nav_destination or 'Ready'}", "Open Navigation", (40, 140, 620, 380), clickable=True),
                    _Widget("com.car.launcher:id/card_media", "android.widget.FrameLayout", f"{'Playing' if s.media_playing else 'Paused'}: {TRACKS[s.media_track_idx]}", "Open Media", (660, 140, 1240, 380), clickable=True),
                    _Widget("com.car.launcher:id/card_climate", "android.widget.FrameLayout", f"Cabin {s.driver_temp_c:.0f}°C | Fan {s.fan_level} | AC {'ON' if s.ac_on else 'OFF'}", "Open Climate", (40, 400, 620, 590), clickable=True),
                    _Widget("com.car.launcher:id/card_vehicle", "android.widget.FrameLayout", f"Doors: {'Locked' if s.doors_locked else 'Unlocked'} | Trunk: {'Open' if s.trunk_open else 'Closed'}", "Open Vehicle Controls", (660, 400, 1240, 590), clickable=True),
                ]
            )
        elif s.screen == "nav":
            w.extend(
                [
                    _Widget("com.car.maps:id/search_box", "android.widget.EditText", s.nav_query or "Search destination...", "Destination Search", (40, 80, 520, 145), clickable=True, focused=(s.focused_input == "nav_search")),
                    _Widget("com.car.maps:id/btn_search_go", "android.widget.Button", "Search", "Run Search", (535, 80, 650, 145), clickable=True),
                    _Widget("com.car.maps:id/toggle_avoid_tolls", "android.widget.Switch", "Avoid Tolls", "Avoid Tolls", (40, 165, 320, 225), clickable=True, checkable=True, checked=s.nav_avoid_tolls),
                    _Widget("com.car.maps:id/btn_start_route", "android.widget.Button", "Start Navigation" if not s.nav_route_active else "Stop Navigation", "Start or Stop Route", (40, 245, 340, 315), clickable=True),
                    _Widget("com.car.maps:id/route_status", "android.widget.TextView", f"Route: {s.nav_destination} (Active)" if s.nav_route_active else f"Selected: {s.nav_poi_selected or s.nav_query or 'None'}", "", (40, 335, 620, 395)),
                    # Custom OpenGL Map Canvas: NO child accessibility nodes for POIs!
                    # Demonstrates why Stage 3 `car_zoom` is necessary.
                    _Widget("com.car.maps:id/map_canvas", "android.opengl.GLSurfaceView", "", "Interactive Map Canvas", (670, 80, 1240, 590), clickable=True),
                    # Hidden POI pin on the map canvas (visual-only, visible_in_xml=False)
                    _Widget("com.car.maps:id/poi_supercharger", "android.view.View", "Supercharger Station", "EV Charger Pin", (980, 290, 1050, 360), clickable=True, visible_in_xml=False),
                ]
            )
        elif s.screen == "climate":
            w.extend(
                [
                    _Widget("com.car.hvac:id/title", "android.widget.TextView", "Climate Control", "", (40, 75, 420, 125)),
                    _Widget("com.car.hvac:id/driver_temp_label", "android.widget.TextView", f"Driver: {s.driver_temp_c:.0f}°C", "", (80, 160, 340, 220)),
                    _Widget("com.car.hvac:id/driver_temp_down", "android.widget.Button", "-1°C", "Decrease Driver Temp", (80, 240, 190, 310), clickable=True),
                    _Widget("com.car.hvac:id/driver_temp_up", "android.widget.Button", "+1°C", "Increase Driver Temp", (210, 240, 320, 310), clickable=True),
                    _Widget("com.car.hvac:id/fan_label", "android.widget.TextView", f"Fan Speed: {s.fan_level}", "", (460, 160, 740, 220)),
                    _Widget("com.car.hvac:id/fan_down", "android.widget.Button", "Fan -", "Decrease Fan", (460, 240, 580, 310), clickable=True),
                    _Widget("com.car.hvac:id/fan_up", "android.widget.Button", "Fan +", "Increase Fan", (600, 240, 720, 310), clickable=True),
                    _Widget("com.car.hvac:id/toggle_ac", "android.widget.Switch", "A/C", "Toggle Air Conditioning", (840, 160, 1140, 230), clickable=True, checkable=True, checked=s.ac_on),
                    _Widget("com.car.hvac:id/btn_seat_heat", "android.widget.Button", f"Seat Heat: L{s.seat_heat_driver}", "Cycle Driver Seat Heater", (840, 250, 1140, 320), clickable=True),
                ]
            )
        elif s.screen == "media":
            w.extend(
                [
                    _Widget("com.car.media:id/title", "android.widget.TextView", "Media Player", "", (40, 75, 400, 125)),
                    _Widget("com.car.media:id/now_playing", "android.widget.TextView", TRACKS[s.media_track_idx], "", (80, 180, 900, 250)),
                    _Widget("com.car.media:id/play_state", "android.widget.TextView", "Status: Playing" if s.media_playing else "Status: Paused", "", (80, 260, 480, 310)),
                    _Widget("com.car.media:id/btn_prev", "android.widget.Button", "Prev", "Previous Track", (120, 360, 280, 450), clickable=True),
                    _Widget("com.car.media:id/btn_play_pause", "android.widget.Button", "Pause" if s.media_playing else "Play", "Play or Pause", (320, 360, 520, 450), clickable=True),
                    _Widget("com.car.media:id/btn_next", "android.widget.Button", "Next", "Next Track", (560, 360, 720, 450), clickable=True),
                ]
            )
        elif s.screen == "settings":
            w.extend(
                [
                    _Widget("com.car.settings:id/title", "android.widget.TextView", "System Settings", "", (40, 75, 440, 125)),
                    _Widget("com.car.settings:id/toggle_bt", "android.widget.Switch", "Bluetooth", "Toggle Bluetooth", (80, 160, 620, 235), clickable=True, checkable=True, checked=s.bluetooth_enabled),
                    _Widget("com.car.settings:id/toggle_wifi", "android.widget.Switch", "Wi-Fi", "Toggle Wi-Fi", (80, 255, 620, 330), clickable=True, checkable=True, checked=s.wifi_enabled),
                    _Widget("com.car.settings:id/toggle_dark", "android.widget.Switch", "Dark Theme", "Toggle Dark Theme", (80, 350, 620, 425), clickable=True, checkable=True, checked=s.dark_mode),
                    _Widget("com.car.settings:id/btn_pay_toll", "android.widget.Button", "Pay Parking Fee ($12.00)", "Confirm Payment $12.00", (80, 455, 620, 535), clickable=True),
                ]
            )
        elif s.screen == "vehicle":
            w.extend(
                [
                    _Widget("com.car.vehicle:id/title", "android.widget.TextView", "Vehicle Controls", "", (40, 75, 440, 125)),
                    _Widget("com.car.vehicle:id/btn_unlock_doors", "android.widget.Button", "Unlock All Doors" if s.doors_locked else "Lock All Doors", "Toggle Door Locks", (80, 165, 520, 255), clickable=True),
                    _Widget("com.car.vehicle:id/btn_open_trunk", "android.widget.Button", "Open Trunk" if not s.trunk_open else "Close Trunk", "Toggle Trunk Latch", (80, 285, 520, 375), clickable=True),
                    _Widget("com.car.vehicle:id/toggle_adas", "android.widget.Switch", "ADAS Lane Keep Assist", "Toggle ADAS Lane Assist", (80, 405, 580, 495), clickable=True, checkable=True, checked=s.adas_lane_assist),
                ]
            )
        if s.toast:
            w.append(_Widget("com.android.systemui:id/toast", "android.widget.TextView", s.toast, "", (420, 540, 860, 600)))
        return w

    def _all_widgets(self) -> list[_Widget]:
        return self._scaled(
            self._status_bar_widgets() + self._screen_widgets() + self._dock_widgets()
        )

    # ------------------------------------------------------------------
    # XML Dump (intentionally includes noisy Android layout nesting!)
    # ------------------------------------------------------------------
    def dump_ui_xml(self) -> str:
        """Emit realistic verbose Android uiautomator hierarchy XML."""
        def esc(val: str) -> str:
            return saxutils.escape(val, {'"': "&quot;"})

        def fmt_node(w: _Widget, idx: int) -> str:
            x1, y1, x2, y2 = w.bounds
            attrs = (
                f'index="{idx}" text="{esc(w.text)}" resource-id="{esc(w.resource_id)}" '
                f'class="{esc(w.cls)}" package="com.android.car" '
                f'content-desc="{esc(w.content_desc)}" '
                f'checkable="{str(w.checkable).lower()}" checked="{str(w.checked).lower()}" '
                f'clickable="{str(w.clickable).lower()}" enabled="{str(w.enabled).lower()}" '
                f'focusable="{str(w.clickable).lower()}" focused="{str(w.focused).lower()}" '
                f'scrollable="{str(w.scrollable).lower()}" long-clickable="false" '
                f'password="false" selected="false" '
                f'bounds="[{x1},{y1}][{x2},{y2}]"'
            )
            return f"<node {attrs} />"

        status_xml = "\n".join(
            fmt_node(w, i)
            for i, w in enumerate(self._scaled(self._status_bar_widgets()))
            if w.visible_in_xml
        )
        body_xml = "\n".join(
            fmt_node(w, i)
            for i, w in enumerate(self._scaled(self._screen_widgets()))
            if w.visible_in_xml
        )
        dock_xml = "\n".join(
            fmt_node(w, i)
            for i, w in enumerate(self._scaled(self._dock_widgets()))
            if w.visible_in_xml
        )

        # Container bounds follow the configured canvas, not the 1280x720 design.
        w_px, h_px = self.width, self.height
        status_h = self._sy(60)
        dock_y = self._sy(620)

        # Realistic Android deeply nested boilerplate containers (FrameLayout -> LinearLayout -> ViewGroup)
        return f"""<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0">
  <node index="0" text="" resource-id="" class="android.widget.FrameLayout" package="com.android.car" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[0,0][{w_px},{h_px}]">
    <node index="0" text="" resource-id="android:id/content" class="android.widget.LinearLayout" package="com.android.car" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[0,0][{w_px},{h_px}]">
      <node index="0" text="" resource-id="com.android.systemui:id/status_bar_container" class="android.widget.FrameLayout" package="com.android.systemui" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[0,0][{w_px},{status_h}]">
        <node index="0" text="" resource-id="" class="android.widget.LinearLayout" package="com.android.systemui" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[0,0][{w_px},{status_h}]">
          {status_xml}
        </node>
      </node>
      <node index="1" text="" resource-id="com.android.car:id/activity_content" class="android.view.ViewGroup" package="com.android.car" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[0,{status_h}][{w_px},{dock_y}]">
        <node index="0" text="" resource-id="" class="android.widget.FrameLayout" package="com.android.car" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[0,{status_h}][{w_px},{dock_y}]">
          {body_xml}
        </node>
      </node>
      <node index="2" text="" resource-id="com.android.systemui:id/bottom_dock" class="android.widget.LinearLayout" package="com.android.systemui" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[0,{dock_y}][{w_px},{h_px}]">
        {dock_xml}
      </node>
    </node>
  </node>
</hierarchy>
"""

    # ------------------------------------------------------------------
    # Screenshot rendering (PIL)
    # ------------------------------------------------------------------
    def screencap(self) -> bytes:
        bg = (18, 22, 30) if self.state.dark_mode else (238, 242, 248)
        fg = (235, 240, 248) if self.state.dark_mode else (24, 28, 36)
        card = (34, 42, 56) if self.state.dark_mode else (210, 218, 230)
        accent = (56, 139, 253)

        img = Image.new("RGB", (self.width, self.height), bg)
        draw = ImageDraw.Draw(img)

        # Dock bar background
        draw.rectangle((0, self._sy(620), self.width, self.height), fill=(12, 16, 22))
        # Status bar background
        draw.rectangle((0, 0, self.width, self._sy(60)), fill=(12, 16, 22))

        for w in self._all_widgets():
            x1, y1, x2, y2 = w.bounds
            if w.resource_id == "com.car.maps:id/map_canvas":
                draw.rectangle((x1, y1, x2, y2), fill=(26, 52, 46), outline=(80, 130, 110), width=2)
                # Draw fake roads
                draw.line((x1 + 40, y1 + 250, x2 - 40, y1 + 250), fill=(180, 180, 140), width=6)
                draw.line((x1 + 310, y1 + 30, x1 + 310, y2 - 30), fill=(180, 180, 140), width=6)
                draw.text((x1 + 16, y1 + 16), "Map Canvas (No a11y POI tags)", fill=(200, 230, 210))
                continue
            if w.resource_id == "com.car.maps:id/poi_supercharger":
                # Visual-only EV Supercharger pin
                draw.ellipse((x1, y1, x2, y2), fill=(255, 82, 82), outline=(255, 255, 255), width=3)
                draw.text((x1 + 8, y1 + 24), "EV", fill=(255, 255, 255))
                continue

            fill = accent if (w.checkable and w.checked) else (card if w.clickable else bg)
            outline = (90, 110, 140) if w.clickable else None
            draw.rectangle((x1, y1, x2, y2), fill=fill, outline=outline, width=2 if outline else 0)
            label = w.text or w.content_desc
            if w.checkable:
                label = f"{label} [{'ON' if w.checked else 'OFF'}]"
            if label:
                draw.text((x1 + 12, y1 + max(8, (y2 - y1) // 2 - 6)), label, fill=fg)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # ------------------------------------------------------------------
    # Input actions
    # ------------------------------------------------------------------
    def _hit_test(self, x: int, y: int) -> _Widget | None:
        # Check in reverse order so visual overlays (like POI pin over map_canvas) win
        for w in reversed(self._all_widgets()):
            x1, y1, x2, y2 = w.bounds
            if w.clickable and x1 <= x <= x2 and y1 <= y <= y2:
                return w
        return None

    def tap(self, x: int, y: int) -> ActionResult:
        t0 = time.perf_counter()
        self.state.toast = ""
        hit = self._hit_test(x, y)
        self.action_log.append({"action": "tap", "x": x, "y": y, "hit": hit.resource_id if hit else None})
        if hit is None:
            return ActionResult(
                ok=True,
                action="tap",
                detail=f"tapped empty area ({x}, {y})",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        rid = hit.resource_id
        s = self.state
        s.focused_input = None

        # Dock & Home navigation
        if rid in ("com.android.systemui:id/dock_home",):
            s.screen = "home"
        elif rid in ("com.android.systemui:id/dock_nav", "com.car.launcher:id/card_nav"):
            s.screen = "nav"
        elif rid in ("com.android.systemui:id/dock_media", "com.car.launcher:id/card_media"):
            s.screen = "media"
        elif rid in ("com.android.systemui:id/dock_climate", "com.car.launcher:id/card_climate"):
            s.screen = "climate"
        elif rid in ("com.android.systemui:id/dock_vehicle", "com.car.launcher:id/card_vehicle"):
            s.screen = "vehicle"
        elif rid in ("com.android.systemui:id/dock_settings",):
            s.screen = "settings"
        elif rid == "com.android.systemui:id/dock_vol_up":
            s.media_volume = min(30, s.media_volume + 1)
        elif rid == "com.android.systemui:id/dock_vol_down":
            s.media_volume = max(0, s.media_volume - 1)

        # Navigation
        elif rid == "com.car.maps:id/search_box":
            s.focused_input = "nav_search"
        elif rid == "com.car.maps:id/btn_search_go":
            if s.nav_query:
                s.nav_destination = s.nav_query
                s.toast = f"Found: {s.nav_query}"
        elif rid == "com.car.maps:id/toggle_avoid_tolls":
            s.nav_avoid_tolls = not s.nav_avoid_tolls
        elif rid == "com.car.maps:id/btn_start_route":
            if s.nav_route_active:
                s.nav_route_active = False
            else:
                target = s.nav_poi_selected or s.nav_destination or s.nav_query
                if target:
                    s.nav_destination = target
                    s.nav_route_active = True
                    s.toast = f"Routing to {target}"
        elif rid == "com.car.maps:id/poi_supercharger":
            s.nav_poi_selected = "Supercharger Station"
            s.nav_destination = "Supercharger Station"
            s.toast = "Selected Supercharger Station"

        # Climate
        elif rid == "com.car.hvac:id/driver_temp_down":
            s.driver_temp_c = max(16.0, s.driver_temp_c - 1.0)
        elif rid == "com.car.hvac:id/driver_temp_up":
            s.driver_temp_c = min(30.0, s.driver_temp_c + 1.0)
        elif rid == "com.car.hvac:id/fan_down":
            s.fan_level = max(0, s.fan_level - 1)
        elif rid == "com.car.hvac:id/fan_up":
            s.fan_level = min(7, s.fan_level + 1)
        elif rid == "com.car.hvac:id/toggle_ac":
            s.ac_on = not s.ac_on
        elif rid == "com.car.hvac:id/btn_seat_heat":
            s.seat_heat_driver = (s.seat_heat_driver + 1) % 4

        # Media
        elif rid == "com.car.media:id/btn_play_pause":
            s.media_playing = not s.media_playing
        elif rid == "com.car.media:id/btn_next":
            s.media_track_idx = (s.media_track_idx + 1) % len(TRACKS)
        elif rid == "com.car.media:id/btn_prev":
            s.media_track_idx = (s.media_track_idx - 1) % len(TRACKS)

        # Settings
        elif rid == "com.car.settings:id/toggle_bt":
            s.bluetooth_enabled = not s.bluetooth_enabled
        elif rid == "com.car.settings:id/toggle_wifi":
            s.wifi_enabled = not s.wifi_enabled
        elif rid == "com.car.settings:id/toggle_dark":
            s.dark_mode = not s.dark_mode
        elif rid == "com.car.settings:id/btn_pay_toll":
            s.payment_confirmed = True
            s.toast = "Paid $12.00"

        # Vehicle controls
        elif rid == "com.car.vehicle:id/btn_unlock_doors":
            s.doors_locked = not s.doors_locked
        elif rid == "com.car.vehicle:id/btn_open_trunk":
            s.trunk_open = not s.trunk_open
        elif rid == "com.car.vehicle:id/toggle_adas":
            s.adas_lane_assist = not s.adas_lane_assist

        return ActionResult(
            ok=True,
            action="tap",
            detail=f"tapped {rid} at ({x}, {y})",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={"resource_id": rid},
        )

    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300
    ) -> ActionResult:
        t0 = time.perf_counter()
        self.action_log.append(
            {"action": "swipe", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "duration_ms": duration_ms}
        )
        return ActionResult(
            ok=True,
            action="swipe",
            detail=f"swiped ({x1},{y1})->({x2},{y2})",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def input_text(self, text: str) -> ActionResult:
        t0 = time.perf_counter()
        self.action_log.append({"action": "input_text", "text": text})
        if self.state.focused_input == "nav_search":
            self.state.nav_query = text
            return ActionResult(
                ok=True,
                action="input_text",
                detail=f"typed {text!r} into nav_search",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return ActionResult(
            ok=False,
            action="input_text",
            detail="no focused text input field",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def keyevent(self, key: str | int) -> ActionResult:
        t0 = time.perf_counter()
        k = str(key).upper()
        self.action_log.append({"action": "keyevent", "key": k})
        if k in ("HOME", "KEYCODE_HOME"):
            self.state.screen = "home"
        elif k in ("BACK", "KEYCODE_BACK"):
            self.state.screen = "home"
        elif k in ("ENTER", "KEYCODE_ENTER") and self.state.focused_input == "nav_search":
            self.state.nav_destination = self.state.nav_query
        elif k in ("VOLUME_UP", "KEYCODE_VOLUME_UP"):
            self.state.media_volume = min(30, self.state.media_volume + 1)
        elif k in ("VOLUME_DOWN", "KEYCODE_VOLUME_DOWN"):
            self.state.media_volume = max(0, self.state.media_volume - 1)
        return ActionResult(
            ok=True,
            action="keyevent",
            detail=f"keyevent {k}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
