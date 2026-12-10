"""Stage 1: Real ADB driver for Android Automotive (AAOS) emulators & head units."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Sequence

from .base import ActionResult, ScreenSize


class ADBError(RuntimeError):
    """Raised when an ADB invocation fails or no device is reachable."""


def find_adb_binary(explicit_path: str | None = None) -> str | None:
    """Locate the `adb` binary across PATH and common macOS/Linux SDK locations."""
    if explicit_path and Path(explicit_path).is_file():
        return explicit_path

    from_path = shutil.which("adb")
    if from_path:
        return from_path

    candidates: list[Path] = []
    for env_var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        sdk = os.environ.get(env_var)
        if sdk:
            candidates.append(Path(sdk) / "platform-tools" / "adb")

    home = Path.home()
    candidates.extend(
        [
            home / "Library" / "Android" / "sdk" / "platform-tools" / "adb",
            home / "Android" / "Sdk" / "platform-tools" / "adb",
            Path("/opt/homebrew/bin/adb"),
            Path("/usr/local/bin/adb"),
        ]
    )
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


class ADBDriver:
    """Stage 1 minimal controllable loop over ADB.

    Supports:
    - `screencap` (PNG bytes via `exec-out screencap -p`)
    - `dump_ui_xml` (`uiautomator dump` + read XML)
    - `tap`, `swipe`, `input_text`, `keyevent`
    """

    KEY_ALIASES: dict[str, str] = {
        "HOME": "KEYCODE_HOME",
        "BACK": "KEYCODE_BACK",
        "ENTER": "KEYCODE_ENTER",
        "DEL": "KEYCODE_DEL",
        "VOLUME_UP": "KEYCODE_VOLUME_UP",
        "VOLUME_DOWN": "KEYCODE_VOLUME_DOWN",
        "MEDIA_PLAY_PAUSE": "KEYCODE_MEDIA_PLAY_PAUSE",
        "MEDIA_NEXT": "KEYCODE_MEDIA_NEXT",
        "MEDIA_PREVIOUS": "KEYCODE_MEDIA_PREVIOUS",
    }

    def __init__(
        self,
        serial: str | None = None,
        adb_path: str | None = None,
        display_id: int | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.adb_path = find_adb_binary(adb_path)
        if not self.adb_path:
            raise ADBError(
                "Could not locate `adb`. Install Android Platform Tools "
                "(`brew install --cask android-platform-tools`) or set ANDROID_HOME."
            )
        self.serial = serial
        self.display_id = display_id
        self.timeout_s = timeout_s

    def _base_cmd(self) -> list[str]:
        cmd = [self.adb_path]  # type: ignore[list-item]
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def _run(self, args: Sequence[str], binary: bool = False) -> bytes | str:
        cmd = self._base_cmd() + list(args)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ADBError(f"ADB command timed out after {self.timeout_s}s: {cmd}") from exc

        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise ADBError(f"ADB command failed ({proc.returncode}): {' '.join(cmd)} | {stderr}")

        return proc.stdout if binary else proc.stdout.decode("utf-8", errors="replace")

    @classmethod
    def list_devices(cls, adb_path: str | None = None) -> list[dict[str, str]]:
        binary = find_adb_binary(adb_path)
        if not binary:
            return []
        proc = subprocess.run([binary, "devices", "-l"], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return []
        devices: list[dict[str, str]] = []
        for line in proc.stdout.splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                devices.append(
                    {
                        "serial": parts[0],
                        "state": parts[1],
                        "info": " ".join(parts[2:]),
                    }
                )
        return devices

    def screen_size(self) -> ScreenSize:
        """Query the live display resolution dynamically (adapting to rotation)."""
        out = str(self._run(["shell", "wm", "size"]))
        matches = re.findall(r"(\d+)x(\d+)", out)
        if not matches:
            raise ADBError(f"Unable to parse `wm size` output: {out!r}")
        # Prefer override size if present (last match).
        w, h = int(matches[-1][0]), int(matches[-1][1])

        # `wm size` reports physical dimensions; check current rotation (90/270 swaps W and H).
        try:
            rot_out = str(self._run(["shell", "dumpsys", "input"]))
            rot_match = re.search(r"SurfaceOrientation:\s*(\d)", rot_out)
            if rot_match and int(rot_match.group(1)) in (1, 3):
                w, h = h, w
        except ADBError:
            pass
        return ScreenSize(w, h)

    def screencap(self) -> bytes:
        args = ["exec-out", "screencap", "-p"]
        if self.display_id is not None:
            args = ["exec-out", "screencap", "-d", str(self.display_id), "-p"]
        data = self._run(args, binary=True)
        assert isinstance(data, bytes)
        if not data.startswith(b"\x89PNG"):
            raise ADBError("`screencap` did not return valid PNG bytes.")
        return data

    def dump_ui_xml(self) -> str:
        remote_path = "/sdcard/car_harness_window_dump.xml"
        dump_out = str(self._run(["shell", "uiautomator", "dump", remote_path]))
        if "ERROR" in dump_out.upper():
            raise ADBError(f"uiautomator dump failed: {dump_out.strip()}")
        xml_text = str(self._run(["exec-out", "cat", remote_path]))
        if not xml_text.strip().startswith("<"):
            raise ADBError("uiautomator dump returned empty or non-XML content.")
        return xml_text

    def _input_prefix(self) -> list[str]:
        cmd = ["shell", "input"]
        if self.display_id is not None:
            cmd.extend(["-d", str(self.display_id)])
        return cmd

    def tap(self, x: int, y: int) -> ActionResult:
        t0 = time.perf_counter()
        self._run(self._input_prefix() + ["tap", str(int(x)), str(int(y))])
        return ActionResult(
            ok=True,
            action="tap",
            detail=f"tapped ({int(x)}, {int(y)})",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300
    ) -> ActionResult:
        t0 = time.perf_counter()
        self._run(
            self._input_prefix()
            + ["swipe", str(int(x1)), str(int(y1)), str(int(x2)), str(int(y2)), str(int(duration_ms))]
        )
        return ActionResult(
            ok=True,
            action="swipe",
            detail=f"swiped ({x1},{y1})->({x2},{y2}) in {duration_ms}ms",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def input_text(self, text: str) -> ActionResult:
        t0 = time.perf_counter()
        # Android `input text` treats spaces as `%s` and requires shell escaping.
        escaped = text.replace(" ", "%s")
        self._run(self._input_prefix() + ["text", shlex.quote(escaped)])
        return ActionResult(
            ok=True,
            action="input_text",
            detail=f"typed {text!r}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def keyevent(self, key: str | int) -> ActionResult:
        t0 = time.perf_counter()
        key_str = str(key)
        key_str = self.KEY_ALIASES.get(key_str.upper(), key_str)
        self._run(self._input_prefix() + ["keyevent", key_str])
        return ActionResult(
            ok=True,
            action="keyevent",
            detail=f"keyevent {key_str}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
