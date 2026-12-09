"""Stage 3: `car_zoom` - crop & upscale custom/unlabeled views with coordinate back-mapping."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class ZoomView:
    zoom_id: str
    crop_box: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original screen coords
    scale: float
    zoom_size: tuple[int, int]  # (width, height) of zoomed PNG
    png_bytes: bytes

    def map_to_screen(self, zx: int, zy: int) -> tuple[int, int]:
        """Map a pixel coordinate in the zoomed image back to original screen coordinates."""
        x1, y1, x2, y2 = self.crop_box
        sx = int(round(x1 + zx / self.scale))
        sy = int(round(y1 + zy / self.scale))
        sx = max(x1, min(x2 - 1, sx))
        sy = max(y1, min(y2 - 1, sy))
        return (sx, sy)

    def to_base64(self) -> str:
        return base64.b64encode(self.png_bytes).decode("ascii")


def crop_and_zoom(
    png_bytes: bytes,
    crop_box: tuple[int, int, int, int],
    scale: float = 2.0,
    zoom_id: str = "z1",
    draw_grid: bool = True,
) -> ZoomView:
    """Crop `(x1, y1, x2, y2)` from a full screenshot and upscale it by `scale`."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    w, h = img.size

    x1 = max(0, min(w - 1, int(crop_box[0])))
    y1 = max(0, min(h - 1, int(crop_box[1])))
    x2 = max(x1 + 1, min(w, int(crop_box[2])))
    y2 = max(y1 + 1, min(h, int(crop_box[3])))

    cropped = img.crop((x1, y1, x2, y2))
    zw = max(1, int(round((x2 - x1) * scale)))
    zh = max(1, int(round((y2 - y1) * scale)))
    upscaled = cropped.resize((zw, zh), Image.Resampling.LANCZOS)

    if draw_grid:
        draw = ImageDraw.Draw(upscaled)
        step = max(80, int(100 * scale))
        for gx in range(step, zw, step):
            draw.line((gx, 0, gx, zh), fill=(120, 160, 140), width=1)
            draw.text((gx + 3, 4), f"zx={gx}", fill=(220, 255, 220))
        for gy in range(step, zh, step):
            draw.line((0, gy, zw, gy), fill=(120, 160, 140), width=1)
            draw.text((4, gy + 3), f"zy={gy}", fill=(220, 255, 220))

    out = io.BytesIO()
    upscaled.save(out, format="PNG")
    return ZoomView(
        zoom_id=zoom_id,
        crop_box=(x1, y1, x2, y2),
        scale=scale,
        zoom_size=(zw, zh),
        png_bytes=out.getvalue(),
    )


class ZoomRegistry:
    """Stores recent zoom views so follow-up taps can pass `zoom_id` + `(zx, zy)`."""

    def __init__(self, max_entries: int = 8) -> None:
        self._views: dict[str, ZoomView] = {}
        self._order: list[str] = []
        self._counter = 0
        self._max_entries = max_entries

    def create(
        self,
        png_bytes: bytes,
        crop_box: tuple[int, int, int, int],
        scale: float = 2.0,
        draw_grid: bool = True,
    ) -> ZoomView:
        self._counter += 1
        zid = f"z{self._counter}"
        view = crop_and_zoom(
            png_bytes=png_bytes,
            crop_box=crop_box,
            scale=scale,
            zoom_id=zid,
            draw_grid=draw_grid,
        )
        self._views[zid] = view
        self._order.append(zid)
        if len(self._order) > self._max_entries:
            oldest = self._order.pop(0)
            self._views.pop(oldest, None)
        return view

    def get(self, zoom_id: str) -> ZoomView | None:
        return self._views.get(zoom_id)
