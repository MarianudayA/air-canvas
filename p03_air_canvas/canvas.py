"""Canvas and toolbar state for the air-drawing project.

Kept apart from the camera loop on purpose: strokes, undo and dwell selection
are plain data, so they can be tested without a webcam and reasoned about
without thinking in frames.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Palette, BGR.
COLORS = {
    "red": (60, 60, 240),
    "orange": (40, 150, 250),
    "yellow": (70, 220, 240),
    "green": (110, 220, 120),
    "blue": (240, 170, 70),
    "white": (255, 255, 255),
}
SIZES = {"S": 4, "M": 9, "L": 18}
ERASER_SIZE = 45

MIN_STEP = 2.0          # pixels of travel before a point is added to a stroke
DWELL_SECONDS = 0.55    # how long to hover a button before it activates


@dataclass
class Stroke:
    """One continuous mark: the points, and how to paint them."""

    color: tuple[int, int, int]
    thickness: int
    eraser: bool = False
    points: list[tuple[int, int]] = field(default_factory=list)

    def add(self, point) -> bool:
        """Append a point, unless it is too close to the previous one."""
        p = (int(point[0]), int(point[1]))
        if self.points:
            last = self.points[-1]
            if (p[0] - last[0]) ** 2 + (p[1] - last[1]) ** 2 < MIN_STEP ** 2:
                return False
        self.points.append(p)
        return True

    def paint(self, color_layer, alpha_layer) -> None:
        """Draw this stroke into the colour and coverage buffers."""
        if not self.points:
            return
        colour = (0, 0, 0) if self.eraser else self.color
        cover = 0 if self.eraser else 255
        if len(self.points) == 1:
            cv2.circle(color_layer, self.points[0], self.thickness // 2, colour, -1, cv2.LINE_AA)
            cv2.circle(alpha_layer, self.points[0], self.thickness // 2, cover, -1, cv2.LINE_AA)
            return
        pts = np.int32(self.points).reshape(-1, 1, 2)
        cv2.polylines(color_layer, [pts], False, colour, self.thickness, cv2.LINE_AA)
        cv2.polylines(alpha_layer, [pts], False, cover, self.thickness, cv2.LINE_AA)


class Canvas:
    """A transparent drawing layer composited over the video.

    Strokes are kept as a list so undo is possible; the pixel buffers are a
    cache of that list, rebuilt only when the list changes behind our back.
    """

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.strokes: list[Stroke] = []
        self.active: Stroke | None = None
        self._color = np.zeros((height, width, 3), np.uint8)
        self._alpha = np.zeros((height, width), np.uint8)

    # -- drawing ---------------------------------------------------------
    def begin(self, color, thickness: int, eraser: bool = False) -> Stroke:
        self.end()
        self.active = Stroke(color=color, thickness=thickness, eraser=eraser)
        self.strokes.append(self.active)
        return self.active

    def extend(self, point) -> None:
        """Add a point to the open stroke and paint just the new segment."""
        if self.active is None:
            return
        before = len(self.active.points)
        if not self.active.add(point):
            return
        if before == 0:
            self.active.paint(self._color, self._alpha)
            return
        a, b = self.active.points[-2], self.active.points[-1]
        colour = (0, 0, 0) if self.active.eraser else self.active.color
        cover = 0 if self.active.eraser else 255
        cv2.line(self._color, a, b, colour, self.active.thickness, cv2.LINE_AA)
        cv2.line(self._alpha, a, b, cover, self.active.thickness, cv2.LINE_AA)

    def end(self) -> None:
        """Close the open stroke, discarding it if nothing was drawn."""
        if self.active is not None and not self.active.points:
            self.strokes.remove(self.active)
        self.active = None

    # -- history ---------------------------------------------------------
    def undo(self) -> bool:
        self.end()
        if not self.strokes:
            return False
        self.strokes.pop()
        self._repaint()
        return True

    def clear(self) -> None:
        self.end()
        self.strokes.clear()
        self._color[:] = 0
        self._alpha[:] = 0

    def _repaint(self) -> None:
        """Rebuild both buffers from the stroke list -- only needed on undo."""
        self._color[:] = 0
        self._alpha[:] = 0
        for stroke in self.strokes:
            stroke.paint(self._color, self._alpha)

    # -- output ----------------------------------------------------------
    @property
    def is_empty(self) -> bool:
        return not self.strokes

    def composite(self, frame):
        """Stamp the canvas over a video frame, in place.

        Per-pixel alpha blending in numpy costs 42 ms on a 720p frame -- three
        quarters of the frame budget. Strokes are opaque anyway, so a masked
        copy gives the same picture (bar the anti-aliased fringe) for 0.05 ms.
        """
        cv2.copyTo(self._color, self._alpha, frame)
        return frame

    def flatten(self, background=(18, 18, 18)):
        """The drawing alone, on a flat background -- what gets saved.

        This one keeps the soft-edged blend: it runs once per save, not once
        per frame, so the extra milliseconds buy smoother lines for free.
        """
        out = np.zeros((self.height, self.width, 3), np.uint8)
        out[:] = background
        mask = self._alpha.astype(np.float32)[..., None] / 255.0
        return (out * (1 - mask) + self._color * mask).astype(np.uint8)

    def save(self, directory="data") -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        out = path / f"air-canvas-{time.strftime('%Y%m%d-%H%M%S')}.png"
        cv2.imwrite(str(out), self.flatten())
        return out


@dataclass
class Button:
    """One toolbar cell: what it does, and where it is."""

    key: str            # "color:red", "size:M", "tool:eraser", "action:clear"
    label: str
    x: int
    y: int
    w: int
    h: int
    color: tuple[int, int, int] = (200, 200, 200)

    def contains(self, point) -> bool:
        return (self.x <= point[0] <= self.x + self.w
                and self.y <= point[1] <= self.y + self.h)

    @property
    def kind(self) -> str:
        return self.key.split(":")[0]

    @property
    def value(self) -> str:
        return self.key.split(":")[1]


class Toolbar:
    """Buttons selected by hovering.

    There are no clicks in mid-air, so selection is a dwell: hold the cursor
    over a button and it fills up. Leaving and returning is required before the
    same button can fire again, otherwise resting on it would retrigger forever.
    """

    def __init__(self, width: int, top: int = 0, height: int = 56):
        self.buttons: list[Button] = []
        cells = ([("color:" + name, name[:3].upper(), rgb) for name, rgb in COLORS.items()]
                 + [(f"size:{k}", k, (200, 200, 200)) for k in SIZES]
                 + [("tool:eraser", "ERASE", (160, 160, 160)),
                    ("action:undo", "UNDO", (160, 160, 160)),
                    ("action:clear", "CLEAR", (90, 90, 220))])
        cell_w = width // len(cells)
        for i, (key, label, color) in enumerate(cells):
            self.buttons.append(Button(key, label, i * cell_w, top, cell_w, height, color))

        self.hover: Button | None = None
        self._hover_since = 0.0
        self._latched: Button | None = None   # fired; must leave before refiring

    def progress(self, now: float) -> float:
        """How full the current dwell is, 0..1 -- drawn as a filling bar."""
        if self.hover is None or self._latched is self.hover:
            return 0.0
        return min(1.0, (now - self._hover_since) / DWELL_SECONDS)

    def update(self, point, now: float | None = None) -> Button | None:
        """Feed the cursor position; returns a button the moment it fires."""
        now = time.time() if now is None else now
        found = None
        if point is not None:
            for button in self.buttons:
                if button.contains(point):
                    found = button
                    break

        if found is not self.hover:
            self.hover = found
            self._hover_since = now
            if found is not self._latched:
                self._latched = None
            return None

        if found is None or found is self._latched:
            return None
        if now - self._hover_since >= DWELL_SECONDS:
            self._latched = found
            return found
        return None

    def draw(self, frame, now: float, active_keys: set[str]) -> None:
        for button in self.buttons:
            x, y, w, h = button.x, button.y, button.w, button.h
            selected = button.key in active_keys
            cv2.rectangle(frame, (x, y), (x + w, y + h), (25, 25, 25), -1)
            if button.kind == "color":
                cv2.rectangle(frame, (x + 8, y + 8), (x + w - 8, y + h - 8),
                              button.color, -1)
            else:
                cv2.putText(frame, button.label, (x + 10, y + h // 2 + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, button.color, 1, cv2.LINE_AA)
            if button.kind == "size":
                cv2.circle(frame, (x + w - 18, y + h // 2), SIZES[button.value] // 2,
                           (220, 220, 220), -1, cv2.LINE_AA)
            border = (255, 255, 255) if selected else (70, 70, 70)
            cv2.rectangle(frame, (x, y), (x + w, y + h), border, 2 if selected else 1)

        if self.hover is not None:
            fill = self.progress(now)
            if fill > 0:
                b = self.hover
                cv2.rectangle(frame, (b.x, b.y + b.h - 4),
                              (b.x + int(b.w * fill), b.y + b.h), (90, 220, 120), -1)
