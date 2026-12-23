"""Tests for canvas history and dwell selection.

Time is injected into the toolbar rather than read from the clock, so dwell
behaviour can be tested in an instant instead of by sleeping.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "p03_air_canvas"))

from canvas import (COLORS, DWELL_SECONDS, MIN_STEP, Canvas,  # noqa: E402
                    Stroke, Toolbar)

W, H = 320, 240
GREEN = COLORS["green"]


@pytest.fixture
def canvas():
    return Canvas(W, H)


def draw_line(canvas, y=120, x0=20, x1=200, **kw):
    canvas.begin(kw.pop("color", GREEN), kw.pop("thickness", 6), **kw)
    for x in range(x0, x1, 10):
        canvas.extend((x, y))
    canvas.end()


def painted_pixels(canvas) -> int:
    return int((canvas._alpha > 0).sum())


# -- strokes -------------------------------------------------------------
def test_drawing_marks_the_canvas(canvas):
    assert canvas.is_empty
    draw_line(canvas)
    assert not canvas.is_empty
    assert painted_pixels(canvas) > 0


def test_points_closer_than_min_step_are_dropped():
    """Landmark jitter would otherwise pile up thousands of duplicate points."""
    stroke = Stroke(color=GREEN, thickness=4)
    assert stroke.add((100, 100)) is True
    assert stroke.add((100 + MIN_STEP / 2, 100)) is False
    assert stroke.add((100 + MIN_STEP * 3, 100)) is True
    assert len(stroke.points) == 2


def test_empty_stroke_is_discarded(canvas):
    """Entering draw mode without moving must not leave a phantom stroke."""
    canvas.begin(GREEN, 6)
    canvas.end()
    assert canvas.strokes == []


def test_begin_closes_the_previous_stroke(canvas):
    canvas.begin(GREEN, 6)
    canvas.extend((10, 10))
    canvas.begin(GREEN, 6)
    canvas.extend((50, 50))
    assert len(canvas.strokes) == 2
    assert canvas.active is canvas.strokes[-1]


# -- history -------------------------------------------------------------
def test_undo_removes_the_last_stroke_and_its_pixels(canvas):
    draw_line(canvas, y=60)
    after_first = painted_pixels(canvas)
    draw_line(canvas, y=180)
    assert painted_pixels(canvas) > after_first

    assert canvas.undo() is True
    assert len(canvas.strokes) == 1
    assert painted_pixels(canvas) == after_first, "pixels must be repainted, not just forgotten"


def test_undo_on_empty_canvas_is_harmless(canvas):
    assert canvas.undo() is False
    assert canvas.is_empty


def test_undo_closes_an_open_stroke(canvas):
    canvas.begin(GREEN, 6)
    canvas.extend((30, 30))
    canvas.extend((90, 30))
    assert canvas.undo() is True
    assert canvas.active is None
    assert painted_pixels(canvas) == 0


def test_clear_wipes_everything(canvas):
    draw_line(canvas)
    canvas.clear()
    assert canvas.is_empty
    assert painted_pixels(canvas) == 0


# -- eraser --------------------------------------------------------------
def test_eraser_removes_coverage(canvas):
    draw_line(canvas, y=120)
    before = painted_pixels(canvas)
    canvas.begin(GREEN, 30, eraser=True)
    for x in range(20, 200, 10):
        canvas.extend((x, 120))
    canvas.end()
    assert painted_pixels(canvas) < before


def test_undoing_an_erase_brings_the_ink_back(canvas):
    """Erasing is a stroke like any other -- that is what makes it undoable."""
    draw_line(canvas, y=120)
    before = painted_pixels(canvas)
    canvas.begin(GREEN, 30, eraser=True)
    for x in range(20, 200, 10):
        canvas.extend((x, 120))
    canvas.end()
    canvas.undo()
    assert painted_pixels(canvas) == before


# -- compositing ---------------------------------------------------------
def test_composite_only_touches_drawn_pixels(canvas):
    frame = np.full((H, W, 3), 40, np.uint8)
    draw_line(canvas, y=120)
    canvas.composite(frame)
    assert (frame[0, 0] == 40).all(), "untouched area must keep the video"
    assert (frame[120, 100] != 40).any(), "drawn area must show the stroke"


def test_flatten_ignores_the_video(canvas):
    draw_line(canvas, y=120)
    out = canvas.flatten(background=(0, 0, 0))
    assert out.shape == (H, W, 3)
    assert (out[0, 0] == 0).all()
    assert out[120, 100].sum() > 0


# -- toolbar -------------------------------------------------------------
@pytest.fixture
def toolbar():
    return Toolbar(width=W, top=0, height=40)


def centre_of(toolbar, key):
    b = next(b for b in toolbar.buttons if b.key == key)
    return (b.x + b.w / 2, b.y + b.h / 2)


def test_hovering_briefly_does_not_select(toolbar):
    point = centre_of(toolbar, "color:red")
    assert toolbar.update(point, now=0.0) is None
    assert toolbar.update(point, now=DWELL_SECONDS * 0.5) is None


def test_dwelling_selects(toolbar):
    point = centre_of(toolbar, "color:red")
    toolbar.update(point, now=0.0)
    fired = toolbar.update(point, now=DWELL_SECONDS + 0.01)
    assert fired is not None and fired.key == "color:red"


def test_a_button_fires_once_while_held(toolbar):
    """Resting on CLEAR must not wipe the canvas sixty times a second."""
    point = centre_of(toolbar, "action:clear")
    toolbar.update(point, now=0.0)
    assert toolbar.update(point, now=DWELL_SECONDS + 0.01) is not None
    for t in range(2, 20):
        assert toolbar.update(point, now=DWELL_SECONDS + t) is None


def test_leaving_and_returning_refires(toolbar):
    point = centre_of(toolbar, "action:undo")
    toolbar.update(point, now=0.0)
    assert toolbar.update(point, now=DWELL_SECONDS + 0.01) is not None
    toolbar.update(None, now=DWELL_SECONDS + 0.2)          # hand leaves the bar
    toolbar.update(point, now=DWELL_SECONDS + 0.3)         # and comes back
    assert toolbar.update(point, now=DWELL_SECONDS * 2 + 0.4) is not None


def test_moving_between_buttons_restarts_the_dwell(toolbar):
    red = centre_of(toolbar, "color:red")
    blue = centre_of(toolbar, "color:blue")
    toolbar.update(red, now=0.0)
    toolbar.update(blue, now=DWELL_SECONDS * 0.9)
    assert toolbar.update(blue, now=DWELL_SECONDS * 0.9 + 0.05) is None


def test_progress_reports_dwell_fraction(toolbar):
    point = centre_of(toolbar, "size:L")
    toolbar.update(point, now=0.0)
    assert toolbar.progress(DWELL_SECONDS / 2) == pytest.approx(0.5, abs=0.02)
    assert toolbar.progress(DWELL_SECONDS * 2) == 1.0


def test_no_cursor_means_no_selection(toolbar):
    assert toolbar.update(None, now=0.0) is None
    assert toolbar.update(None, now=10.0) is None


def test_buttons_tile_the_width_without_gaps(toolbar):
    xs = sorted((b.x, b.x + b.w) for b in toolbar.buttons)
    for (_, end), (start, _) in zip(xs, xs[1:]):
        assert start == end, "adjacent buttons must touch, or selection has dead zones"
