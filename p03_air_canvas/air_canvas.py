"""Project 3 -- Air Canvas.

Draw in the air with your index finger.

    python p03_air_canvas/air_canvas.py

Hand vocabulary:

    index up ............. pen down, draw
    index + middle up .... lift the pen and pick a tool (hover a button to select)
    open palm ............ erase around your palm
    fist ................. idle, nothing happens

The state machine is the whole project. A finger has no button to press, so
"pen down" has to be inferred from posture, tool selection has to happen by
dwelling rather than clicking, and every stroke has to be stored as a list of
points rather than as pixels -- otherwise undo is impossible.

Keys:  q / ESC quit  |  z undo  |  c clear  |  s save PNG  |  d debug

Saved drawings land in the `data` folder.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from canvas import COLORS, ERASER_SIZE, SIZES, Canvas, Toolbar  # noqa: E402

from common.camera import CameraStream  # noqa: E402
from common.filters import Debounce, OneEuro  # noqa: E402
from common.hands import INDEX_TIP, HandTracker  # noqa: E402
from common.hud import (AMBER, FpsMeter, GREEN, GREY, WHITE, lines, panel, save_shot,  # noqa: E402
                        status_bar, text)

DRAW, SELECT, ERASE, IDLE = "draw", "select", "erase", "idle"
TOOLBAR_H = 56


def mode_for(hand) -> str:
    """Read the drawing mode off the hand posture."""
    if hand is None:
        return IDLE
    fingers = hand.fingers_up()
    if all(fingers):
        return ERASE
    if fingers[1] and fingers[2]:
        return SELECT
    if fingers[1] and not any(fingers[2:]):
        return DRAW
    return IDLE


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Draw in the air")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--dim", type=float, default=0.45, metavar="F",
                    help="how much to dim the video behind the drawing, 0..1")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--selftest", type=int, default=0, metavar="N")
    ap.add_argument("--shot", metavar="PATH",
                    help="save one composed frame, overlay included, to PATH and exit")
    args = ap.parse_args(argv)
    # --shot reuses the selftest path, which builds exactly the frame imshow
    # would receive; 30 frames lets meters and state text settle first.
    if args.shot:
        args.selftest = args.selftest or 30
        if "camera" in vars(args):
            args.camera = -1     # synthetic backdrop: no webcam, nobody's room
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    debug = args.debug
    fps_meter = FpsMeter()
    smooth_x = OneEuro(min_cutoff=1.2, beta=0.01)
    smooth_y = OneEuro(min_cutoff=1.2, beta=0.01)
    steady_mode = Debounce(frames=2)

    color_name = "green"
    size_name = "M"
    eraser = False
    canvas = None
    toolbar = None
    saved_note = ("", 0.0)

    with CameraStream(args.camera, args.width, args.height) as cam, \
            HandTracker(max_hands=1) as tracker:
        window = "Air Canvas"
        if not args.selftest:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)

        rendered = 0
        while True:
            frame = cam.read()
            if frame is None:
                continue
            h, w = frame.shape[:2]
            if canvas is None:
                canvas = Canvas(w, h)
                toolbar = Toolbar(w, top=0, height=TOOLBAR_H)

            now = time.time()
            fps = fps_meter.tick()
            hands = tracker.process(frame)
            hand = hands[0] if hands else None
            mode = steady_mode(mode_for(hand)) or IDLE

            tip = None
            if hand is not None:
                raw = hand.pts[INDEX_TIP]
                tip = (smooth_x(float(raw[0]), fps), smooth_y(float(raw[1]), fps))

            # Tool selection happens only with the pen lifted, so drifting
            # across the toolbar mid-stroke cannot change colour under you.
            fired = toolbar.update(tip if mode == SELECT else None, now)
            if fired is not None:
                if fired.kind == "color":
                    color_name, eraser = fired.value, False
                elif fired.kind == "size":
                    size_name = fired.value
                elif fired.key == "tool:eraser":
                    eraser = not eraser
                elif fired.key == "action:undo":
                    canvas.undo()
                elif fired.key == "action:clear":
                    canvas.clear()

            color = COLORS[color_name]
            thickness = ERASER_SIZE if eraser else SIZES[size_name]

            if mode == DRAW and tip is not None and tip[1] > TOOLBAR_H:
                if canvas.active is None:
                    canvas.begin(color, thickness, eraser=eraser)
                canvas.extend(tip)
            elif mode == ERASE and hand is not None:
                centre = hand.center
                if canvas.active is None:
                    canvas.begin(color, ERASER_SIZE, eraser=True)
                canvas.extend(centre)
            else:
                canvas.end()

            # -- render ---------------------------------------------------
            if args.dim > 0:
                # Dim the video so the drawing reads clearly on top of it.
                cv2.convertScaleAbs(frame, dst=frame, alpha=1 - args.dim)
            canvas.composite(frame)

            active_keys = {f"color:{color_name}", f"size:{size_name}"}
            if eraser:
                active_keys.add("tool:eraser")
            toolbar.draw(frame, now, active_keys)

            if hand is not None and debug:
                tracker.draw(frame, hand, GREY)

            if tip is not None:
                radius = max(4, thickness // 2)
                ring = {DRAW: GREEN, SELECT: AMBER, ERASE: WHITE}.get(mode, GREY)
                cv2.circle(frame, (int(tip[0]), int(tip[1])), radius, ring, 2, cv2.LINE_AA)
                if mode == DRAW:
                    cv2.circle(frame, (int(tip[0]), int(tip[1])), 3, color, -1, cv2.LINE_AA)
            if mode == ERASE and hand is not None:
                c = hand.center
                cv2.circle(frame, (int(c[0]), int(c[1])), ERASER_SIZE, WHITE, 1, cv2.LINE_AA)

            panel(frame, 0, TOOLBAR_H, 250, 34, alpha=0.45)
            label = "ERASER" if eraser else f"{color_name} {size_name}"
            text(frame, f"{mode.upper()}  ·  {label}", (12, TOOLBAR_H + 24), 0.6,
                 GREEN if mode == DRAW else GREY)

            # Until there is ink; an open palm leaves an eraser stroke, which is not ink.
            if all(s.eraser for s in canvas.strokes):
                for i, (s, sc) in enumerate((
                        ("point one finger up to draw", 0.9),
                        ("two fingers: hover a button to pick it", 0.6),
                        ("open palm: erase   fist: pause", 0.6))):
                    tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)[0][0]
                    text(frame, s, ((w - tw) // 2, h // 2 + i * 36), sc, WHITE)

            note, when = saved_note
            if note and now - when < 2.0:
                text(frame, note, (12, h - 46), 0.6, GREEN)

            if debug:
                lines(frame, [
                    f"strokes {len(canvas.strokes)}",
                    f"points  {sum(len(s.points) for s in canvas.strokes)}",
                ], x=w - 180, y=TOOLBAR_H + 40, scale=0.5, line_h=20, color=GREY)

            status_bar(frame, fps, "z undo   c clear   s save   d debug")

            rendered += 1
            if args.selftest:
                if rendered >= args.selftest:
                    print(f"selftest ok: {rendered} frames, {fps:.1f} FPS, "
                          f"mode={mode}, strokes={len(canvas.strokes)}")
                    if args.shot:
                        save_shot(args.shot, frame)
                    break
                continue

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("z"):
                canvas.undo()
            if key == ord("c"):
                canvas.clear()
            if key == ord("s") and not canvas.is_empty:
                saved_note = (f"saved to {canvas.save().as_posix()}", time.time())
            if key == ord("d"):
                debug = not debug
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
