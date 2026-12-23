# Air Canvas

Draw in the air with your index finger.

## Try it — no coding needed (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/release/python-31210/).
   During install, tick **"Add python.exe to PATH"**.
2. On this page, click **Code → Download ZIP**, then unzip it.
3. Double-click **`Start.bat`**. The first run sets everything up (a few
   minutes, once); after that it opens straight away.

You need a webcam. Everything runs on your computer — nothing is uploaded.

## Setup for developers (any OS)

```
git clone https://github.com/MarianudayA/air-canvas.git
cd air-canvas
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py hand_landmarker.task
python p03_air_canvas/air_canvas.py
```

Tests: `pip install pytest && pytest -q`

## About

    python p03_air_canvas/air_canvas.py

Hand vocabulary:

    index up ............. pen down, draw
    index + middle up .... lift the pen and pick a tool (hover a button to select)
    open palm ............ erase around your palm
    fist ................. idle, nothing happens

The state machine is the whole project. A finger has no button to press, so
"pen down" has to be inferred from posture, tool selection has to happen by
dwelling rather than clicking, and every stroke has to be stored as a list of
points rather than as pixels — otherwise undo is impossible.

Keys:  q / ESC quit  |  z undo  |  c clear  |  s save PNG  |  d debug

Saved drawings land in the `data` folder.

## The interface

<img src="p03_air_canvas/output/ui.png" width="640" alt="Project 3 — Air Canvas on screen">

Captured with `--shot`, which renders the real display over a
synthetic backdrop — no camera, and nobody's room in the frame.
Point it at a live session with `--camera 0 --shot mine.png`.

## Run

```
python p03_air_canvas/air_canvas.py
```

<details><summary>Options</summary>

```
usage: air_canvas.py [-h] [--camera CAMERA] [--width WIDTH] [--height HEIGHT]
                     [--dim F] [--debug] [--selftest N] [--shot PATH]

Draw in the air

options:
  -h, --help       show this help message and exit
  --camera CAMERA
  --width WIDTH
  --height HEIGHT
  --dim F          how much to dim the video behind the drawing, 0..1
  --debug
  --selftest N
  --shot PATH      save one composed frame, overlay included, to PATH and exit
```

</details>

## Files

| File | Role |
| --- | --- |
| `air_canvas.py` | Project 3 — Air Canvas |
| `canvas.py` | Canvas and toolbar state for the air-drawing project |

## License

MIT — see [LICENSE](LICENSE).
