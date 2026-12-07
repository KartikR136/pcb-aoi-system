# AOI: Automated Optical Inspection for PCB Defects

Raspberry Pi + camera rig that inspects a PCB for **solder bridges** and **missing components** with an
OpenCV pipeline (Canny edge detection + contour matching), then commands a microcontroller
(servo + buzzer) to reject bad boards.

```
camera ─► align to golden image ─► Canny edges ─► missing-part checks ─┐
                                                └► solder-bridge checks ─┴► PASS / REJECT ─► serial ─► MCU ─► servo + buzzer
```

## 1. What is in the box

```
aoi/                    the library
  config.py             all tunable numbers (one JSON file)
  vision.py             alignment, Canny, contour matching, decision logic
  camera.py             Pi camera (picamera2), USB webcam, or folder replay
  controller.py         serial link to the reject microcontroller
  dataset.py metrics.py viz.py
scripts/
  capture_dataset.py    capture the golden image and the labelled dataset
  select_rois.py        mark component and pad regions on the golden image
  split_dataset.py      lock the dev / test split
  tune.py               fit decision thresholds on the DEV split
  evaluate.py           accuracy / precision / recall / confusion matrix on a split
  run_inspection.py     the live loop (capture -> inspect -> reject)
  test_controller.py    test servo + buzzer without any camera
  make_synthetic.py     fake PCB dataset to try everything without hardware
firmware/aoi_reject/    Arduino sketch for the reject controller
tests/                  python -m pytest -q tests
```

## 2. Install

Laptop (development): `pip install -r requirements.txt`

Raspberry Pi OS (Bookworm or later):

```bash
sudo apt install python3-opencv python3-numpy python3-picamera2 python3-serial
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
sudo usermod -aG dialout $USER      # serial port permission, then log out and in
```

## 3. Try it with no hardware (5 minutes)

```bash
python scripts/make_synthetic.py --out demo --per-class 100
python scripts/tune.py     --config demo/aoi_config.json --images demo/images --labels demo/labels.csv --write
python scripts/evaluate.py --config demo/aoi_config.json --images demo/images --labels demo/labels.csv --split test --save-errors
python scripts/run_inspection.py --config demo/aoi_config.json --camera folder:demo/images --dry-run --limit 10
```

The synthetic board is easy, so its accuracy says nothing about your real boards. It only proves the
software works. Your reportable number must come from your own physical test set.

## 4. Real workflow (matches the roadmap phases)

| Roadmap phase      | What to run                                                                                    |
| ------------------ | ---------------------------------------------------------------------------------------------- |
| 1. Rig and imaging | Fix camera, jig, lighting. Edit `camera` in `config/aoi_config.json` (exposure, gains, focus). |
| 2. Golden image    | `python scripts/capture_dataset.py --golden` (one known-good board)                            |
| 2. ROIs            | `python scripts/select_rois.py` (needs a display)                                              |
| 2. Dataset         | `python scripts/capture_dataset.py --out data` then label with keys g / b / m                  |
| 2. Split           | `python scripts/split_dataset.py --test-size 150` (**locks** the test set)                     |
| 3. Tune            | `python scripts/tune.py --write` (dev split only)                                              |
| 3. Look at errors  | `python scripts/evaluate.py --split dev --save-errors`, open `results/errors_dev/`             |
| 4. Hardware        | flash `firmware/aoi_reject`, then `python scripts/test_controller.py --port /dev/ttyACM0`      |
| 5. Live loop       | `python scripts/run_inspection.py`                                                             |
| 6. Final number    | `python scripts/evaluate.py --split test` **once**, after everything is frozen                 |

Defaults: images in `data/images`, labels in `data/labels.csv`, config in `config/aoi_config.json`.

**Dataset advice.** You need roughly 300 images for a 150-image test set: good boards plus real or
deliberately made defects (extra solder between pads; boards with a part desoldered or unpopulated).
Vary position slightly and lighting a little, so the final number reflects real use. Use the same board
design throughout; the golden image is specific to it.

## 5. How the checks work

1. **Align.** ORB features + RANSAC homography warp each frame onto the golden image. If too few
   features match, the frame is `NO_BOARD` (empty jig or board mid-move) and nothing is actuated.
2. **Edges.** Gaussian blur + CLAHE, then Canny. Thresholds are rank-matched to the golden image so a
   little blur or exposure drift does not change how many edges survive.
3. **Missing part** (per component ROI): `coverage` = fraction of the golden edges present in the sample
   (with a few pixels tolerance), `density_ratio` = edge count ratio, `shape_dist` = `cv2.matchShapes` on
   the largest contours. Low coverage or density, or high shape distance, means missing.
4. **Solder bridge** (per pad pair): `span` = how much of the gap is crossed by a _new_ edge contour
   (an edge that is not in the golden image); `gap_diff` = fraction of gap pixels whose local contrast
   changed. A bridge crosses the gap, so span goes high.
5. **Decision.** Any failed check, REJECT. `tune.py` fits all thresholds on the dev split by grid search
   (balanced accuracy, ties resolved toward the middle of the tied region).

**ROI tips.** Draw component boxes tight around the part body. Edges left behind by silkscreen lines or
neighbouring pads dilute the coverage signal. Pad boxes should cover each pad fully; the gap between
them is computed automatically, so the gap must be at least about 6 px wide in the image.

## 6. Serial protocol (Pi to microcontroller)

ASCII lines, 115200 baud: `?` gets `READY`; `R` gets `ACK R` (reject); `P` gets `ACK P` (pass);
`H` gets `ACK H` (servo home). While a reject cycle is still running, `R` is answered `BUSY`.
The ACK is sent before the servo moves, so latency figures measure communication, not servo travel.

Wiring for the Arduino sketch: servo signal D9 (power from an external 5 V supply, common GND),
active buzzer D8, green LED D7 and red LED D6 each through 330 ohm. Tune `HOME_ANGLE` and
`REJECT_ANGLE` at the top of the sketch.

## 7. Reporting your result honestly

- Fit thresholds on **dev**, run **test once**. `evaluate.py` counts test runs and warns on repeats.
- Quote the number you measured, with the test-set size and class counts (for example "X % on a
  150-image held-out set"), and the pass/fail precision and recall next to it.
- Mention the limits: one board design, controlled lighting, fixed jig.

## 8. Troubleshooting

| Symptom                         | Likely cause and fix                                                                                                                                                          |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Everything is `NO_BOARD`        | Golden image and live image differ in focus, scale or lighting; recapture the golden image with the final rig. Lower `align.min_inliers` slightly only if the board is plain. |
| Good boards rejected as missing | ROI too large or includes silkscreen; shrink it. Check lighting for glare.                                                                                                    |
| Bridges missed                  | Gap is too narrow in pixels; move the camera closer or raise resolution. Check `span_min` and `gap_diff_max` after tuning.                                                    |
| Good boards flagged as bridges  | Flux residue or solder balls change the gap; add such boards to the dev set so tuning sees them.                                                                              |
| `No READY reply`                | Wrong port or baud, firmware not flashed, or serial permission (`dialout` group).                                                                                             |
| Servo jitters or the Pi reboots | Power the servo from its own 5 V supply, common ground.                                                                                                                       |
| Slow on the Pi                  | Lower `camera.width/height`; the pipeline needs only enough pixels for the narrowest gap.                                                                                     |

Ready-made sample images and commands: see [`sample_data/`](sample_data/README.md).
