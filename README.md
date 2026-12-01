# BiBaZu 6DoF Pose Tracker

High-speed USB3 Vision image acquisition and offline 6DoF trajectory reconstruction for the BiBaZu component blow-off setup.

## Hardware & System Setup

- **Camera:** IDS `U3-328xCP-C` (Sony IMX264 Global Shutter, 2448×2048, `BayerRG8`, C-mount, 8-pin Hirose I/O).
- **Backend:** Aravis (`0.8`) via GObject introspection (`gir1.2-aravis-0.8`, `python3-gi`), OpenCV, NumPy.
- **udev permission rule** (`/etc/udev/rules.d/99-ids-u3v.rules`):
  ```udev
  SUBSYSTEM=="usb", ATTR{idVendor}=="1409", MODE="0666", TAG+="uaccess"
  ```

> **USB 3.0 Link Speed:** Connected directly via USB 3.0 SuperSpeed (`device_link_speed_Bps = 500000000`, `4000 Mbps`). Avoid routing through a USB 2.0 hub (`480 Mbps`), which throttles full-resolution host transfer to ~9.4 fps.

### Verified USB 3.0 Burst Benchmarks (`exposure = 2000 us`, 2.0 s, 0 dropped frames)

| Profile | Resolution | Camera FPS | Host FPS | Mean dt (ms) |
| --- | --- | ---: | ---: | ---: |
| FullRes | `2448×2048` | `36.68` | `36.17` | `27.261` |
| HD ROI | `1280×720` | `97.57` | `97.12` | `10.249` |
| VGA ROI | `640×480` | `139.39` | `138.98` | `7.174` |
| Binning 2×2 | `1224×1024` | `36.68` | `36.20` | `27.261` |
| Binning 2×2 + ROI | `640×480` | `75.06` | `74.59` | `13.323` |

## Quickstart (`scripts/camera_cli.py`)

```bash
# Inspect camera, link speed, and GenICam trigger/exposure ranges
python3 scripts/camera_cli.py info

# Grab a single snapshot (with one-shot auto exposure & white balance)
python3 scripts/camera_cli.py snapshot --auto-exposure --auto-wb --out captures/first_frame.png

# Open interactive live preview for camera/lighting alignment
python3 scripts/camera_cli.py live --auto-exposure --auto-wb --scale 0.5

# Benchmark real RAM-buffered FPS across full-res, ROIs, and 2x2 binning
python3 scripts/camera_cli.py benchmark --duration 2.0 --exposure-us 2000

# Record a RAM-buffered burst sequence (freerun / software / hardware trigger)
python3 scripts/camera_cli.py record --duration 1.5 --exposure-us 1000 --out captures/run_01
```

## Hardware Trigger Readiness

`IdsAravisCamera` already supports hardware triggering on `ExposureStart` via the Hirose GPIO lines (`Line0`–`Line3`, `RisingEdge`/`FallingEdge`/`AnyEdge`/`LevelHigh`/`LevelLow`), e.g.:

```bash
python3 scripts/camera_cli.py record --trigger hardware --trigger-source Line0 --duration 1.5 --out captures/triggered_01
```

## Camera Calibration (`scripts/calibrate_cli.py`)

Supports both an existing ChArUco/chessboard target (e.g. for intrinsic calibration) and a chute-sized printable ChArUco board (`assets/calibration_boards/charuco_chute_7x5_12mm.pdf`, 84×60 mm active pattern):

```bash
# 1. Generate printable chute-sized ChArUco board (already generated in assets/calibration_boards/)
python3 scripts/calibrate_cli.py generate-board --squares-x 7 --squares-y 5 --square-mm 12.0 --marker-mm 9.0 --dict DICT_4X4_50

# 2. Capture intrinsic calibration images (15-25 diverse tilt/distance views; press SPACE to save)
python3 scripts/calibrate_cli.py capture --board-type charuco --squares-x 7 --squares-y 5 --square-mm 12.0 --marker-mm 9.0 --out-dir captures/calib_intrinsics

# 3. Compute intrinsics
python3 scripts/calibrate_cli.py intrinsics --board-type charuco --squares-x 7 --squares-y 5 --square-mm 12.0 --marker-mm 9.0 --images-dir captures/calib_intrinsics --out calibration/intrinsics.yaml

# 4. Capture 1-3 frames with the board lying on the chute belt (press SPACE to save)
python3 scripts/calibrate_cli.py capture --board-type charuco --squares-x 7 --squares-y 5 --square-mm 12.0 --marker-mm 9.0 --out-dir captures/calib_chute

# 5. Compute camera-to-chute extrinsics (Z=0 belt plane) and verify overlay
python3 scripts/calibrate_cli.py extrinsics --intrinsics calibration/intrinsics.yaml --images-dir captures/calib_chute --out calibration/extrinsics.yaml
```
