"""Camera access: Raspberry Pi camera (picamera2), USB webcam, or a folder of images (replay)."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .config import resolve_path

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


class Camera:
    def read(self) -> np.ndarray | None:
        """Return one BGR frame, or None when no more frames are available."""
        raise NotImplementedError

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FolderCamera(Camera):
    """Replays images from a folder in sorted order. Handy for testing without hardware."""

    def __init__(self, folder: str | Path, files: list[Path] | None = None):
        self.files = files if files is not None else sorted(
            p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXT)
        self.i = 0
        self.last_name = ""

    def read(self):
        if self.i >= len(self.files):
            return None
        p = self.files[self.i]
        self.i += 1
        self.last_name = p.name
        return cv2.imread(str(p), cv2.IMREAD_COLOR)


class UsbCamera(Camera):
    def __init__(self, cfg: dict):
        self.cap = cv2.VideoCapture(int(cfg["device_index"]))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open USB camera {cfg['device_index']}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
        # Lock focus/exposure so images stay identical from board to board.
        # These properties are driver dependent; check the values your webcam accepts.
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)      # V4L2: 1 = manual, 3 = auto
        self.cap.set(cv2.CAP_PROP_EXPOSURE, cfg["exposure_us"] / 100.0)  # V4L2 units are 100 us
        for _ in range(int(cfg["warmup_frames"])):
            self.cap.read()

    def read(self):
        for _ in range(2):          # drop stale buffered frames
            self.cap.grab()
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


class PiCamera(Camera):
    """Raspberry Pi camera via picamera2 with manual (locked) exposure and white balance."""

    def __init__(self, cfg: dict):
        try:
            from picamera2 import Picamera2
        except ImportError as e:
            raise RuntimeError("picamera2 is not installed. On Raspberry Pi OS: "
                               "sudo apt install python3-picamera2 (and use a venv with "
                               "--system-site-packages).") from e
        self.cam = Picamera2()
        # "RGB888" in picamera2 produces a numpy array in B,G,R order, which is what OpenCV expects.
        conf = self.cam.create_still_configuration(main={"size": (int(cfg["width"]), int(cfg["height"])),
                                                         "format": "RGB888"})
        self.cam.configure(conf)
        controls = {
            "AeEnable": False,
            "ExposureTime": int(cfg["exposure_us"]),
            "AnalogueGain": float(cfg["analogue_gain"]),
            "AwbEnable": False,
            "ColourGains": tuple(cfg["colour_gains"]),
        }
        if cfg.get("lens_position") is not None:
            controls["AfMode"] = 0                       # manual focus
            controls["LensPosition"] = float(cfg["lens_position"])
        self.cam.set_controls(controls)
        self.cam.start()
        time.sleep(1.0)
        for _ in range(int(cfg["warmup_frames"])):
            self.cam.capture_array()

    def read(self):
        return self.cam.capture_array()

    def close(self):
        self.cam.stop()
        self.cam.close()


def open_camera(cfg: dict, override: str | None = None) -> Camera:
    """Open the camera named in the config, or an override like 'folder:data/images/test', 'usb:0', 'pi'."""
    ccfg = dict(cfg["camera"])
    kind = ccfg["type"]
    arg = None
    if override:
        kind, _, arg = override.partition(":")
        kind = {"pi": "picamera2", "picamera2": "picamera2", "usb": "usb", "folder": "folder"}.get(kind, kind)
    if kind == "folder":
        # A path typed on the command line is relative to where you run the command;
        # a path from the config file is relative to the config file.
        return FolderCamera(Path(arg) if arg else resolve_path(cfg, ccfg["folder"]))
    if kind == "usb":
        if arg:
            ccfg["device_index"] = int(arg)
        return UsbCamera(ccfg)
    if kind == "picamera2":
        return PiCamera(ccfg)
    raise ValueError(f"Unknown camera type {kind!r} (use picamera2, usb or folder)")
