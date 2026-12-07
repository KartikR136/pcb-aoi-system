#!/usr/bin/env python3
"""Exercise the reject microcontroller on its own, without the camera or vision code.

    python scripts/test_controller.py --port /dev/ttyACM0          # ping, then home / pass / reject
    python scripts/test_controller.py --port /dev/ttyACM0 --repeat 20   # latency over 20 reject commands
    python scripts/test_controller.py --list                        # show serial ports

Windows: --port COM3        Linux (Arduino): /dev/ttyACM0 or /dev/ttyUSB0        ESP32/Pico: /dev/ttyUSB0 / ttyACM0
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aoi.controller import ControllerError, RejectController  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between commands (servo travel time)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        from serial.tools import list_ports
        for p in list_ports.comports():
            print(f"{p.device:<16} {p.description}")
        return

    try:
        ctrl = RejectController(args.port, args.baud).open()
    except ControllerError as e:
        sys.exit(f"FAILED: {e}")
    print("Handshake OK (READY received)\n")
    try:
        for name, fn in (("HOME", ctrl.home), ("PASS", ctrl.passed)):
            a = fn()
            print(f"{name:<7} -> {'ok' if a.ok else 'NO ACK'}  ({a.ms:.1f} ms)")
            time.sleep(args.pause)
        times = []
        for i in range(args.repeat):
            a = ctrl.reject()
            times.append(a.ms)
            print(f"REJECT {i + 1:>2}/{args.repeat} -> {'ok' if a.ok else 'NO ACK'}  ({a.ms:.1f} ms)  "
                  "[buzzer + servo should fire]")
            time.sleep(args.pause)
        if len(times) > 1:
            t = np.array(times)
            print(f"\nACK latency: mean {t.mean():.1f} ms, max {t.max():.1f} ms")
    finally:
        ctrl.close()


if __name__ == "__main__":
    main()
