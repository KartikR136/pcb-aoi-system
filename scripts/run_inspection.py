#!/usr/bin/env python3
"""Live inspection loop: capture -> inspect -> decide -> command the reject microcontroller.

    python scripts/run_inspection.py --config config/aoi_config.json                 # Pi camera, press ENTER per board
    python scripts/run_inspection.py --mode auto                                      # inspects whenever a board appears
    python scripts/run_inspection.py --camera folder:data/images --dry-run            # replay images, no hardware

Trigger modes
  key   press ENTER to inspect the board currently in the jig (default for a live camera)
  auto  watch the camera; when a board has been seen steadily for --settle frames it is inspected once,
        and the next inspection waits until the board has left (NO_BOARD for --settle frames)
  each  every frame is one board (default for folder replay)

Fail-safe rules
  * a frame that cannot be aligned is NO_BOARD: nothing is actuated (empty jig / board mid-move)
  * if the microcontroller does not acknowledge a REJECT, the board is flagged loudly (log + console)

Outputs
  logs/inspections.csv        timestamp, verdict, defects, processing and total latency
  logs/rejects/*.png          annotated image for every REJECT (and every NO_BOARD in key mode)
Ctrl+C stops the loop and prints a summary.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aoi import Inspector, load_config  # noqa: E402
from aoi.camera import FolderCamera, open_camera  # noqa: E402
from aoi.controller import ControllerError, RejectController  # noqa: E402
from aoi.viz import annotate  # noqa: E402

FIELDS = ["timestamp", "board", "result", "defects", "inliers", "align_ms", "process_ms", "latency_ms", "ack"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/aoi_config.json")
    ap.add_argument("--camera", default=None, help="override camera: pi | usb:0 | folder:path")
    ap.add_argument("--port", default=None, help="serial port (default from config)")
    ap.add_argument("--mode", choices=["key", "auto", "each"], default=None)
    ap.add_argument("--settle", type=int, default=3, help="auto mode: consecutive frames needed")
    ap.add_argument("--dry-run", action="store_true", help="do not open the serial port; print commands instead")
    ap.add_argument("--no-pass-signal", action="store_true", help="do not send 'P' for good boards")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--show", action="store_true", help="show the annotated result in a window")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many boards (0 = unlimited)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    insp = Inspector(cfg)
    for w in insp.warnings:
        print("WARNING:", w)

    cam = open_camera(cfg, args.camera)
    mode = args.mode or ("each" if isinstance(cam, FolderCamera) else "key")
    scfg = cfg["serial"]
    ctrl = RejectController(args.port or scfg["port"], scfg["baud"], scfg["timeout"], scfg["boot_delay"],
                            dry_run=args.dry_run)
    try:
        ctrl.open()
    except ControllerError as e:
        cam.close()
        sys.exit(f"Controller error: {e}\n(Use --dry-run to test without the microcontroller.)")

    logs = Path(args.logs)
    (logs / "rejects").mkdir(parents=True, exist_ok=True)
    log_path = logs / "inspections.csv"
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="", encoding="utf-8")
    log = csv.DictWriter(log_f, fieldnames=FIELDS)
    if new_log:
        log.writeheader()

    counts = {"PASS": 0, "REJECT": 0, "NO_BOARD": 0}
    latencies, n = [], 0
    present = False          # auto mode: a board is currently being handled
    run_ok, run_none = 0, 0  # auto mode: consecutive aligned / not-aligned frames
    print(f"Running in '{mode}' mode. Ctrl+C to stop.")
    try:
        while True:
            if mode == "key":
                input("Place board, press ENTER to inspect (Ctrl+C to quit)... ")
            t_cap = time.perf_counter()
            frame = cam.read()
            if frame is None:
                print("No more frames.")
                break

            if mode == "auto":
                # cheap presence check first, so we do not run the full checks on every frame
                _, _, ok = insp.aligner.align(frame)
                run_ok, run_none = (run_ok + 1, 0) if ok else (0, run_none + 1)
                if present and run_none >= args.settle:
                    present = False
                    print("  board removed")
                if present or run_ok < args.settle:
                    time.sleep(0.05)
                    continue
                present = True

            v = insp.inspect(frame)
            ack = ""
            if v.result == "REJECT":
                a = ctrl.reject()
                ack = "ok" if a.ok else "NO-ACK"
            elif v.result == "PASS" and not args.no_pass_signal:
                a = ctrl.passed()
                ack = "ok" if a.ok else "NO-ACK"
            latency = (time.perf_counter() - t_cap) * 1e3

            n += 1
            counts[v.result] += 1
            if v.result != "NO_BOARD" or mode == "key":
                latencies.append(latency)
            name = getattr(cam, "last_name", "") or f"board{n:05d}"
            log.writerow({"timestamp": datetime.now().isoformat(timespec="seconds"), "board": name,
                          "result": v.result,
                          "defects": "; ".join(f"{d['type']}:{d['name']}" for d in v.defects),
                          "inliers": v.meas.inliers, "align_ms": f"{v.meas.timings.get('align_ms', 0):.0f}",
                          "process_ms": f"{v.time_ms:.0f}", "latency_ms": f"{latency:.0f}", "ack": ack})
            log_f.flush()

            flag = "  !! NO ACK FROM MICROCONTROLLER" if ack == "NO-ACK" else ""
            print(f"[{n:04d}] {name:<20} {v.summary():<60} {latency:6.0f} ms{flag}")
            if v.result == "REJECT" or (v.result == "NO_BOARD" and mode == "key"):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(logs / "rejects" / f"{stamp}_{n:04d}_{v.result}.png"), annotate(insp, v))
            if args.show:
                cv2.imshow("AOI", cv2.resize(annotate(insp, v), None, fx=0.7, fy=0.7))
                cv2.waitKey(1)
            if args.limit and n >= args.limit:
                break
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cam.close()
        ctrl.close()
        log_f.close()
        cv2.destroyAllWindows()

    tot = counts["PASS"] + counts["REJECT"]
    print(f"\nBoards: {n}  PASS {counts['PASS']}  REJECT {counts['REJECT']}  NO_BOARD {counts['NO_BOARD']}")
    if tot:
        print(f"Reject rate: {100 * counts['REJECT'] / tot:.1f}%")
    if latencies:
        L = np.array(latencies)
        print(f"Latency capture->command (ms): mean {L.mean():.0f}  median {np.median(L):.0f}  "
              f"p95 {np.percentile(L, 95):.0f}  max {L.max():.0f}")
    print(f"Log: {log_path}")


if __name__ == "__main__":
    main()
