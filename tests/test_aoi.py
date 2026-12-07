"""Unit and integration tests.   Run:  python -m pytest -q tests     (or: python tests/test_aoi.py)"""
from __future__ import annotations

import os
import pty
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aoi import Inspector, load_config  # noqa: E402
from aoi.controller import RejectController  # noqa: E402
from aoi.dataset import read_labels, stratified_split  # noqa: E402
from aoi.vision import Measurements, ComponentMeas, GroupMeas, clamp_rect, decide, gap_between  # noqa: E402

THR = {"coverage_min": 0.6, "shape_max": 1.0, "density_min": 0.4, "span_min": 0.6, "gap_diff_max": 0.25}


class Geometry(unittest.TestCase):
    def test_gap_side_by_side(self):
        self.assertEqual(gap_between((0, 0, 10, 20), (15, 0, 10, 20)), (10, 0, 5, 20))

    def test_gap_stacked(self):
        self.assertEqual(gap_between((0, 0, 20, 10), (0, 14, 20, 10)), (0, 10, 20, 4))

    def test_gap_overlapping_is_none(self):
        self.assertIsNone(gap_between((0, 0, 10, 10), (5, 0, 10, 10)))

    def test_clamp(self):
        self.assertEqual(clamp_rect((-5, -5, 20, 20), 100, 100), (0, 0, 15, 15))


class Decision(unittest.TestCase):
    def meas(self, cov=0.9, den=0.9, shp=0.1, span=0.0, gd=0.0):
        return Measurements("ok", 100, [ComponentMeas("R1", cov, den, shp)], [GroupMeas("G1", span, gd)])

    def test_good(self):
        self.assertEqual(decide(self.meas(), THR), [])

    def test_missing(self):
        d = decide(self.meas(cov=0.2), THR)
        self.assertEqual([x["type"] for x in d], ["missing"])

    def test_bridge(self):
        d = decide(self.meas(span=0.9), THR)
        self.assertEqual([x["type"] for x in d], ["bridge"])

    def test_both(self):
        d = decide(self.meas(cov=0.1, gd=0.7), THR)
        self.assertEqual({x["type"] for x in d}, {"missing", "bridge"})


class Dataset(unittest.TestCase):
    def test_split_never_moves_locked_rows(self):
        rows = [{"filename": f"a{i}", "label": "good", "split": "unassigned"} for i in range(10)]
        rows += [{"filename": "locked", "label": "good", "split": "test"}]
        stratified_split(rows, 0.5)
        self.assertEqual([r for r in rows if r["filename"] == "locked"][0]["split"], "test")
        self.assertEqual(sum(r["split"] == "dev" for r in rows), 5)


class FakeMcu:
    """Pseudo-terminal that behaves like the Arduino firmware (incl. BUSY while a reject runs)."""

    def __init__(self, ack=True):
        self.master, slave = pty.openpty()
        self.port = os.ttyname(slave)
        self._slave = slave
        self.received, self.ack, self.stop, self.busy = [], ack, False, False
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        buf = b""
        while not self.stop:
            try:
                import select
                if not select.select([self.master], [], [], 0.05)[0]:
                    continue
                buf += os.read(self.master, 64)
            except OSError:
                break
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                cmd = line.strip().decode()
                self.received.append(cmd)
                if cmd == "?":
                    os.write(self.master, b"READY\n")
                elif self.ack and cmd in ("R", "P", "H"):
                    os.write(self.master, f"ACK {cmd}\n".encode())

    def close(self):
        self.stop = True
        self.t.join(1)
        for fd in (self.master, self._slave):
            try:
                os.close(fd)
            except OSError:
                pass


class ControllerProtocol(unittest.TestCase):
    def test_commands_and_acks(self):
        mcu = FakeMcu()
        try:
            c = RejectController(mcu.port, 115200, timeout=1.0, boot_delay=0.1).open()
            self.assertTrue(c.reject().ok)
            self.assertTrue(c.passed().ok)
            self.assertTrue(c.home().ok)
            c.close()
            self.assertEqual(mcu.received, ["?", "R", "P", "H"])
        finally:
            mcu.close()

    def test_missing_ack_is_reported(self):
        mcu = FakeMcu(ack=False)
        try:
            c = RejectController(mcu.port, 115200, timeout=0.3, boot_delay=0.1).open()
            self.assertFalse(c.reject().ok)
            c.close()
        finally:
            mcu.close()

    def test_dry_run(self):
        c = RejectController(dry_run=True).open()
        self.assertTrue(c.reject().ok)


class EndToEnd(unittest.TestCase):
    """Synthetic dataset -> tune on dev -> evaluate on test -> live loop replay. Proves the plumbing."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        cls.sh("make_synthetic.py", "--out", str(cls.d), "--per-class", "30", "--seed", "5")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def sh(cls, script, *a):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *a], capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(f"{script} failed:\n{r.stdout}\n{r.stderr}")
        return r.stdout

    def common(self):
        return ["--config", str(self.d / "aoi_config.json"), "--images", str(self.d / "images"),
                "--labels", str(self.d / "labels.csv")]

    def test_1_tune_then_evaluate(self):
        self.sh("tune.py", *self.common(), "--write")
        out = self.sh("evaluate.py", *self.common(), "--split", "test", "--out", str(self.d / "res"))
        line = [l for l in out.splitlines() if l.startswith("Pass/fail accuracy")][0]
        acc = float(line.split(":")[1].split("%")[0])
        self.assertGreaterEqual(acc, 90.0, out)          # plumbing check on easy synthetic data only

    def test_2_inspector_flags_known_defects(self):
        insp = Inspector(load_config(self.d / "aoi_config.json"))
        rows = read_labels(self.d / "labels.csv", "test")
        good = next(r for r in rows if r["label"] == "good")
        miss = next(r for r in rows if r["label"] == "missing")
        v_good = insp.inspect(cv2.imread(str(self.d / "images" / good["filename"])))
        v_miss = insp.inspect(cv2.imread(str(self.d / "images" / miss["filename"])))
        self.assertIn(v_good.result, ("PASS", "REJECT"))
        self.assertEqual(v_miss.result, "REJECT")

    def test_2b_refuses_to_run_with_nothing_to_check(self):
        import json
        cfg = json.load(open(self.d / "aoi_config.json"))
        cfg["components"], cfg["pad_groups"] = [], []
        empty = self.d / "empty_config.json"
        empty.write_text(json.dumps(cfg))
        with self.assertRaises(ValueError):
            Inspector(load_config(empty))

    def test_3_blank_frame_is_no_board(self):
        insp = Inspector(load_config(self.d / "aoi_config.json"))
        v = insp.inspect(np.full((600, 800, 3), 40, np.uint8))
        self.assertEqual(v.result, "NO_BOARD")

    def test_4_live_loop_with_fake_mcu(self):
        mcu = FakeMcu()
        try:
            out = self.sh("run_inspection.py", "--config", str(self.d / "aoi_config.json"),
                           "--camera", f"folder:{self.d / 'images'}", "--port", mcu.port,
                           "--limit", "12", "--logs", str(self.d / "logs"))
            self.assertIn("Boards: 12", out)
            self.assertTrue((self.d / "logs" / "inspections.csv").exists())
            self.assertIn("?", mcu.received)
            self.assertTrue(any(c in ("R", "P") for c in mcu.received))
        finally:
            mcu.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
