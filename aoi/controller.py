"""Serial link from the Raspberry Pi to the reject microcontroller (Arduino / ESP32 / Pico).

Protocol (ASCII, newline terminated, 115200 baud by default)
------------------------------------------------------------
    Pi -> MCU      MCU -> Pi        meaning
    "?\\n"          "READY\\n"        handshake / ping
    "R\\n"          "ACK R\\n"        REJECT: sound buzzer, swing servo to the reject bin, return home
    "P\\n"          "ACK P\\n"        PASS: green LED / short beep (optional)
    "H\\n"          "ACK H\\n"        send the servo to its home position

The MCU replies "ACK x" as soon as it has *received* the command (before the servo finishes
moving), so the measured round-trip is communication latency, not mechanical travel time.
Use dry_run=True to develop without any hardware attached.
"""
from __future__ import annotations

import time
from dataclasses import dataclass


class ControllerError(RuntimeError):
    pass


@dataclass
class Ack:
    ok: bool
    reply: str
    ms: float


class RejectController:
    def __init__(self, port: str | None = None, baud: int = 115200, timeout: float = 1.0,
                 boot_delay: float = 2.0, dry_run: bool = False, wait_ack: bool = True):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self.boot_delay = boot_delay
        self.dry_run = dry_run
        self.wait_ack = wait_ack
        self.ser = None

    # ---- lifecycle -------------------------------------------------------------------
    def open(self, handshake: bool = True) -> "RejectController":
        if self.dry_run:
            print("[controller] dry-run: no serial port opened")
            return self
        try:
            import serial
        except ImportError as e:  # pragma: no cover
            raise ControllerError("pyserial is not installed (pip install pyserial)") from e
        if not self.port:
            raise ControllerError("No serial port given")
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=self.timeout, write_timeout=self.timeout)
        except serial.SerialException as e:
            raise ControllerError(f"Cannot open {self.port}: {e}") from e
        time.sleep(self.boot_delay)           # Arduino boards reset when the port opens
        self.ser.reset_input_buffer()
        if handshake and not self.ping():
            self.close()
            raise ControllerError(
                f"No READY reply from the microcontroller on {self.port} @ {self.baud}. "
                "Check the port name, baud rate and that the firmware is flashed.")
        return self

    def close(self):
        if self.ser is not None:
            try:
                self.ser.close()
            finally:
                self.ser = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    # ---- commands --------------------------------------------------------------------
    def _send(self, cmd: str, expect: str) -> Ack:
        if self.dry_run:
            print(f"[controller] dry-run -> {cmd}")
            return Ack(True, "DRY-RUN", 0.0)
        if self.ser is None:
            raise ControllerError("Controller is not open")
        t0 = time.perf_counter()
        self.ser.write((cmd + "\n").encode("ascii"))
        self.ser.flush()
        if not self.wait_ack:
            return Ack(True, "", (time.perf_counter() - t0) * 1e3)
        deadline = t0 + self.timeout
        while time.perf_counter() < deadline:
            line = self.ser.readline().decode("ascii", errors="ignore").strip()
            if line.startswith(expect):
                return Ack(True, line, (time.perf_counter() - t0) * 1e3)
        return Ack(False, "", (time.perf_counter() - t0) * 1e3)

    def ping(self) -> bool:
        return self._send("?", "READY").ok

    def reject(self) -> Ack:
        return self._send("R", "ACK R")

    def passed(self) -> Ack:
        return self._send("P", "ACK P")

    def home(self) -> Ack:
        return self._send("H", "ACK H")
