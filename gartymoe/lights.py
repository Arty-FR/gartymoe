"""Experts that light up, kept on the PC of the server for another PC that watches. Only numbers of experts, never the text."""
from __future__ import annotations

import base64
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .activity import TRACE_HEADER, ActivityError, trace_header, trace_records

MAX_CELLS = 1 << 20


class Lights:
    def __init__(self, shape: tuple[int, int], devices: list[str] | None = None, device: np.ndarray | None = None):
        self.shape, self.devices, self.device = shape, devices or [], device
        self.counts, self.last, self.lock = np.zeros(shape, np.uint64), np.zeros(shape, np.int64), threading.Lock()

    def add(self, table: np.ndarray) -> None:
        with self.lock:
            self.counts += table
            self.last[table > 0] = time.perf_counter_ns()  # monotonic only moves every 15 ms on Windows

    def follow(self, trace: Path, model: dict, alive: Callable[[], bool]) -> None:
        """Reads the trace written by the server until it stops, then erases it."""
        def body():
            pos = 0
            try:
                while alive():
                    more = False
                    if trace.exists():
                        with open(trace, "rb") as f:
                            if not pos:
                                head = f.read(TRACE_HEADER)
                                if len(head) == TRACE_HEADER:
                                    trace_header(head, model)
                                    pos = TRACE_HEADER
                            if pos:
                                f.seek(pos)
                                data, end = f.read(4 << 20), 0
                                for end, *_, table in trace_records(data, 0, model["n_layer"], model["n_expert"]):
                                    self.add(table[:self.shape[0]])
                                pos, more = pos + end, end > 1 << 20
                    if not more:
                        time.sleep(0.2)
            except (ActivityError, OSError):
                pass
            for _ in range(20):  # the server can still hold it
                try:
                    trace.unlink(missing_ok=True)
                    return
                except OSError:
                    time.sleep(0.5)
        threading.Thread(target=body, daemon=True).start()

    def since(self, when: int) -> dict:
        """What lit up after this instant of the clock of this PC. The colors of the devices come with the first answer."""
        with self.lock:
            now, lit = time.perf_counter_ns(), self.last > when
            top = np.maximum(self.counts.max(1, keepdims=True), 1).astype(np.float64)
            out = {"now": now, "shape": list(self.shape), "lit": encode(np.packbits(lit)), "use": encode((255 * np.sqrt(self.counts / top)).astype(np.uint8)), "total": int(self.counts.sum())}
        if not when and self.device is not None:
            out.update(devices=self.devices, device=encode(self.device.astype(np.uint8)))
        return out


def encode(a: np.ndarray) -> str:
    return base64.b64encode(a.tobytes()).decode()


class Picture:
    """The same grid, on the PC that watches."""
    def __init__(self):
        self.when, self.glow, self.use, self.device, self.devices, self.total = 0, None, None, None, [], 0

    def receive(self, d: dict) -> None:
        """ValueError if the answer makes no sense."""
        rows, columns = (int(x) for x in d["shape"])
        if not (0 < rows and 0 < columns and rows * columns <= MAX_CELLS):
            raise ValueError("shape")

        def table(text):
            return np.frombuffer(base64.b64decode(text), np.uint8).reshape(rows, columns)
        lit = np.unpackbits(np.frombuffer(base64.b64decode(d["lit"]), np.uint8))[:rows * columns].reshape(rows, columns)
        if self.glow is None or self.glow.shape != (rows, columns):
            self.glow, self.device = np.zeros((rows, columns), np.float32), None
        self.glow *= 0.55
        self.glow[self.glow < 0.03] = 0
        if self.when:  # the first answer holds everything since the start
            self.glow[lit > 0] = 1
        if "device" in d:
            self.device, self.devices = table(d["device"]).astype(np.int16), [str(x) for x in d["devices"]]
        self.use, self.total, self.when = table(d["use"]), int(d["total"]), int(d["now"])
