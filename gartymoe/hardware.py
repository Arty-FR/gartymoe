"""Devices seen by the engine, completed with nvidia-smi and the memory of the system."""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .i18n import tr
from .system import FLAGS, nvidia_driver, why_engine_failed, why_no_gpu

_DEVICE = re.compile(r"^\s+(\S+): (.+) \((\d+) MiB, (\d+) MiB free\)\s*$")


@dataclass
class Device:
    id: str          # name in the engine: CUDA0, RPC0, CPU
    name: str
    kind: str        # gpu, rpc or cpu
    total_mib: int
    free_mib: int
    uuid: str = ""
    pci: str = ""
    link: str = ""   # current PCIe link, e.g. "PCIe 3.0 x2"
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _run(cmd: list[str], timeout: float) -> str:
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, creationflags=FLAGS)
        return r.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def system_memory() -> tuple[int, int]:
    """Total and available memory in MiB."""
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "avail", "pt", "pa", "vt", "va", "ve")]
        s = Status()
        s.length = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.total >> 20, s.avail >> 20
    try:
        info = dict(re.findall(r"^(\w+):\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M))
        return int(info["MemTotal"]) >> 10, int(info["MemAvailable"]) >> 10
    except (OSError, KeyError):
        return 0, 0


def parse_devices(text: str) -> list[Device]:
    devices = []
    for line in text.splitlines():
        m = _DEVICE.match(line)
        if m:
            devices.append(Device(m[1], m[2], "rpc" if m[1].startswith("RPC") else "gpu", int(m[3]), int(m[4])))
    return devices


def parse_nvidia_smi(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 6 and f[1].startswith("GPU-"):
            rows.append({"name": f[0], "uuid": f[1], "pci": f[2], "total": f[3], "link": f"PCIe {f[4]}.0 x{f[5]}"})
    return rows


def attach_nvidia(devices: list[Device], rows: list[dict]) -> None:
    """The order of nvidia-smi is not the order of CUDA: match by name, and say when that is not enough."""
    for d in devices:
        if not d.id.startswith("CUDA"):
            continue
        same = [r for r in rows if r["name"] == d.name]
        if len(same) == 1:
            d.uuid, d.pci, d.link = same[0]["uuid"], same[0]["pci"], same[0]["link"]
        elif same:
            d.note = tr("plusieurs GPU identiques : identifiant materiel indetermine", "several identical GPUs: the hardware identifier is unknown")


def cpu_name() -> str:
    """The commercial name of the processor."""
    try:
        if os.name == "nt":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        else:
            name = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())[1]
        return " ".join(name.split()) or "CPU"
    except (OSError, TypeError):
        return "CPU"


def detect(server: str | Path, rpc: str = "") -> list[Device]:
    cmd = [str(server), *(["--rpc", rpc] if rpc else []), "--list-devices"]
    text = _run(cmd, 60)
    if "Available devices" not in text:
        try:
            code = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, creationflags=FLAGS).returncode
        except (OSError, subprocess.TimeoutExpired):
            code = None
        raise RuntimeError(why_engine_failed(code))
    devices = parse_devices(text)
    if not any(d.kind == "gpu" for d in devices):
        raise RuntimeError(why_no_gpu(nvidia_driver()))
    query = "name,uuid,pci.bus_id,memory.total,pcie.link.gen.max,pcie.link.width.current"
    attach_nvidia(devices, parse_nvidia_smi(_run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"], 15)))
    total, free = system_memory()
    devices.append(Device("CPU", cpu_name(), "cpu", total, free))
    return devices


class Monitor:
    """Load of the machine, for the PC that watches it. Read at most every two seconds."""

    def __init__(self):
        self.lock, self.when, self.value, self.times = threading.Lock(), 0.0, {}, self._cpu_times()

    @staticmethod
    def _cpu_times() -> tuple[int, int]:
        """(idle, total) since the start of the system."""
        if os.name == "nt":
            idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
            ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
            return idle.value, kernel.value + user.value  # the kernel time contains the idle time
        try:
            f = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
            return f[3] + f[4], sum(f)
        except (OSError, ValueError, IndexError):
            return 0, 0

    def read(self) -> dict:
        with self.lock:
            if time.monotonic() - self.when < 2 and self.value:
                return self.value
            before, self.times = self.times, self._cpu_times()
            total, free = system_memory()
            spent = self.times[1] - before[1]
            self.value = {"cpu": round(100 * (1 - (self.times[0] - before[0]) / spent)) if spent > 0 else 0, "ram_total": total, "ram_used": total - free, "gpus": parse_load(
                _run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits"], 10))}
            self.when = time.monotonic()
            return self.value


def parse_load(text: str) -> list[dict]:
    """A value that a card does not give is None."""
    def value(x):
        try:
            return round(float(x))
        except ValueError:
            return None
    rows = [[x.strip() for x in line.rsplit(",", 5)] for line in text.splitlines()]
    return [dict(zip(("name", "used", "total", "load", "temperature", "watts"), [f[0], *map(value, f[1:])])) for f in rows if len(f) == 6]
