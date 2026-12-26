"""Devices seen by the engine, completed with nvidia-smi and the memory of the system."""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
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
