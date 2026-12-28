"""Access from the local network: Windows blocks the server until a rule of its firewall allows it. Nothing to do on the other systems."""
from __future__ import annotations

import ctypes
import ipaddress
import os
import subprocess
from ctypes import wintypes
from pathlib import Path

from .system import FLAGS, WINDOWS

RULE = "GartyMoE"
# a VPN gives one of these addresses to its devices, they never come from the internet (the last one: Tailscale)
VPN = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10")]
POLICY = r"SYSTEM\CurrentControlSet\Services\SharedAccess\Parameters\FirewallPolicy"
NARROW = ("LA4", "LA6", "IF", "IFType", "RPort", "Svc", "LUAuth", "RMAuth", "RUAuth", "AppPkgId", "Security", "LUOwn")  # rules for special cases


def read_rules() -> list[str]:
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, POLICY + r"\FirewallRules") as k:
        return [str(winreg.EnumValue(k, i)[1]) for i in range(winreg.QueryInfoKey(k)[1])]


def enabled() -> bool:
    """The firewall of the private networks."""
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, POLICY + r"\StandardProfile") as k:
        return winreg.QueryValueEx(k, "EnableFirewall")[0] != 0


def has_port(ranges: list[str], port: int) -> bool:
    for r in ranges:
        first, _, last = r.partition("-")
        if first.isdecimal() and int(first) <= port <= int(last if last.isdecimal() else first):
            return True
    return False


def covers_vpn(addresses: list[str]) -> bool:
    nets = []
    for a in addresses:
        try:
            nets.append(ipaddress.ip_network(a))
        except ValueError:
            pass  # LocalSubnet, or a range
    return all(any(v.version == n.version and v.subnet_of(n) for n in nets) for v in VPN)


def verdict(rules: list[str], port: int, program: str, vpn: bool = False) -> tuple[bool, bool]:
    """(allowed, blocked) for the devices of a private network, and for those of a VPN if asked. A rule that blocks wins over the others."""
    allowed = blocked = False
    path = os.path.normcase(program)
    for rule in rules:
        f: dict[str, list[str]] = {}
        for part in rule.split("|"):
            name, found, value = part.partition("=")
            if found:
                f.setdefault("LPort" if name.startswith("LPort") else name, []).append(value)
        if f.get("Dir") != ["In"] or f.get("Active") != ["TRUE"] or f.get("Protocol", ["6"]) != ["6"] or "Private" not in f.get("Profile", ["Private"]):
            continue
        if "App" in f and os.path.normcase(os.path.expandvars(f["App"][0])) != path or "LPort" in f and not has_port(f["LPort"], port) or any(n in f for n in NARROW):
            continue
        if f.get("Action") == ["Block"]:
            blocked = True
        elif f.get("Action") == ["Allow"] and ("App" in f or "LPort" in f):
            allowed |= "LocalSubnet" in f.get("RA4", []) and (not vpn or covers_vpn(f["RA4"])) or not ("RA4" in f or "RA6" in f)
    return allowed, blocked


def state(port: int, program: str, vpn: bool = False) -> tuple[bool, bool]:
    if not WINDOWS:
        return True, False
    try:
        return verdict(read_rules(), port, program, vpn) if enabled() else (True, False)
    except OSError:
        return True, False  # unreadable: do not bother the user


def command(port: int | str, program: str, blocked: bool, known: bool, vpn: bool = False) -> tuple[str, str]:
    """(program, arguments) that allow the port, or several separated by commas, only from the local network and the VPN if asked. The older rules that would remain are removed."""
    remote = ",".join(["localsubnet", *(str(n) for n in VPN if vpn)])
    add = f'advfirewall firewall add rule name="{RULE}" dir=in action=allow protocol=TCP localport={port} profile=private remoteip={remote}'
    folder = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    netsh, before = str(folder / "netsh.exe"), []
    if known:
        before.append(f'"{netsh}" advfirewall firewall delete rule name="{RULE}"')
    if blocked:
        before.append(f'"{netsh}" advfirewall firewall delete rule name=all dir=in program="{program}"')
    return (str(folder / "cmd.exe"), "/d /s /c \"" + " & ".join([*before, f'"{netsh}" {add}']) + "\"") if before else (netsh, add)


def run_as_admin(program: str, arguments: str) -> bool:
    """Windows asks the user first. False if the answer is no."""
    class Info(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("fMask", wintypes.ULONG), ("hwnd", wintypes.HWND), ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR),
                    ("lpParameters", wintypes.LPCWSTR), ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE), ("lpIDList", ctypes.c_void_p),
                    ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY), ("dwHotKey", wintypes.DWORD), ("hIcon", wintypes.HANDLE), ("hProcess", wintypes.HANDLE)]
    info = Info(fMask=0x40, lpVerb="runas", lpFile=program, lpParameters=arguments, nShow=0)  # 0x40: keep the process, to wait for it
    info.cbSize = ctypes.sizeof(info)
    if not ctypes.WinDLL("shell32").ShellExecuteExW(ctypes.byref(info)):
        return False
    kernel = ctypes.WinDLL("kernel32")
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.WaitForSingleObject(info.hProcess, 20000)
    kernel.CloseHandle(info.hProcess)
    return True


def allow(port: int, program: str, *others: tuple[int, str], vpn: bool = False) -> bool:
    """The other devices of the local network can reach these ports. Windows asks for an authorization only if a rule is missing.
    others: more (port, program), all in one rule, because a new rule replaces the older one.
    vpn: also the devices of a VPN. Without it, a rule that lets them in is replaced."""
    if not WINDOWS:
        return True
    targets = [(port, program), *others]
    states = [state(*t, vpn) for t in targets]
    try:
        mine = [r for r in read_rules() if f"|Name={RULE}|" in r]
    except OSError:
        return True  # unreadable: do not bother the user
    if all(s == (True, False) for s in states) and (vpn or not any(covers_vpn([p[4:] for p in r.split("|") if p.startswith("RA4=")]) for r in mine)):
        return True
    blocked = next((t[1] for t, s in zip(targets, states) if s[1]), "")
    if not run_as_admin(*command(",".join(str(p) for p in dict.fromkeys(t[0] for t in targets)), blocked or program, bool(blocked), bool(mine), vpn)):
        return False
    return all(state(*t, vpn) == (True, False) for t in targets)


def public_network(address: str) -> bool:
    """Windows treats this network as a public place: the rule of the private networks does not apply. Takes a second."""
    if not WINDOWS or not address:
        return False
    query = f"(Get-NetConnectionProfile -InterfaceIndex (Get-NetIPAddress -IPAddress {address}).InterfaceIndex).NetworkCategory"
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", query], stdin=subprocess.DEVNULL, capture_output=True, timeout=20, creationflags=FLAGS)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.stdout.strip() == b"Public"
