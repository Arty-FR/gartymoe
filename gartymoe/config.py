"""Launch configuration of llama-server: import of a BAT file, checks, export to BAT and shell. Unknown options are kept as they are."""
from __future__ import annotations

import json
import ntpath
import os
import re
import shlex
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .gguf import GGUFError, first_part, split_files
from .i18n import tr

ACCESS = ("--api-key", "--api-key-file")
ACCESS_ENV = ("LLAMA_API_KEY", "LLAMA_ARG_HOST")
ENV_PREFIXES = ("LLAMA_", "GGML_", "CUDA_")
PLACEMENT_ENV = ("LLAMA_EXPERT_TIERS", "LLAMA_EXPERT_TIER_SPLIT", "LLAMA_EXPERT_TIER2_RPC", "LLAMA_EXPERT_TIER2_CPU", "LLAMA_EXPERT_RPC_CACHE_MIB",
                 "LLAMA_EXPERT_RPC_CACHE_POLICY", "LLAMA_EXPERT_PLACEMENT", "LLAMA_EXPERT_PARALLEL")
ALIASES = {"--model": "-m", "--gpu-layers": "-ngl", "--n-gpu-layers": "-ngl", "-c": "--ctx-size", "-dev": "--device", "-ts": "--tensor-split", "-sm": "--split-mode",
           "--override-tensor": "-ot", "--cache-type-k": "-ctk", "--cache-type-v": "-ctv", "--batch-size": "-b", "--ubatch-size": "-ub", "--threads": "-t", "-cram": "--cache-ram"}


class ConfigError(ValueError):
    pass


@dataclass
class Config:
    server: str
    args: list[str]
    env: dict[str, str] = field(default_factory=dict)
    cwd: str = ""

    def get(self, name: str, default: str = "") -> str:
        name = ALIASES.get(name, name)
        for i in range(len(self.args) - 1, -1, -1):  # the last one wins, as in llama.cpp
            if ALIASES.get(self.args[i], self.args[i]) == name:
                return self.args[i + 1] if i + 1 < len(self.args) else default
        return default

    def set(self, name: str, value: str | None) -> None:
        """Replace an option with a value, None removes it."""
        key, out, i, done = ALIASES.get(name, name), [], 0, value is None
        while i < len(self.args):
            if ALIASES.get(self.args[i], self.args[i]) == key:
                if not done:
                    out += [self.args[i], value]
                    done = True
                i += 2
                continue
            out.append(self.args[i])
            i += 1
        self.args = out if done else out + [name, value]

    def copy(self) -> "Config":
        return Config(self.server, list(self.args), dict(self.env), self.cwd)

    def close_access(self) -> None:
        """Only this machine, without a key: for the servers that the application starts for itself."""
        for name in ACCESS:
            self.set(name, None)
        for name in ACCESS_ENV:
            self.env.pop(name, None)
        self.set("--host", "127.0.0.1")
        self.set("--port", self.get("--port") or "8080")  # written, so that the launcher can change it

    def environment(self) -> dict[str, str]:
        """Environment of the process: settings of another shell must not leak in the run."""
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("LLAMA_EXPERT", "LLAMA_MOE", "LLAMA_QSA", "LLAMA_KPOOL", "GGML_SCHED_ASYNC", "GGML_CUDA_FA_QUANT"))}
        env.update({k: v for k, v in self.env.items() if v})
        return env

    def use_placement(self, path: str, devices: list[str], offload: bool = False) -> None:
        """offload: a GPU computes the experts of the system memory for the large batches, the reading of a prompt."""
        for k in PLACEMENT_ENV:
            self.env.pop(k, None)
        self.env["LLAMA_EXPERT_PLACEMENT"] = path
        old = [d for d in self.get("--device").split(",") if d]
        split = dict(zip(old, self.get("--tensor-split").split(",")))
        gpus = [d for d in devices if d != "CPU"]
        self.set("--device", ",".join(gpus))
        rpc = self.get("--rpc")
        if rpc:  # the engine reads the options in order: the remote devices must exist before --device names them
            self.set("--rpc", None)
            i = self.args.index("--device")
            self.args[i:i] = ["--rpc", rpc]
        if split:
            # a remote device never takes dense layers
            self.set("--tensor-split", ",".join("0" if d.startswith("RPC") else split.get(d, "0") for d in gpus))
        if not any(d.startswith("RPC") for d in gpus):
            self.set("--rpc", None)
        self.args = [a for a in self.args if a not in ("--op-offload", "--no-op-offload")]
        if "CPU" in devices and not offload:
            self.args.append("--no-op-offload")  # the experts in system memory must stay on the CPU

    def use_first_part(self) -> "Config":
        model = self.get("-m")
        if model and first_part(model) != model:
            self.set("-m", first_part(model))
        return self

    def problems(self) -> list[str]:
        out = []
        if not Path(self.server).is_file():
            out.append(tr(f"executable introuvable : {self.server}", f"program not found: {self.server}"))
        model = self.get("-m")
        if not model:
            out.append(tr("aucun modele (-m)", "no model (-m)"))
        elif not Path(model).is_file():
            out.append(tr(f"modele introuvable : {model}", f"model not found: {model}"))
        else:
            try:
                split_files(Path(model))
            except GGUFError as e:
                out.append(str(e))
        devices, split = self.get("--device"), self.get("--tensor-split")
        if devices and split and len(devices.split(",")) != len(split.split(",")):
            out.append(tr("--device et --tensor-split n'ont pas le meme nombre de valeurs", "--device and --tensor-split do not have the same number of values"))
        if "RPC" in devices and not self.get("--rpc"):
            out.append(tr("un peripherique RPC est demande sans --rpc", "an RPC device is asked for without --rpc"))
        for name in ("LLAMA_EXPERT_PLACEMENT", "LLAMA_EXPERT_TIERS"):
            if self.env.get(name) and not Path(self.env[name]).is_file():
                out.append(tr(f"{name} : fichier introuvable : {self.env[name]}", f"{name}: file not found: {self.env[name]}"))
        if self.get("--host") == "0.0.0.0" and not self.env.get("LLAMA_API_KEY") and not any(self.get(name) for name in ACCESS):
            out.append(tr("le serveur est ouvert a tout le reseau sans cle (--host 0.0.0.0)", "the server is open to the whole network without a key (--host 0.0.0.0)"))
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"format": "moe-config", "version": 1, **asdict(self)}, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path)
        if path.suffix.lower() in (".bat", ".cmd"):
            return read_bat(path).use_first_part()
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("format") != "moe-config" or d.get("version") != 1:
            raise ConfigError(tr(f"{path} : configuration de version inconnue", f"{path}: configuration of an unknown version"))
        return cls(d["server"], d["args"], d["env"], d["cwd"]).use_first_part()

    def to_bat(self) -> str:
        def q(s: str) -> str:
            s = s.replace("%", "%%")
            return f'"{s}"' if not s or re.search(r'[\s&|<>^(),;=!\[\]$]', s) else s
        lines = ["@echo off", "chcp 65001 >nul", "setlocal"]  # cmd reads the next lines in UTF-8
        if self.cwd:
            lines.append(f'cd /d "{self.cwd}" || exit /b 1')
        lines += [""] + [f'set "{k}={v.replace("%", "%%")}"' for k, v in self.env.items()] + [""]
        groups: list[list[str]] = []
        for a in self.args:
            if a.startswith("-") and not re.fullmatch(r"-\d+(\.\d+)?", a) or not groups:
                groups.append([])
            groups[-1].append(q(a))
        lines += [" ^\r\n  ".join([f'"{self.server}"'] + [" ".join(g) for g in groups]), "", "exit /b %ERRORLEVEL%", ""]
        return "\r\n".join(lines)

    def to_shell(self) -> str:
        lines = ["#!/bin/sh", "set -e"]
        if self.cwd:
            lines.append(f"cd {shlex.quote(self.cwd)}")
        lines += [f"export {k}={shlex.quote(v)}" for k, v in self.env.items()]
        return "\n".join(lines + ["exec " + " \\\n  ".join(shlex.quote(a) for a in [self.server, *self.args]), ""])


def _split(line: str) -> list[str]:
    """Split a Windows command line: only the double quotes group."""
    out, cur, quoted, started = [], "", False, False
    for ch in line:
        if ch == '"':
            quoted, started = not quoted, True
        elif ch.isspace() and not quoted:
            if started:
                out.append(cur)
            cur, started = "", False
        else:
            cur, started = cur + ch, True
    return out + [cur] if started else out


def read_bat(path: str | Path) -> Config:
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", "replace")
    text = re.sub(r"[ \t]*\^\r?\n[ \t]*", " ", text)
    env, cwd, command = {}, "", None

    def expand(s: str) -> str:
        s = re.sub(r"%(\w+)%", lambda m: env.get(m[1], os.environ.get(m[1], "")), s.replace("%~dp0", str(Path(path).resolve().parent) + os.sep))
        return s.replace("%%", "%")
    for line in (x.strip() for x in text.splitlines()):
        m = re.match(r'@?set\s+(?:"([^=]+)=(.*)"|([^=\s]+)=(.*))\s*$', line, re.I)
        if m:
            env[m[1] or m[3]] = expand(m[2] if m[1] else m[4])
            continue
        m = re.match(r'@?cd\s+(?:/d\s+)?(?:"([^"]+)"|(\S+))', line, re.I)
        if m:
            cwd = expand(m[1] or m[2])
            continue
        words = _split(expand(line.lstrip("@")))
        if words and re.search(r"llama-server(\.exe)?$", words[0], re.I):
            if command:
                raise ConfigError(tr(f"{path} : plusieurs lancements de llama-server", f"{path}: llama-server is started several times"))
            command = words
    if not command:
        raise ConfigError(tr(f"{path} : aucun lancement de llama-server", f"{path}: llama-server is not started"))
    # a BAT can also be read on Linux: C:\ is an absolute path there too
    server = command[0] if os.path.isabs(command[0]) or ntpath.isabs(command[0]) or not cwd else os.path.join(cwd, command[0])
    return Config(server, command[1:], {k: v for k, v in env.items() if k.upper().startswith(ENV_PREFIXES)}, cwd)


def start(config: Config, log=None) -> subprocess.Popen:
    """log: file for the output. Without it, on Windows, the server gets its own window, as with a launcher."""
    if log is None and os.name == "nt":
        return subprocess.Popen([config.server, *config.args], cwd=config.cwd or None, env=config.environment(), creationflags=subprocess.CREATE_NEW_CONSOLE)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    return subprocess.Popen([config.server, *config.args], cwd=config.cwd or None, env=config.environment(), stdin=subprocess.DEVNULL,
                            stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
