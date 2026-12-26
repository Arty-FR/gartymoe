"""Memory of a configuration on each device, computed by the engine without loading the model (llama-fit-params)."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .i18n import tr
from .system import FLAGS

# options of llama-server that the tool does not know, with their number of values
SERVER_ONLY = {"--host": 1, "--port": 1, "--metrics": 0, "--jinja": 0, "--parallel": 1, "--no-warmup": 0, "--spec-draft-n-max": 1, "--spec-draft-n-min": 1,
               "--spec-draft-p-min": 1, "--no-mmproj": 0, "--fit": 1, "--cache-ram": 1, "--alias": 1, "--api-key": 1, "-t": 1}


class MemoryError_(RuntimeError):
    pass


@dataclass
class Usage:
    model: int    # MiB, weights, experts of the placement included
    context: int  # KV cache and states
    compute: int

    @property
    def total(self) -> int:
        return self.model + self.context + self.compute


def tool_path(server: str | Path) -> Path:
    server = Path(server)
    return server.with_name("llama-fit-params" + server.suffix).resolve()


def estimate(config: Config, timeout: float = 120) -> dict[str, Usage]:
    """Main context plus MTP context, for each device of the engine and "Host"."""
    args, skip = [], 0
    for a in config.args:
        if skip:
            skip -= 1
        elif a in SERVER_ONLY:
            skip = SERVER_ONLY[a]
        else:
            args.append(a)
    exe = tool_path(config.server)
    if not exe.is_file():
        raise MemoryError_(tr(f"outil absent : {exe}", f"missing tool: {exe}"))
    r = subprocess.run([str(exe), *args, "--fit-print", "on"], env={**os.environ, **config.env}, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, creationflags=FLAGS)
    out = {}
    for line in r.stdout.decode("utf-8", "replace").splitlines():
        f = line.split()
        if len(f) == 4 and all(x.isdigit() for x in f[1:]):
            u, name = Usage(*map(int, f[1:])), f[0].removeprefix("MTP:")
            old = out.get(name, Usage(0, 0, 0))
            out[name] = Usage(old.model + u.model, old.context + u.context, old.compute + u.compute)
    if r.returncode or not out:
        errors = [x for x in r.stderr.decode("utf-8", "replace").splitlines() if " E " in x or "error" in x.lower()]
        raise MemoryError_(tr("estimation impossible : ", "the estimate failed: ") + (errors[0] if errors else f"code {r.returncode}"))
    return out
