"""Placement learned from the real sessions of the user, on this machine only.

The engine records the numbers of the experts of one pass out of 16, never the text. Each session becomes a profile of counters and its record is deleted.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .activity import DECODE, Activity, ActivityError, merge, read_trace
from .i18n import tr
from .placement import Target, build_plan, evaluate
from .system import engine_path

EVERY = 16         # measured cost: 0.5 % of the speed, 5 % with all the passes
MIN_PASSES = 20    # of a session worth keeping
MAX_SESSIONS = 200
MIN_SESSIONS = 5
MAX_LOSS = 0.99    # for each of the sessions that check
MIN_GAIN = 1.03    # estimated on sessions that the placement never saw


def folder_of(root: str | Path, model: dict) -> Path:
    return Path(root) / "sessions" / model["fingerprint"][:12]


def recording(folder: Path) -> dict[str, str]:
    """Variables of a server that records its session. The engine creates one file per launch in the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    return {"LLAMA_EXPERT_TRACE": engine_path(folder), "LLAMA_EXPERT_TRACE_EVERY": str(EVERY), "LLAMA_EXPERT_TRACE_MAX_MIB": "256"}


def _running(path: Path) -> bool:
    """The engine names its files <time>-<process>.bin. Windows refuses by itself to delete an open file."""
    if os.name == "nt":
        return False
    try:
        os.kill(int(path.stem.rpartition("-")[2]), 0)
        return True
    except (ValueError, ProcessLookupError):
        return False
    except PermissionError:
        return True


def gather(folder: Path, model: dict, progress=print) -> int:
    """Turns the finished records into profiles. Returns the number of new sessions."""
    new = 0
    for trace in sorted(folder.glob("*.bin")):
        if _running(trace):
            continue
        try:
            a = read_trace(trace, model, max_passes=2000, meta={"name": "session", "every": EVERY})
        except ActivityError as e:  # empty, or cut before the first pass
            progress(tr(f"session {trace.stem} ignoree : {e}", f"session {trace.stem} ignored: {e}"))
            a = None
        try:
            trace.unlink()
        except PermissionError:
            continue  # the server still runs: next time
        if a and a.meta["passes"] >= MIN_PASSES:
            a.save(trace.with_suffix(".npz"))
            new += 1
    old = sorted(folder.glob("*.npz"))[:-MAX_SESSIONS]
    for f in old:
        f.unlink()
    return new


def sessions(folder: Path, model: dict) -> list[Activity]:
    """Oldest first."""
    out = []
    for f in sorted(folder.glob("*.npz")):
        try:
            a = Activity.load(f)
        except ActivityError:
            continue
        if a.model["fingerprint"] == model["fingerprint"]:
            out.append(a)
    return out


def mix(parts: list[Activity]) -> Activity:
    """A session counts as much as it was used."""
    return merge([(a, float(a.counts[DECODE].sum()) * a.meta.get("every", 1)) for a in parts])


def split(parts: list[Activity]) -> tuple[list[Activity], list[Activity]]:
    """The most recent sessions check the placement, the others make it."""
    n = max(2, len(parts) // 5)
    return parts[:-n], parts[-n:]


def choose(parts: list[Activity], general: Activity, size: np.ndarray, targets: list[Target]) -> tuple[Activity, str, float]:
    """Best of the general activity, of the sessions and of both in one context, on recent sessions that did not make them.

    One choice per context: with few sessions, the same placement can be faster in a large context and slower in a smaller one.
    Returns the activity (made with all the sessions), its name and the estimated speed of the experts, 1.0: like the general one."""
    if len(parts) < MIN_SESSIONS:
        return general, "general", 1.0
    train, check = split(parts)
    usages = [u for a in check if len(u := a.usage())]
    if not usages:
        return general, "general", 1.0

    def candidates(own: Activity) -> dict[str, Activity]:
        return {"general": general, "sessions": own, "both": merge([(general, 1.0), (own, 1.0)])}
    ms = {}
    for name, a in candidates(mix(train)).items():
        device = build_plan(a, size, targets).device
        ms[name] = np.array([evaluate(device, u, targets)["estimated_ms"] for u in usages])
    gains = {name: ms["general"] / x for name, x in ms.items()}
    good = [name for name, g in gains.items() if g.mean() >= MIN_GAIN and g.min() >= MAX_LOSS]
    if not good:
        return general, "general", 1.0
    best = max(good, key=lambda name: gains[name].mean())
    return candidates(mix(parts))[best], best, float(gains[best].mean())


def forget(folder: Path) -> None:
    for f in [*folder.glob("*.bin"), *folder.glob("*.npz")]:
        f.unlink()
