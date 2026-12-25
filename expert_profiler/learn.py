"""Placement learned from the real sessions of the user, on this machine only.

The engine records the numbers of the experts of one pass out of 16, never the text. Each session becomes a profile of counters and its record is deleted.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .activity import DECODE, Activity, ActivityError, merge, read_trace
from .placement import Target, build_plan, evaluate

EVERY = 16         # measured cost: 0.5 % of the speed, 5 % with all the passes
MIN_PASSES = 20    # of a session worth keeping
MAX_SESSIONS = 200
MAX_LOSS = 0.99    # in any context
MIN_GAIN = 1.03    # estimated on sessions that the placement never saw


def folder_of(root: str | Path, model: dict) -> Path:
    return Path(root) / "sessions" / model["fingerprint"][:12]


def recording(folder: Path) -> dict[str, str]:
    """Variables of a server that records its session. The engine creates one file per launch in the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    return {"LLAMA_EXPERT_TRACE": str(folder.resolve()), "LLAMA_EXPERT_TRACE_EVERY": str(EVERY), "LLAMA_EXPERT_TRACE_MAX_MIB": "256"}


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
            progress(f"session {trace.stem} ignoree : {e}")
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
    n = max(1, len(parts) // 5)
    return parts[:-n], parts[-n:]


def choose(parts: list[Activity], general: Activity, size: np.ndarray, targets: list[list[Target]]) -> tuple[Activity, str, list[float]] | None:
    """Best of the general activity, of the sessions and of both, on the sessions that did not make them. targets: one list per context.

    Returns the activity (made with all the sessions), its name and the estimated speed of the experts in each context, 1.0: like the general one.
    None without enough sessions."""
    if len(parts) < 5:
        return None
    train, check = split(parts)
    usage = mix(check).usage()
    if len(usage) == 0:
        return None

    def candidates(own: Activity) -> dict[str, Activity]:
        return {"general": general, "sessions": own, "both": merge([(general, 1.0), (own, 1.0)])}
    ms = {name: np.array([evaluate(build_plan(a, size, t).device, usage, t)["estimated_ms"] for t in targets]) for name, a in candidates(mix(train)).items()}
    # measured with 5 sessions alone: +9 % in one context, -6 % in another. The context is not chosen yet, so no candidate may lose anywhere
    safe = [name for name in ms if float((ms["general"] / ms[name]).min()) >= MAX_LOSS]
    best = min(safe, key=lambda name: float(np.log(ms[name]).mean()))
    gains = ms["general"] / ms[best]
    if float(np.exp(np.log(gains).mean())) < MIN_GAIN:
        best, gains = "general", np.ones(len(targets))
    return candidates(mix(parts))[best], best, gains.tolist()


def forget(folder: Path) -> None:
    for f in [*folder.glob("*.bin"), *folder.glob("*.npz")]:
        f.unlink()
