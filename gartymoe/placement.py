"""Placement plan: activity + device budgets and costs -> one device per expert."""
from __future__ import annotations

import csv
import heapq
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .activity import DECODE, Activity
from .i18n import tr

FORMAT, VERSION = "moe-plan", 1
# measured on one machine, only a starting point: fixed_ms, expert_ms
DEFAULT_COSTS = {"gpu": (0.05, 0.006), "cpu": (0.08, 0.06), "rpc": (1.1, 0.05)}


class PlacementError(ValueError):
    pass


@dataclass
class Target:
    """A device that receives experts. The costs are for one layer of one pass: fixed_ms if at least one expert is used, plus expert_ms for each."""
    id: str
    budget_mib: float
    fixed_ms: float
    expert_ms: float


@dataclass
class Plan:
    model: dict
    devices: list[str]
    device: np.ndarray  # [layer, expert] -> index in devices
    meta: dict

    def save(self, path: str | Path) -> None:
        body = {"format": FORMAT, "version": VERSION, "model": self.model, "devices": self.devices, "meta": self.meta, "layers": self.device.tolist()}
        Path(path).write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Plan":
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            if d["format"] != FORMAT or d["version"] != VERSION:
                raise PlacementError(tr(f"{path} : plan de version inconnue", f"{path}: plan of an unknown version"))
            plan = cls(d["model"], d["devices"], np.array(d["layers"], np.int16), d["meta"])
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as e:
            raise PlacementError(tr(f"{path} : plan illisible ({e})", f"{path}: unreadable plan ({e})")) from e
        plan.check()
        return plan

    def check(self) -> None:
        shape = (self.model["n_layer"] - self.model["n_auxiliary"], self.model["n_expert"])
        if self.device.shape != shape or self.device.min() < 0 or self.device.max() >= len(self.devices):
            raise PlacementError(tr("plan incoherent avec le modele", "the plan does not match the model"))

    def export_engine(self, path: str | Path) -> None:
        """File read by the engine through LLAMA_EXPERT_PLACEMENT."""
        self.check()
        lines = ["moe-placement,1", f"model,{self.model['arch']},{self.model['n_layer']},{self.model['n_expert']}", "devices," + ",".join(self.devices)]
        lines += [f"layer,{il}," + ",".join(map(str, row)) for il, row in enumerate(self.device.tolist())]
        Path(path).write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def read_legacy_tiers(path: str | Path, model: dict, split: list[int], devices: list[str]) -> Plan:
    """CSV layer,expert,rank,tier,count with a fixed number of experts per tier."""
    n_layer, n_expert = model["n_layer"] - model["n_auxiliary"], model["n_expert"]
    if len(split) != len(devices) or sum(split) != n_expert:
        raise PlacementError(tr("la repartition doit donner un nombre d'experts par peripherique", "the split must give a number of experts for each device"))
    device = np.full((n_layer, n_expert), -1, np.int16)
    limits = np.cumsum(split)
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            il, expert, rank = int(r["layer"]), int(r["expert"]), int(r["rank"])
            if il < n_layer:
                device[il, expert] = int(np.searchsorted(limits, rank))
    if (device < 0).any():
        raise PlacementError(tr(f"{path} : experts manquants", f"{path}: missing experts"))
    return Plan(model, devices, device, {"source": "legacy-csv", "split": split})


def layer_ms(counts: np.ndarray, targets: list[Target], parallel: bool = True) -> np.ndarray:
    """counts [..., device]: experts used on each device. The devices work at the same time; the sum has a small weight because the host queues them one after the other."""
    fixed = np.array([t.fixed_ms for t in targets], np.float32)
    each = np.array([t.expert_ms for t in targets], np.float32)
    ms = (counts > 0) * fixed + counts * each
    return ms.max(-1) + 0.1 * ms.sum(-1) if parallel else ms.sum(-1)


def evaluate(device: np.ndarray, usage: np.ndarray, targets: list[Target], parallel: bool = True) -> dict:
    """Replay of the passes [pass, layer, expert]."""
    counts = np.stack([(usage & (device == d)).sum(-1) for d in range(len(targets))], -1).astype(np.float32)
    total = counts.sum()
    return {
        "estimated_ms": float(layer_ms(counts, targets, parallel).sum(1).mean()),
        "layers_used_per_pass": {t.id: float((counts[..., d] > 0).sum(1).mean()) for d, t in enumerate(targets)},
        "share_of_activations": {t.id: float(counts[..., d].sum() / total) for d, t in enumerate(targets)},
    }


def by_frequency(activity: Activity, expert_bytes: np.ndarray, targets: list[Target]) -> np.ndarray:
    """The same number of experts per layer on each device, most used first (method of the first version)."""
    freq = activity.counts[DECODE]
    order = np.argsort(-freq.astype(np.float64), axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    limits = []
    left = activity.n_expert
    for t in targets[:-1]:
        n = min(left, int(t.budget_mib * 2**20 // expert_bytes.sum()))
        limits.append((limits[-1] if limits else 0) + n)
        left -= n
    return np.searchsorted(np.array(limits), rank, side="right").astype(np.int16)


def optimize(activity: Activity, expert_bytes: np.ndarray, targets: list[Target], usage: np.ndarray | None = None, max_passes: int = 1500, seed: int = 0) -> np.ndarray:
    """Greedy: all the experts start on the last target (the slowest, it must hold what is left), then the move with the best gain per byte is applied
    until the budgets are full. A pass costs the slowest of its devices, so an expert is worth moving if it frees whole passes, not only if it is frequent."""
    if usage is None:
        usage = activity.usage()
    if len(usage) == 0:
        raise PlacementError(tr("aucune passe de generation dans le profil", "no generation pass in the profile"))
    if len(usage) > max_passes:
        usage = usage[np.sort(np.random.default_rng(seed).choice(len(usage), max_passes, replace=False))]
    n_pass, n_layer, n_expert = usage.shape
    slow = len(targets) - 1
    device = np.full((n_layer, n_expert), slow, np.int16)
    free = np.array([t.budget_mib * 2**20 for t in targets])
    if expert_bytes.sum() * n_expert > free.sum():
        raise PlacementError(tr(f"il manque {(expert_bytes.sum() * n_expert - free.sum()) / 2**20:.0f} Mio pour placer tous les experts", f"{(expert_bytes.sum() * n_expert - free.sum()) / 2**20:.0f} MiB missing to place all the experts"))
    freq = activity.counts[DECODE] + activity.counts[1 - DECODE] * 0.01
    freq = freq / max(1.0, freq.sum())
    use = [usage[:, il].astype(np.float32) for il in range(n_layer)]
    counts = [np.zeros((n_pass, len(targets)), np.float32) for _ in range(n_layer)]
    for il in range(n_layer):
        counts[il][:, slow] = use[il].sum(1)

    def best(il: int, d: int):
        """Best expert of the slow target to move to d: gain per byte."""
        ids = np.flatnonzero(device[il] == slow)
        if len(ids) == 0:
            return None
        ids = ids[np.argsort(-freq[il, ids], kind="stable")[:48]]
        c = np.repeat(counts[il][:, None, :], len(ids), 1)
        u = use[il][:, ids]
        c[..., slow] -= u
        c[..., d] += u
        gain = layer_ms(counts[il], targets).mean() - layer_ms(c, targets).mean(0) + 1e-3 * freq[il, ids]
        k = int(np.argmax(gain))
        return float(gain[k] / expert_bytes[il]), int(ids[k])

    dense = expert_bytes == 0  # layers without experts
    device[dense] = 0

    # fastest device first: the budget of the next one only matters for the experts that did not fit
    for d in range(slow):
        heap = []
        for il in np.flatnonzero(~dense).tolist():
            b = best(il, d)
            if b:
                heapq.heappush(heap, (-b[0], il, b[1]))
        while heap:
            _, il, expert = heapq.heappop(heap)
            if free[d] < expert_bytes[il]:
                continue
            device[il, expert] = d
            free[d] -= expert_bytes[il]
            u = use[il][:, expert]
            counts[il][:, slow] -= u
            counts[il][:, d] += u
            b = best(il, d)
            if b:
                heapq.heappush(heap, (-b[0], il, b[1]))
    if (device == slow).astype(np.float64).sum(1) @ expert_bytes > targets[slow].budget_mib * 2**20:
        raise PlacementError(tr(f"{targets[slow].id} ne peut pas recevoir les experts restants", f"{targets[slow].id} cannot hold the remaining experts"))
    return device


def device_mib(device: np.ndarray, expert_bytes: np.ndarray, n: int) -> list[float]:
    return [float((device == d).sum(1) @ expert_bytes / 2**20) for d in range(n)]


def build_plan(activity: Activity, expert_bytes: np.ndarray, targets: list[Target], **kw) -> Plan:
    device = optimize(activity, expert_bytes, targets, **kw)
    return Plan(activity.model, [t.id for t in targets], device, {"targets": [asdict(t) for t in targets], "activity": activity.meta})
