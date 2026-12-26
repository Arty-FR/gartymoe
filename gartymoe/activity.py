"""Activity profile: which experts a workload uses, independent of the hardware."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .i18n import tr

FORMAT, VERSION = "moe-activity", 1
PREFILL, DECODE = 0, 1
TRACE_HEADER = 24


class ActivityError(ValueError):
    pass


@dataclass
class Activity:
    """counts[phase, layer, expert] covers all the passes, used[pass, layer, expert / 8] only a sample of them."""
    model: dict
    counts: np.ndarray
    used: np.ndarray
    phase: np.ndarray    # of each sampled pass
    tokens: np.ndarray   # of each sampled pass
    group: np.ndarray    # request of each sampled pass
    meta: dict
    by_request: np.ndarray | None = None  # [request, phase, layer, expert], only right after the reading of a trace

    @property
    def n_layer(self) -> int:
        return self.counts.shape[1]

    @property
    def n_expert(self) -> int:
        return self.counts.shape[2]

    def request_counts(self, first: int, last: int) -> np.ndarray:
        return self.by_request[first:last].sum(0)

    def usage(self, phase: int | None = DECODE, groups=None) -> np.ndarray:
        """bool [pass, layer, expert] of the sampled passes."""
        keep = np.ones(len(self.phase), bool)
        if phase is not None:
            keep &= self.phase == phase
        if groups is not None:
            keep &= np.isin(self.group, groups)
        return np.unpackbits(self.used[keep], axis=2, count=self.n_expert, bitorder="little").astype(bool)

    def save(self, path: str | Path) -> None:
        header = {"format": FORMAT, "version": VERSION, "model": self.model, "meta": self.meta}
        with open(path, "wb") as f:
            np.savez_compressed(f, header=np.frombuffer(json.dumps(header, ensure_ascii=False).encode(), np.uint8), counts=self.counts,
                                used=self.used, phase=self.phase, tokens=self.tokens, group=self.group)

    @classmethod
    def load(cls, path: str | Path) -> "Activity":
        try:
            with np.load(path, allow_pickle=False) as z:
                header = json.loads(z["header"].tobytes())
                if header.get("format") != FORMAT or header.get("version") != VERSION:
                    raise ActivityError(tr(f"{path} : profil d'activite de version inconnue", f"{path}: activity profile of an unknown version"))
                return cls(header["model"], z["counts"], z["used"], z["phase"], z["tokens"], z["group"], header["meta"])
        except (OSError, KeyError, ValueError) as e:
            if isinstance(e, ActivityError):
                raise
            raise ActivityError(tr(f"{path} : profil d'activite illisible ({e})", f"{path}: unreadable activity profile ({e})")) from e


class _Builder:
    def __init__(self, n_layer: int, n_expert: int, max_passes: int):
        self.counts = np.zeros((2, n_layer, n_expert), np.uint64)
        self.max_passes = max_passes
        self.rows: list[tuple[np.ndarray, int, int, int]] = []
        self.step, self.seen = 1, 0
        self.requests: list[np.ndarray] = []

    def add(self, table: np.ndarray, phase: int, tokens: int, group: int) -> None:
        """table: activations [layer, expert] of one pass."""
        while len(self.requests) <= group:
            self.requests.append(np.zeros(self.counts.shape, np.uint64))
        self.requests[group][phase] += table.astype(np.uint64)
        if self.seen % self.step == 0:
            self.rows.append((np.packbits(table > 0, axis=1, bitorder="little"), phase, tokens, group))
            if len(self.rows) >= 2 * self.max_passes:  # regular sampling, whatever the length of the trace
                self.rows = self.rows[::2]
                self.step *= 2
        self.seen += 1

    def finish(self, model: dict, meta: dict) -> Activity:
        if not self.rows:
            raise ActivityError(tr("aucune passe du modele principal dans la trace", "no pass of the main model in the trace"))
        used, phase, tokens, group = zip(*self.rows)
        by_request = np.stack(self.requests)
        return Activity(model, by_request.sum(0), np.stack(used), np.array(phase, np.uint8), np.array(tokens, np.uint16), np.array(group, np.uint32),
                        {**meta, "passes": self.seen, "sample_step": self.step}, by_request)


def trace_header(data: bytes, model: dict, name: str = "trace") -> None:
    if data[:8] != b"MOETRACE" or len(data) < TRACE_HEADER:
        raise ActivityError(tr(f"{name} : ce n'est pas une trace d'experts", f"{name}: not a trace of experts"))
    version, n_layer_all, n_expert, _ = struct.unpack_from("<4I", data, 8)
    if version != 1:
        raise ActivityError(tr(f"{name} : version de trace {version} inconnue", f"{name}: unknown trace version {version}"))
    if n_layer_all != model["n_layer"] or n_expert != model["n_expert"]:
        raise ActivityError(tr(f"{name} : la trace vient d'un autre modele", f"{name}: the trace comes from another model"))


def trace_records(data: bytes, pos: int, n_layer_all: int, n_expert: int):
    """Yields (end, n_tokens, n_outputs, first position, activations [layer, expert]). A record that is not complete yet is left for the next call."""
    while pos + 4 <= len(data):
        size, = struct.unpack_from("<I", data, pos)
        end = pos + 4 + size
        if end > len(data):
            return
        _, n_tokens, n_outputs, n_layers, first, _ = struct.unpack_from("<4HiI", data, pos + 4)
        p = pos + 20
        table = np.zeros((n_layer_all, n_expert), np.uint32)
        for _ in range(n_layers):
            il, rows, n_used = struct.unpack_from("<3H", data, p)
            ids = np.frombuffer(data, "<u2", rows * n_used, p + 6)
            p += 6 + 2 * rows * n_used
            if il >= n_layer_all or (len(ids) and ids.max() >= n_expert):
                raise ActivityError(tr("trace d'experts : enregistrement invalide", "trace of experts: invalid record"))
            table[il] += np.bincount(ids, minlength=n_expert).astype(np.uint32)
        yield end, n_tokens, n_outputs, first, table
        pos = end


def read_trace(path: str | Path, model: dict, max_passes: int = 6000, meta: dict | None = None) -> Activity:
    """Binary trace of LLAMA_EXPERT_TRACE. The format is described in src/llama-moe-trace.h."""
    data = Path(path).read_bytes()
    trace_header(data, model, str(path))
    n_main = model["n_layer"] - model["n_auxiliary"]
    out = _Builder(n_main, model["n_expert"], max_passes)
    auxiliary = np.zeros((model["n_auxiliary"], model["n_expert"]), np.uint64)
    group, last = -1, None
    for _, n_tokens, n_outputs, first, table in trace_records(data, TRACE_HEADER, model["n_layer"], model["n_expert"]):
        if not table[:n_main].any():  # MTP context
            auxiliary += table[n_main:].astype(np.uint64)
            continue
        if last is None or first == 0 or first < last - 64:
            group += 1
        last = first
        phase = DECODE if n_outputs == n_tokens else PREFILL
        out.add(table[:n_main], phase, n_tokens, group)
    return out.finish(model, {"source": "trace", **(meta or {}), "auxiliary_counts": auxiliary.tolist()})


def read_legacy_csv(path: str | Path, model: dict, max_passes: int = 6000) -> Activity:
    """Trace of LLAMA_EXPERT_PROFILE (layer,expert,count). It has no phase and no request: small passes are taken as generation."""
    n_main, n_expert, n_used = model["n_layer"] - model["n_auxiliary"], model["n_expert"], model["n_expert_used"]
    with open(path, "rb") as f:
        if f.readline().strip() != b"layer,expert,count":
            raise ActivityError(tr(f"{path} : en-tete CSV inattendu", f"{path}: unexpected CSV header"))
        text = f.read()
    text = text[:text.rfind(b"\n") + 1]
    v = np.array(text.replace(b"\r", b"").replace(b"\n", b",").rstrip(b",").split(b","), dtype=np.int64).reshape(-1, 3)
    v = v[v[:, 0] < n_main]
    if len(v) == 0 or v.min() < 0 or v[:, 1].max() >= n_expert:
        raise ActivityError(tr(f"{path} : contenu incompatible avec le modele", f"{path}: the content does not match the model"))
    # the old profiler writes the same block several times (one per view of the tensor): keep the first one
    block = np.cumsum(np.r_[True, (np.diff(v[:, 0]) != 0) | (np.diff(v[:, 1]) <= 0)]) - 1
    layer = v[np.r_[True, np.diff(block) > 0], 0]
    v = v[np.r_[True, np.diff(layer) != 0][block]]
    starts = np.flatnonzero(np.r_[True, np.diff(v[:, 0]) < 0])
    out = _Builder(n_main, n_expert, max_passes)
    for a, b in zip(starts, np.r_[starts[1:], len(v)]):
        block = v[a:b]
        table = np.zeros((n_main, n_expert), np.uint32)
        np.add.at(table, (block[:, 0], block[:, 1]), block[:, 2].astype(np.uint32))
        tokens = int(table[0].sum()) // n_used
        out.add(table, DECODE if tokens <= 4 else PREFILL, tokens, 0)
    result = out.finish(model, {"source": "legacy-csv"})
    # no request in this format: 12 contiguous parts, so that a placement can still be checked on unseen data
    result.group = (np.arange(len(result.group)) * 12 // len(result.group)).astype(np.uint32)
    return result


def merge(parts: list[tuple[Activity, float]], max_passes: int = 6000) -> Activity:
    """Weighted mix of activities. The weight is the share of the tokens, whatever the length of each profile."""
    if not parts or sum(w for _, w in parts) <= 0 or any(w < 0 for _, w in parts):
        raise ActivityError(tr("poids invalides", "invalid weights"))
    first = parts[0][0]
    if any(a.model["fingerprint"] != first.model["fingerprint"] for a, _ in parts):
        raise ActivityError(tr("les profils viennent de modeles differents", "the profiles come from different models"))
    total = sum(w for _, w in parts)
    counts = np.zeros(first.counts.shape, np.float64)
    picks, offset = [], 0
    rng = np.random.default_rng(0)
    limit = min(max_passes, min(int(len(a.phase) * total / w) for a, w in parts if w > 0))
    for a, w in parts:
        if w == 0:
            continue
        counts += a.counts / max(1.0, float(a.counts.sum())) * (w / total) * 1e9
        n = max(1, min(len(a.phase), round(limit * w / total)))
        idx = np.sort(rng.choice(len(a.phase), n, replace=False))
        picks.append((a.used[idx], a.phase[idx], a.tokens[idx], a.group[idx] + offset))
        offset += int(a.group.max()) + 1
    used, phase, tokens, group = (np.concatenate(x) for x in zip(*picks))
    return Activity(first.model, np.round(counts).astype(np.uint64), used, phase, tokens, group,
                    {"source": "merge", "parts": [{"weight": w / total, "source": a.meta.get("name", a.meta.get("source"))} for a, w in parts]})
