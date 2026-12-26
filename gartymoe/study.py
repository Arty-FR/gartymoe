"""Influence of the language, the topic, the activity and the length of the prompt on the experts, from a full factorial set of prompts."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import session
from .activity import DECODE, Activity, read_trace
from .config import Config
from .i18n import tr
from .placement import Target, evaluate, optimize
from .system import engine_path

STUDIES = Path(__file__).with_name("studies")
TOP = 64  # experts of a layer compared between two groups


def load(name: str | Path) -> dict:
    path = STUDIES / f"{name}.json" if (STUDIES / f"{name}.json").is_file() else Path(name)
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("format") != "moe-study" or d.get("version") != 1:
        raise session.SessionError(tr(f"{path} : etude de version inconnue", f"{path}: study of an unknown version"))
    return d


def record(config: Config, model: dict, study: dict, folder: str | Path, n_predict: int | None = None, progress=print) -> None:
    """Writes <name>.npz (one group per prompt) and <name>-etude.json (factors, speed and answers)."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    trace = folder / "trace.bin"
    trace.unlink(missing_ok=True)
    config = config.copy()
    config.env.update({"LLAMA_EXPERT_TRACE": engine_path(trace), "LLAMA_EXPERT_TRACE_MAX_MIB": "2048"})
    rows = []
    with session.server(config, folder / f"{study['name']}.log") as port:
        for i, item in enumerate(study["items"]):
            r = session.generate(port, item["prompt"], n_predict or study["n_predict"])
            t = r["timings"]
            rows.append({**item, "answer": r["content"], "prompt_n": t["prompt_n"], "predicted_n": t["predicted_n"], "tokens_per_second": t["predicted_per_second"]})
            progress(f"[{i + 1}/{len(study['items'])}] {' '.join(str(item[f]) for f in study['factors'])}: {t['predicted_n']} tokens")
        time.sleep(1.5)  # the trace is flushed every second
        session._post(port, "/completion", {"prompt": "a", "n_predict": 1, "cache_prompt": False})
    activity = read_trace(trace, model, max_passes=200000)
    trace.unlink()
    keep = activity.group < len(rows)
    activity = Activity(model, activity.request_counts(0, len(rows)), activity.used[keep], activity.phase[keep], activity.tokens[keep], activity.group[keep], {"source": "study", "name": study["name"]})
    if len(np.unique(activity.group)) != len(rows):
        raise session.SessionError(tr(f"{len(np.unique(activity.group))} requetes dans la trace au lieu de {len(rows)}", f"{len(np.unique(activity.group))} requests in the trace instead of {len(rows)}"))
    activity.save(folder / f"{study['name']}.npz")
    (folder / f"{study['name']}-etude.json").write_text(json.dumps({**study, "items": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


def frequencies(usage: np.ndarray, group: np.ndarray, n: int) -> np.ndarray:
    """[prompt, layer, expert]: share of the uses of each layer."""
    f = np.stack([usage[group == g].sum(0) for g in range(n)]).astype(np.float64)
    return f / np.maximum(f.sum(-1, keepdims=True), 1)


def variance_shares(x: np.ndarray, factors: dict[str, np.ndarray]) -> dict[str, float]:
    """x [prompt, feature]. Share of the variance of the main effect of each factor, for a balanced set."""
    x = x - x.mean(0)
    total = (x**2).sum()
    return {name: float(sum((labels == v).sum() * (x[labels == v].mean(0)**2).sum() for v in np.unique(labels)) / total) for name, labels in factors.items()}


def permutation(x: np.ndarray, factors: dict[str, np.ndarray], name: str, n: int = 500, seed: int = 0) -> tuple[float, float]:
    """Share expected by chance and p-value: the labels are exchanged only between prompts that are equal for all the other factors."""
    rng = np.random.default_rng(seed)
    labels = factors[name]
    blocks = {}
    for i in range(len(labels)):
        blocks.setdefault(tuple(v[i] for k, v in factors.items() if k != name), []).append(i)
    real = variance_shares(x, {name: labels})[name]
    chance = np.empty(n)
    for k in range(n):
        mixed = labels.copy()
        for b in blocks.values():
            mixed[b] = labels[rng.permutation(b)]
        chance[k] = variance_shares(x, {name: mixed})[name]
    return float(chance.mean()), float((1 + (chance >= real).sum()) / (n + 1))


def divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon, 0..1, for each layer."""
    m = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        def kl(a):
            return np.nan_to_num(a * np.log2(a / m)).sum(-1)
        return (kl(p) + kl(q)) / 2


def overlap(p: np.ndarray, q: np.ndarray, top: int = TOP) -> np.ndarray:
    """Share of the top experts of a layer that are common to both."""
    a, b = (np.argsort(-x, axis=-1, kind="stable")[:, :top] for x in (p, q))
    return np.array([len(np.intersect1d(x, y)) / top for x, y in zip(a, b)])


def coactivation(usage: np.ndarray, layer: int) -> np.ndarray:
    """log2 of the pairs used in the same pass against independent experts."""
    u = usage[:, layer].astype(np.float32)
    n, f = len(u), u.mean(0)
    return np.log2((u.T @ u / n + 1 / n) / (np.outer(f, f) + 1 / n))


def analyse(activity: Activity, study: dict, targets: list[Target] | None = None, expert_bytes: np.ndarray | None = None, permutations: int = 500) -> dict:
    items = study["items"]
    factors = {f: np.array([i[f] for i in items]) for f in study["factors"]}
    keep = activity.phase == DECODE
    usage, group = activity.usage(DECODE), activity.group[keep]
    freq = frequencies(usage, group, len(items))
    x = np.sqrt(freq)  # Hellinger: comparable for the rare and the frequent experts
    flat = x.reshape(len(x), -1)
    out = {"prompts": len(items), "passes": int(keep.sum()), "effects": {}, "layers": {}}
    shares = variance_shares(flat, factors)
    for name in factors:
        chance, p = permutation(flat, factors, name, permutations)
        out["effects"][name] = {"share": shares[name], "chance": chance, "p": p}
    out["residual"] = 1 - sum(shares.values())
    for il in range(x.shape[1]):
        out["layers"][il] = variance_shares(x[:, il], factors)

    main = study["factors"][0]
    values = list(dict.fromkeys(factors[main].tolist()))
    pick = {v: np.isin(group, np.flatnonzero(factors[main] == v)) for v in values}

    def profile(rows: np.ndarray) -> np.ndarray:
        f = usage[rows].sum(0).astype(np.float64)
        return f / f.sum(-1, keepdims=True)
    # noise: two halves of the same passes, in blocks of 16
    index = np.arange(len(usage)) // 16 % 2
    whole = {v: profile(pick[v]) for v in values}
    halves = {v: [profile(pick[v] & (index == h)) for h in (0, 1)] for v in values}
    out["pairs"] = {f"{a}-{b}": {"overlap": float(overlap(whole[a], whole[b]).mean()), "divergence": float(divergence(whole[a], whole[b]).mean())}
                    for i, a in enumerate(values) for b in values[i + 1:]}
    out["noise"] = {v: {"overlap": float(overlap(*halves[v]).mean()), "divergence": float(divergence(*halves[v]).mean())} for v in values}

    # coactivation: are the pairs of one language the pairs of the others?
    same, other = [], []
    for il in range(0, usage.shape[1], 4):
        often = np.argsort(-usage[:, il].sum(0))[:TOP]
        tri = np.triu_indices(TOP, 1)
        m = {(v, h): coactivation(usage[pick[v] & (index == h)], il)[np.ix_(often, often)][tri] for v in values for h in (0, 1)}
        same += [np.corrcoef(m[v, 0], m[v, 1])[0, 1] for v in values]
        other += [np.corrcoef(m[a, 0], m[b, 1])[0, 1] for a in values for b in values if a != b]
    out["coactivation"] = {"same": float(np.mean(same)), "other": float(np.mean(other))}

    if targets:
        out["placement"] = placements(activity, usage, group, factors, main, values, targets, expert_bytes)
    return out


def placements(activity: Activity, usage: np.ndarray, group: np.ndarray, factors: dict, main: str, values: list, targets: list[Target], expert_bytes: np.ndarray) -> dict:
    """Specialised against general placement on a topic that was not used to compute them, with the same amount of data for both."""
    rng, rows = np.random.default_rng(0), {v: {"specialised": [], "general": [], "other": []} for v in values}
    topics = np.unique(factors["topic"])
    slow = targets[-1].id

    def plan(keep: np.ndarray) -> np.ndarray:
        ids = np.flatnonzero(keep)
        ids = np.sort(rng.choice(ids, min(len(ids), 1200), replace=False))
        u = usage[ids]
        counts = np.zeros_like(activity.counts)
        counts[DECODE] = u.sum(0)
        return optimize(Activity(activity.model, counts, activity.used[:1], activity.phase[:1], activity.tokens[:1], activity.group[:1], {}), expert_bytes, targets, usage=u)
    for t in topics:
        train = np.isin(group, np.flatnonzero(factors["topic"] != t))
        general = plan(train)
        own = {v: plan(train & np.isin(group, np.flatnonzero(factors[main] == v))) for v in values}
        for i, v in enumerate(values):
            test = usage[np.isin(group, np.flatnonzero((factors[main] == v) & (factors["topic"] == t)))]
            for name, device in (("specialised", own[v]), ("general", general), ("other", own[values[(i + 1) % len(values)]])):
                rows[v][name].append(evaluate(device, test, targets)["layers_used_per_pass"][slow])
    return {v: {k: float(np.mean(x)) for k, x in r.items()} for v, r in rows.items()}
