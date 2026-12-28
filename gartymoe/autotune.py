"""GartyMoE: finds the server settings and the placement for a model, a machine and the goals of the user.

The memory of a candidate is computed by the engine without loading the model, so only the candidates that fit are measured.
The search tunes the settings that do not depend on each other one after the other, then walks along the contexts, and keeps the speed/context Pareto front.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import platform
import re
import shlex
import socket
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

from . import learn, session
from .activity import DECODE, Activity
from .config import Config
from .gguf import Model, read_model
from .hardware import Device
from .i18n import tr
from .memory import MemoryError_, estimate
from .placement import DEFAULT_COSTS, Plan, PlacementError, Target, build_plan, device_mib, evaluate
from .system import FLAGS, Launched, engine_path, open_script

FORMAT, VERSION = "expertflow-results", 1
CONTEXTS = [32768, 65536, 131072, 196608, 262144, 393216, 524288, 655360, 786432, 1048576]
# number of measured candidates, tokens per prompt, prompts
NOISE = 1.03  # a setting must gain more than the noise of the measures
LEVELS = {"rapide": (5, 128, 3), "approfondi": (12, 192, 5), "exhaustif": (30, 256, 5)}
# engine options that change neither the weights nor the KV cache types
ENGINE = {"LLAMA_EXPERT_PARTIAL_SUM": "1", "GGML_SCHED_ASYNC_COPIES": "1", "LLAMA_QSA_GATHER": "1024", "LLAMA_KPOOL_CHUNK": "16384"}


# sizes of the batches that read a prompt, the largest that fits is used. The large ones read much faster: the attention is computed in parts, which
# keeps its memory small, and a GPU computes the experts of the system memory. The small one keeps them on the CPU
UBATCHES, SMALL_UBATCH, QSA_CHUNK = (512, 256, 128, 32), 32, 32
READ, WRITE = 2048, 512  # tokens of a typical exchange, to compare settings that trade the reading for the writing


LAUNCHER = ".bat" if os.name == "nt" else ".sh"


PROCESS_MIB = 4608     # system memory of the server besides the experts and the prompt cache, measured after a conversation of 40 turns:
                       # programs, CUDA, requests, tensors read on demand, 32 context checkpoints
PROMPT_CACHE_MIB = 8192  # default of llama-server


class AutotuneError(RuntimeError):
    pass


@dataclass
class Goals:
    balance: float = 0.0                 # 0: speed, 1: context
    min_context: int = 0
    max_context: int = 0                 # 0: the context of the model
    min_speed: float = 0.0               # tokens per second
    vram_limit_mib: dict[str, int] = field(default_factory=dict)  # per device, default: the free memory
    vram_margin_mib: int = 450           # left free on each GPU: display, allocator, small variations
    ram_limit_mib: int = 0               # for the experts and the server, 0: the available memory less a reserve
    ram_reserve_mib: int = 4096          # left to the system and the other programs
    use_rpc: bool = True
    level: str = "rapide"

    def check(self) -> None:
        if not 0 <= self.balance <= 1:
            raise AutotuneError(tr("le curseur doit etre entre 0 (vitesse) et 1 (contexte)", "the cursor must be between 0 (speed) and 1 (context)"))
        if self.level not in LEVELS:
            raise AutotuneError(tr(f"niveau inconnu : {self.level} (choix : {', '.join(LEVELS)})", f"unknown level: {self.level} (choices: {', '.join(LEVELS)})"))
        if self.max_context and self.min_context > self.max_context:
            raise AutotuneError(tr("le contexte minimum depasse le contexte maximum", "the minimum context is larger than the maximum context"))


@dataclass
class Candidate:
    context: int
    ubatch: int = UBATCHES[0]
    draft: int = 2    # tokens drafted by the MTP module, 0: off
    threads: int = 4

    @property
    def fast_reading(self) -> bool:
        return self.ubatch > SMALL_UBATCH

    def key(self) -> str:
        return f"c{self.context}-ub{self.ubatch}-d{self.draft}-t{self.threads}"


@dataclass
class Result:
    candidate: Candidate
    status: str                          # ok, memory, crash or unstable
    speed: float = 0.0                   # tokens per second
    ms_per_pass: float = 0.0
    prompt_speed: float = 0.0
    peak_mib: dict[str, int] = field(default_factory=dict)
    experts_mib: dict[str, int] = field(default_factory=dict)
    layers_used: dict[str, float] = field(default_factory=dict)
    detail: str = ""
    launcher: str = ""
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def pace(self) -> float:
        """Tokens written per second in a typical exchange, with the time to read the prompt."""
        return WRITE / (WRITE / self.speed + READ / self.prompt_speed) if self.speed and self.prompt_speed else self.speed


def pareto(results: list[Result]) -> list[Result]:
    """The results that no other one beats in both speed and context, by context. The settings of a same context are compared with the reading."""
    best, out, same = -1.0, [], {}
    for r in results:
        if r.ok and (r.candidate.context not in same or r.pace > same[r.candidate.context].pace):
            same[r.candidate.context] = r
    for r in sorted(same.values(), key=lambda r: (-r.candidate.context, -r.speed)):
        if r.speed > best:
            out.append(r)
            best = r.speed
    return out[::-1]


def choose(results: list[Result], goals: Goals) -> Result | None:
    """Point of the front for the position of the cursor. The ends of the front are worth the same at the middle, which then gives the best point between them.
    When all the speeds are the same but for the noise, the context decides."""
    front = [r for r in pareto(results) if r.candidate.context >= goals.min_context and r.speed >= goals.min_speed]
    if goals.max_context:
        front = [r for r in front if r.candidate.context <= goals.max_context]
    if not front:
        return None

    def place(value: float, values: list[float], least: float = 0.0) -> float:
        hi = math.log(max(values))
        width = max(hi - math.log(min(values)), least)
        return 1 - (hi - math.log(value)) / width if width else 1.0
    speeds, contexts = [r.speed for r in front], [r.candidate.context for r in front]
    return max(front, key=lambda r: ((1 - goals.balance) * place(r.speed, speeds, math.log(NOISE)) + goals.balance * place(r.candidate.context, contexts), r.speed))


class Store:
    """Results of one model on one machine. A change of the engine, the devices or the model starts a new file."""

    def __init__(self, folder: Path, model: Model, devices: list[Device], server: str | Path):
        server = Path(server)
        # the content, not the dates: an update of the application with the same engine keeps the results
        stamp = [(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(server.parent.glob("*")) if (p.suffix in (".dll", ".so", ".exe", "") or ".so." in p.name)
                 and p.is_file()] if server.exists() else []
        machine = json.dumps([platform.system(), *([d.id, d.name, d.total_mib] for d in devices), *stamp])
        self.path = folder / f"{model.fingerprint[:12]}-{hashlib.sha256(machine.encode()).hexdigest()[:12]}.json"
        self.results: dict[str, Result] = {}
        self.info = {"model": model.name, "system": platform.platform(), "devices": [d.to_dict() for d in devices]}
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            if d.get("format") == FORMAT and d.get("version") == VERSION:
                for r in d["results"]:
                    r["candidate"] = Candidate(**r["candidate"])
                    self.results[r["key"]] = Result(**{k: v for k, v in r.items() if k != "key"})

    def add(self, key: str, r: Result) -> None:
        self.results[key] = r
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = {"format": FORMAT, "version": VERSION, **self.info, "results": [{"key": k, **asdict(v)} for k, v in self.results.items()]}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)


@functools.lru_cache(16)
def _fingerprint(path: str, date: int) -> str:
    try:
        return read_model(path).fingerprint
    except (OSError, ValueError):
        return ""


def known(folder: Path) -> list[dict]:
    """What was already measured on this machine and can start again: for each model, the fastest result of each context, from its last search."""
    out, seen = [], set()
    for path in sorted(folder.glob("*-*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if d.get("format") != FORMAT or d.get("version") != VERSION or path.name[:12] in seen:
                continue
            best = {}
            for r in d["results"]:
                saved = Path(r["launcher"]).with_suffix(".config.json")
                if r["status"] != "ok" or not saved.is_file():
                    continue
                config, context = Config.load(saved), r["candidate"]["context"]
                file = Path(config.get("-m"))
                if not file.is_file() or _fingerprint(str(file), file.stat().st_mtime_ns)[:12] != path.name[:12]:  # up to 0.1.12, two models could share a file
                    continue
                if config.get("-c") == str(context) and r["speed"] > best.get(context, {"speed": 0})["speed"]:
                    best[context] = {"id": hashlib.sha256(str(saved).encode()).hexdigest()[:16], "model": Path(config.get("-m")).stem, "context": context, "speed": r["speed"],
                                     "prompt_speed": r.get("prompt_speed", 0.0), "saved": str(saved)}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if best:
            seen.add(path.name[:12])
            out.extend(best[c] for c in sorted(best))
    return out


class Watch:
    """Highest memory used on each GPU, all programs included."""

    def __init__(self, devices: list[Device], period: float = 1.0):
        self.ids = {d.uuid: d.id for d in devices if d.uuid}
        self.period, self.peak, self.stop = period, {}, threading.Event()

    def _read(self):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], stdin=subprocess.DEVNULL, capture_output=True, timeout=10, creationflags=FLAGS)
        except (OSError, subprocess.TimeoutExpired):
            return
        for line in r.stdout.decode("utf-8", "replace").splitlines():
            uuid, _, used = (x.strip() for x in line.partition(","))
            if uuid in self.ids and used.isdigit():
                self.peak[self.ids[uuid]] = max(self.peak.get(self.ids[uuid], 0), int(used))

    def _loop(self):
        while not self.stop.wait(self.period):
            self._read()

    def __enter__(self):
        if self.ids:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.ids:
            self.thread.join()


class Tuner:
    engine = ENGINE

    def __init__(self, base: Config, model: Model, devices: list[Device], activity: Activity | None, goals: Goals, folder: str | Path,
                 progress: Callable[[str], None] = print, cancelled: Callable[[], bool] = lambda: False, sessions: list[Activity] | None = None):
        """sessions: real ones of the user, oldest first. They replace the activity in the contexts where they do better."""
        goals.check()
        self.base, self.model, self.devices, self.activity, self.goals = base, model, devices, activity, goals
        self.folder, self.progress, self.cancelled = Path(folder).resolve(), progress, cancelled
        self.folder.mkdir(parents=True, exist_ok=True)
        self.size = np.array(model.expert_sizes, float)
        self.total_mib = self.size.sum() * model.n_expert / 2**20
        self.gpus = [d for d in devices if d.kind == "gpu"]
        self.cpu = next(d for d in devices if d.kind == "cpu")
        self.rpc = [d for d in devices if d.kind == "rpc"] if goals.use_rpc and model.arch == "qwen4exp" else []  # the only activation that the remote experts know
        if not self.gpus:
            raise AutotuneError(tr("aucun GPU local", "no local GPU"))
        self.usage = activity.usage() if activity else None
        self.store = Store(self.folder, model, devices, base.server)
        self.shrink = {d.id: 0 for d in self.gpus}  # MiB learned from the allocations that failed
        self.measured = self.tried = 0
        self.on_result: Callable[[Result], None] = lambda r: None
        self._memory: dict[tuple, dict] = {}
        self.sessions = sessions or []
        self._chosen: dict[int, Activity] = {}

    # memory

    def config(self, c: Candidate) -> Config:
        k = self.base.copy()
        k.env.update(self.engine)
        for name, value in (("--ctx-size", c.context), ("--ubatch-size", c.ubatch), ("--threads", c.threads)):
            k.set(name, str(value))
        if c.draft and self.model.n_auxiliary:
            k.set("--spec-type", "draft-mtp")
            k.set("--spec-draft-n-max", str(c.draft))
            k.set("--spec-draft-n-ubatch", str(min(c.ubatch, SMALL_UBATCH)))
        else:
            for name in ("--spec-type", "--spec-draft-n-max", "--spec-draft-n-ubatch"):
                k.set(name, None)
        k.env.pop("LLAMA_QSA_CHUNK", None)
        if c.fast_reading:
            k.env["LLAMA_QSA_CHUNK"] = str(QSA_CHUNK)
        return k

    def dense(self, c: Candidate) -> dict:
        """Memory of everything but the experts: the estimate with all the experts in system memory."""
        key = (c.context, c.ubatch, bool(c.draft))
        if key not in self._memory:
            devices = [d.id for d in self.gpus] + ["CPU"]
            plan = Plan(self.model.to_dict(), devices, np.full((len(self.size), self.model.n_expert), len(devices) - 1, np.int16), {})
            path = self.folder / "tout-cpu.placement"
            plan.export_engine(path)
            k = self.config(c)
            k.use_placement(engine_path(path), devices, c.fast_reading)
            self._memory[key] = estimate(k)
        return self._memory[key]

    def ram(self, c: Candidate) -> float:
        """System memory left for the experts."""
        ram = self.cpu.free_mib - self.goals.ram_reserve_mib
        if self.goals.ram_limit_mib:
            ram = min(ram, self.goals.ram_limit_mib)
        host = self.dense(c).get("Host")
        rest = 0
        if host:
            rest = host.context + host.compute
            if self.base.get("--lazy-mode") != "on":  # else the large tables stay on the disk
                rest += max(0, host.model - self.total_mib)
        return max(0, ram - PROCESS_MIB - rest)

    def targets(self, c: Candidate) -> list[Target]:
        """Room for the experts on each device, or PlacementError if the candidate cannot fit."""
        used, targets = self.dense(c), []
        for d in self.gpus:
            limit = min(self.goals.vram_limit_mib.get(d.id, d.free_mib), d.free_mib) - self.goals.vram_margin_mib - self.shrink[d.id]
            room = limit - (used[d.id].total if d.id in used else 0)
            if room < 0:
                raise PlacementError(tr(f"{d.id} : il manque {-room:.0f} Mio pour {c.context} tokens", f"{d.id}: {-room:.0f} MiB missing for {c.context} tokens"))
            targets.append(Target(d.id, room, *DEFAULT_COSTS["gpu"]))
        rest = max(0.0, self.total_mib - sum(t.budget_mib for t in targets))
        ram = self.ram(c)
        layer = self.size.max() / 2**20  # rounding of the greedy placement
        # a remote device costs more than the CPU for each layer: it only takes what the system memory cannot hold
        targets.append(Target("CPU", min(ram, rest + layer * 4), *DEFAULT_COSTS["cpu"]))
        if rest + layer * 4 > ram:
            if not self.rpc or c.fast_reading:  # the remote experts only work with the small batches
                raise PlacementError(tr(f"il manque {rest - ram:.0f} Mio de memoire vive pour {c.context} tokens", f"{rest - ram:.0f} MiB of system memory missing for {c.context} tokens"))
            room = self.rpc[0].free_mib - 512
            if rest - ram > room:
                raise PlacementError(tr(f"il manque {rest - ram - room:.0f} Mio, meme avec {self.rpc[0].id}", f"{rest - ram - room:.0f} MiB missing, even with {self.rpc[0].id}"))
            targets.append(Target(self.rpc[0].id, room, *DEFAULT_COSTS["rpc"]))
        return targets

    def largest(self, c: Candidate) -> Candidate:
        """The candidate with the largest batch that fits, at most its own."""
        for n in sorted({c.ubatch, *(u for u in UBATCHES if u < c.ubatch)}, reverse=True):
            try:
                self.targets(replace(c, ubatch=n))
                return replace(c, ubatch=n)
            except PlacementError as e:
                error = e
        raise error

    def activity_for(self, c: Candidate, targets: list[Target]) -> Activity:
        if len(self.sessions) < learn.MIN_SESSIONS:
            return self.activity
        if c.context not in self._chosen:
            self._chosen[c.context], name, gain = learn.choose(self.sessions, self.activity, self.size, targets)
            self.progress(tr(f"{c.context} tokens : ", f"{c.context} tokens: ") + (tr("vos sessions n'apportent pas de gain net, placement general", "your sessions bring no clear gain, general placement") if name == "general" else
                          tr(f"placement appris de vos sessions, calcul des experts {100 * (gain - 1):+.0f} % (estimation)", f"placement learned from your sessions, computation of the experts {100 * (gain - 1):+.0f}% (estimate)")))
        return self._chosen[c.context]

    def prepare(self, c: Candidate) -> tuple[Config, Plan, dict]:
        targets = self.targets(c)
        plan = build_plan(self.activity_for(c, targets), self.size, targets)
        used = sorted(set(np.unique(plan.device).tolist()) | set(range(len(self.gpus))))  # drop a slow device that got nothing
        plan = Plan(plan.model, [plan.devices[i] for i in used], np.searchsorted(used, plan.device).astype(np.int16), plan.meta)
        targets = [targets[i] for i in used]
        path = self.path(c, ".placement")
        plan.save(path.with_suffix(".json"))
        plan.export_engine(path)
        k = self.config(c)
        k.use_placement(engine_path(path), plan.devices, c.fast_reading)
        stats = evaluate(plan.device, self.usage, targets)
        stats["experts_mib"] = {d: round(m) for d, m in zip(plan.devices, device_mib(plan.device, self.size, len(targets)))}
        # the prompt cache only gets what the experts leave, or the system would swap
        cache = min(PROMPT_CACHE_MIB, int(k.get("--cache-ram") or PROMPT_CACHE_MIB), max(0, int(self.ram(c) - stats["experts_mib"].get("CPU", 0)) // 256 * 256))
        k.set("--cache-ram", str(cache))
        return k, plan, stats

    # measures

    def key(self, c: Candidate) -> str:
        return c.key() + "-" + hashlib.sha256(json.dumps([self.goals.vram_limit_mib, self.goals.vram_margin_mib, self.goals.ram_limit_mib, LEVELS[self.goals.level],
                                                        self.activity.meta if self.activity else "dense", sorted(self.base.env.items()), self.base.args,
                                                        *[(a.meta, int(a.counts.sum())) for a in self.sessions]], default=str).encode()).hexdigest()[:8]

    def path(self, c: Candidate, suffix: str) -> Path:
        """Each model and each goal has its own files: a known result must start what was measured."""
        return self.folder / f"{self.model.fingerprint[:8]}-{self.key(c)}{suffix}"

    def measure(self, c: Candidate, retries: int = 2) -> Result:
        key = self.key(c)
        self.tried += 1
        if key in self.store.results and self.relocate(self.store.results[key]):
            self.progress(tr(f"{c.context} tokens : resultat deja connu", f"{c.context} tokens: result already known"))
            self.on_result(self.store.results[key])
            return self.store.results[key]
        t0 = time.monotonic()
        while True:
            if self.cancelled():
                raise AutotuneError(tr("recherche annulee", "search cancelled"))
            try:
                k, _, stats = self.prepare(c)
            except (PlacementError, MemoryError_) as e:
                r = Result(c, "memory", detail=str(e))
                break
            launcher = self.path(c, LAUNCHER)
            launcher.write_text(k.to_shell() if LAUNCHER == ".sh" else k.to_bat(), encoding="utf-8", newline="")
            k.save(launcher.with_suffix(".config.json"))
            log = launcher.with_suffix(".log")
            self.progress(tr(f"{c.context} tokens, microlot {c.ubatch}, MTP {c.draft}, {c.threads} fils : mesure en cours", f"{c.context} tokens, micro-batch {c.ubatch}, MTP {c.draft}, {c.threads} threads: measuring"))
            r = Result(c, "ok", experts_mib=stats["experts_mib"], layers_used=stats["layers_used_per_pass"], launcher=str(launcher))
            self.measured += 1
            try:
                self.run(k, r, log)
            except (session.SessionError, OSError) as e:
                text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
                full = next((d.id for i, d in enumerate(self.gpus) if f"on device {i}: cudaMalloc failed" in text or f"allocate {d.id} buffer" in text), None)
                if full and retries:
                    retries -= 1
                    self.shrink[full] += 300
                    self.progress(tr(f"  memoire insuffisante sur {full} : nouvel essai avec 300 Mio de moins", f"  not enough memory on {full}: new trial with 300 MiB less"))
                    continue
                r.status, r.detail = ("memory" if full else "crash"), str(e)
            break
        r.seconds = time.monotonic() - t0
        self.store.add(key, r)
        self.on_result(r)
        self.progress(f"  {r.speed:.1f} t/s" if r.ok else tr(f"  rejete ({r.status}) : {r.detail}", f"  rejected ({r.status}): {r.detail}"))
        return r

    def relocate(self, r: Result) -> bool:
        """The launcher of a known result starts the engine used now, not the one of an older version. False if it is lost."""
        if not r.launcher:
            return True
        launcher = Path(r.launcher)
        saved = launcher.with_suffix(".config.json")
        if not launcher.is_file() or not saved.is_file():
            return False
        k = Config.load(saved)
        if k.get("-m") != self.base.get("-m"):  # up to 0.1.12, another model could write the same file
            return False
        if k.server != self.base.server:
            k.server, k.cwd = self.base.server, self.base.cwd
            launcher.write_text(k.to_shell() if launcher.suffix == ".sh" else k.to_bat(), encoding="utf-8", newline="")
            k.save(saved)
        return True

    def run(self, k: Config, r: Result, log: Path) -> None:
        _, tokens, count = LEVELS[self.goals.level]
        prompts = [p for name in ("agent", "raisonnement", "applications", "conversation", "jeux") for p in session.read_prompts(name)["validation"][:1]][:count]
        with Watch(self.gpus) as watch:
            b = session.bench(k, prompts, log, tokens, 2, progress=lambda _: None, reading=reading_text(min(4096, r.candidate.context // 4)))
        r.speed, r.ms_per_pass, r.peak_mib = b["tokens_per_second"], b["ms_per_pass"], dict(watch.peak)
        r.prompt_speed = b.get("prompt_per_second", 0.0)
        n = len(prompts)
        # greedy sampling: the same prompt must give the same tokens
        if any(x["tokens"] != y["tokens"] for x, y in zip(b["runs"][:n], b["runs"][n:])):
            r.status, r.detail = "unstable", tr("deux generations identiques donnent des tokens differents", "two identical generations give different tokens")

    # search

    def candidate(self, context: int) -> Candidate:
        """Settings that are good on most machines."""
        return Candidate(context)

    def first(self) -> list[int]:
        """Contexts to measure before the others."""
        return []

    def steps(self, best: Candidate) -> dict[str, tuple[int, ...]]:
        """Values to try for each setting."""
        cores = max(1, (os.cpu_count() or 2) // 2)
        return {"draft": (1, 3) if self.model.n_auxiliary else (), "threads": tuple(sorted({t for t in (2, 4, cores * 3 // 4, cores) if t <= cores})), "ubatch": (32, 128, 1024)}

    def useful(self, c: Candidate, start: Candidate) -> bool:
        return True

    def contexts(self) -> list[int]:
        """Contexts that fit, from the memory model only."""
        top = min(self.goals.max_context or self.model.n_ctx_train, self.model.n_ctx_train)
        out = []
        for n in sorted({*CONTEXTS, top, self.goals.min_context} - {0}):
            if self.goals.min_context <= n <= top:
                try:
                    self.largest(self.candidate(n))
                    out.append(n)
                except (PlacementError, MemoryError_) as e:
                    self.progress(tr(f"{n} tokens : ecarte sans mesure, {e}", f"{n} tokens: discarded without a measurement, {e}"))
        return out

    def search(self) -> list[Result]:
        contexts = self.contexts()
        if not contexts:
            raise AutotuneError(tr("aucun contexte ne tient dans la memoire autorisee", "no context fits in the allowed memory"))
        limit, results = LEVELS[self.goals.level][0], []

        def left() -> int:
            return limit - self.tried

        # the wanted context first, then the ends, then the middle of the largest gap
        wanted = contexts[round(self.goals.balance * (len(contexts) - 1))]
        front = [n for n in dict.fromkeys((*self.first(), contexts[-1], contexts[0])) if n != wanted]
        rest = [n for n in contexts if n not in front and n != wanted]
        # a quick search only looks at the contexts, with the settings that are good on most machines
        while rest and len(front) < (limit - 1 if self.goals.level == "rapide" else max(1, limit // 3)):
            done = [wanted, *front]
            n = max(rest, key=lambda n: min(abs(math.log(n / m)) for m in done))
            front.append(n)
            rest.remove(n)

        best = self.measure(self.largest(self.candidate(wanted)))
        results.append(best)
        if not best.ok:
            self.progress(tr("le contexte voulu ne fonctionne pas, recherche sur les autres", "the wanted context does not work, searching the others"))
        for name, values in self.steps(best.candidate).items():  # each step starts from the best of the previous ones
            start = best.candidate
            for v in values:
                if v == getattr(start, name) or not self.useful(replace(start, **{name: v}), start):
                    continue
                if left() <= len(front):  # keep one measure for each context of the front
                    break
                r = self.measure(replace(start, **{name: v}))
                results.append(r)
                if r.ok and r.pace > best.pace * NOISE:
                    best = r
        b = best.candidate
        for n in front:
            if left() <= 0:
                break
            results.append(self.measure(self.largest(replace(b, context=n))))
        return results


def reading_text(n_tokens: int) -> str:
    """A long prompt of about n_tokens, at least 3 characters per token in the texts of the application."""
    parts = [p for path in sorted(session.ACTIVITIES.glob("*.json")) for p in session.read_prompts(path)["train"]]
    text = "\n\n".join(parts)
    return "\n\n".join([text] * (3 * n_tokens // len(text) + 1))[:3 * n_tokens]


def neutral_activity(model: Model, n_pass: int = 64) -> Activity:
    """Every expert is as likely as the others: for the first launch, before anything is known."""
    rng, n = np.random.default_rng(0), model.n_expert
    used = np.zeros((n_pass, len(model.expert_sizes), n), bool)
    np.put_along_axis(used, np.argsort(rng.random(used.shape), -1)[..., :max(1, model.n_expert_used)], True, -1)
    used[:, np.array(model.expert_sizes) == 0] = False  # layers without experts
    counts = np.zeros((2, *used.shape[1:]), np.uint64)
    counts[DECODE] = used.sum(0)
    return Activity(model.to_dict(), counts, np.packbits(used, axis=2, bitorder="little"), np.full(n_pass, DECODE, np.uint8), np.ones(n_pass, np.uint16), np.zeros(n_pass, np.uint32), {"name": "neutre"})


def free_port(first: int = 8080) -> int:
    """Other programs often take 8080, Steam for example."""
    for port in range(first, first + 100):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise AutotuneError(tr(f"aucun port libre entre {first} et {first + 99}", f"no free port between {first} and {first + 99}"))


def base_config(server: str, model: Model, devices: list[Device], rpc: str = "") -> Config:
    """Starting point for a user without a launcher. Everything else is chosen by the search."""
    gpus = [d for d in devices if d.kind == "gpu"]
    if not gpus:
        raise AutotuneError(tr("aucun GPU compatible trouve par le moteur : verifiez le pilote graphique", "the engine found no compatible GPU: check the graphics driver"))
    # dense: read through the cache of the system, each trial then loads in seconds. The experts need this memory
    rules = ["per_layer_token_embd=CPU"] if model.dense else ["per_layer_token_embd=CPU", f"^output[.]weight$={gpus[0].id}"] + [f"^blk[.]{layer.index}[.].*_exps[.]weight$={gpus[0].id}" for layer in model.layers if layer.auxiliary]
    args = ["-m", str(model.path), "--no-mmproj", "--device", ",".join(d.id for d in gpus), "-ngl", "999", "--split-mode", "layer",
            *([] if model.dense else ["--tensor-split", ",".join(str(max(1, round(d.free_mib / 1024))) for d in gpus)]), "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            *(["-ctkd", "q8_0", "-ctvd", "q8_0"] if model.n_auxiliary else []), "--load-mode", "none" if model.dense else "dio", "--lazy-mode", "on", "-ot", ",".join(rules), "-b", "2048",
            "--parallel", "1", "--jinja", "--no-warmup", "--fit", "off", "--host", "127.0.0.1", "--port", str(free_port())]
    if rpc:
        args[3:3] = ["--rpc", rpc]
    return Config(str(server), args)


def open_launcher(path: str | Path) -> Launched:
    """Starts the server in its own window, it outlives the application."""
    return open_script(path, Path(path).with_suffix(".log"))


def write_launcher(result: Result, output: str | Path, env: dict[str, str] | None = None, host: str = "", port: int = 0) -> Path:
    """env: more variables for the server. host, port: replace the address and the port that the server listens on."""
    if not result.launcher:
        raise AutotuneError(tr("ce resultat n'a pas de lanceur", "this result has no launcher"))
    output = Path(output)
    with open(result.launcher, encoding="utf-8", newline="") as f:
        text = f.read()
    for option, new in (("--host", host), ("--port", port)):
        if new:
            text, n = re.subn(rf"(\s{option}[\s\\^]+)[^\s\\^]+", lambda m: f"{m[1]}{new}", text)
            if not n:
                raise AutotuneError(tr("lanceur de forme inattendue", "launcher with an unexpected form"))
    if env:
        if output.suffix == ".sh":
            start, lines = "set -e\n", [f"export {k}={shlex.quote(v)}\n" for k, v in env.items()]
        else:
            start, lines = "setlocal\r\n", [f'set "{k}={v.replace("%", "%%")}"\r\n' for k, v in env.items()]
        head, found, tail = text.partition(start)
        if not found:
            raise AutotuneError(tr("lanceur de forme inattendue", "launcher with an unexpected form"))
        text = head + start + "".join(lines) + tail
    output.write_text(text, encoding="utf-8", newline="")
    return output
