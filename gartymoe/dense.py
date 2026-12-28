"""Settings of the dense models, which have no experts: the search is the one of autotune, only the memory plan changes.

Every token uses the whole model, so one layer in system memory slows everything down. The layers fill the fastest GPU first, then the next ones, and the batch
is reduced before a layer goes to the system memory.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

from .autotune import PROMPT_CACHE_MIB, PROCESS_MIB, Candidate, Tuner
from .config import Config
from .i18n import tr
from .memory import Usage, estimate
from .placement import PlacementError

UBATCHES = (512, 256, 128)  # a smaller one slows the reading down and saves little memory
SMALL_CONTEXTS = (16384, 8192)  # only when no larger one fits entirely in the GPUs
STEP = 8192


@dataclass
class Layout:
    counts: tuple[int, ...]  # layers on each GPU, the output counts as one
    cpu: int                 # layers in system memory
    memory: dict[str, Usage]


class DenseTuner(Tuner):
    engine: dict[str, str] = {}

    def __init__(self, base, model, devices, goals, folder, **options):
        super().__init__(base, model, devices, None, goals, folder, **options)
        self.rpc = []
        self.whole = 0  # largest context with every layer on the GPUs
        self._layouts: dict[tuple, Layout | PlacementError] = {}

    def candidate(self, context: int) -> Candidate:
        return Candidate(context, UBATCHES[0], 3 if self.model.n_auxiliary else 0)

    # memory

    def layered(self, c: Candidate, counts: tuple[int, ...]) -> Config:
        k = self.config(c)
        used = [(d.id, n) for d, n in zip(self.gpus, counts) if n]
        k.env.pop("LLAMA_QSA_CHUNK", None)
        for name, value in (("--rpc", None), ("--device", ",".join(d for d, _ in used)), ("--split-mode", "layer"), ("--tensor-split", ",".join(str(n) for _, n in used)),
                            ("-ngl", str(sum(counts))), ("--fit", "off")):
            k.set(name, value)
        if not k.get("-ot"):  # any rule turns off the copies of the graph for parallel requests, which only take memory here
            k.set("-ot", "per_layer_token_embd=CPU")
        if k.get("--spec-type"):
            k.set("--spec-draft-n-ubatch", str(c.ubatch))
        return k

    def layout(self, c: Candidate) -> Layout:
        """The most layers on the GPUs, on the first ones when there is a choice, or PlacementError."""
        key = (c.context, c.ubatch, bool(c.draft), *self.shrink.values())
        if key not in self._layouts:
            try:
                self._layouts[key] = self.fill(c)
            except PlacementError as e:
                self._layouts[key] = e
        found = self._layouts[key]
        if isinstance(found, PlacementError):
            raise found
        return found

    def fill(self, c: Candidate) -> Layout:
        total, weight = self.model.n_layer + 1, max(1.0, self.model.size / 2**20 / (self.model.n_layer + 1))
        limits = [min(self.goals.vram_limit_mib.get(d.id, d.free_mib), d.free_mib) - self.goals.vram_margin_mib - self.shrink[d.id] for d in self.gpus]
        caps = [max(0, int(x // weight)) for x in limits]
        refused = [total + 1] * len(caps)  # smallest number of layers that did not fit
        best, seen = None, set()
        for _ in range(12):  # each estimate corrects the next one, two to four are enough in practice
            counts, left = [], total
            for cap in caps:
                counts.append(min(cap, left))
                left -= counts[-1]
            if tuple(counts) in seen or not any(counts):
                break
            seen.add(tuple(counts))
            memory = estimate(self.layered(c, tuple(counts)))
            free = [x - (memory[d.id].total if n and d.id in memory else 0) for x, d, n in zip(limits, self.gpus, counts)]
            if all(f >= 0 for f, n in zip(free, counts) if n) and (best is None or (-left, counts) > (-best.cpu, list(best.counts))):
                best = Layout(tuple(counts), left, memory)
            for i, (d, n) in enumerate(zip(self.gpus, counts)):
                unit = weight + (memory[d.id].context / n if n and d.id in memory else 0)
                if n and free[i] < 0:
                    refused[i] = min(refused[i], n)
                    caps[i] = max(0, n - math.ceil(-free[i] / unit))
                elif n == caps[i]:
                    caps[i] = min(refused[i] - 1, n + int(free[i] // unit))
        if best is None:
            raise PlacementError(tr(f"aucune couche ne tient sur les cartes graphiques pour {c.context} tokens", f"no layer fits on the graphics cards for {c.context} tokens"))
        if best.cpu and self.left(best) < 0:
            raise PlacementError(tr(f"il manque {-self.left(best):.0f} Mio de memoire vive pour {c.context} tokens", f"{-self.left(best):.0f} MiB of system memory missing for {c.context} tokens"))
        return best

    def left(self, found: Layout) -> float:
        """System memory left once the server is loaded, negative if some is missing."""
        ram = self.cpu.free_mib - self.goals.ram_reserve_mib
        if self.goals.ram_limit_mib:
            ram = min(ram, self.goals.ram_limit_mib)
        return ram - PROCESS_MIB - (found.memory["Host"].total if "Host" in found.memory else 0)

    def largest(self, c: Candidate) -> Candidate:
        """The largest batch that keeps every layer on the GPUs. If none does, the largest one: the GPUs then help to read the prompt."""
        sizes = [c.ubatch, *(n for n in UBATCHES if n < c.ubatch)]
        try:
            whole = not self.layout(replace(c, ubatch=sizes[-1])).cpu
        except PlacementError:
            whole = False
        if whole:
            return next(p for p in (replace(c, ubatch=n) for n in sizes) if self.is_whole(p))
        if self.layout(c).cpu and c.threads == Candidate.threads:  # whole layers on the processor: all its cores help, unlike with a few experts
            c = replace(c, threads=max(c.threads, (os.cpu_count() or 2) // 2))
        return c

    def is_whole(self, c: Candidate) -> bool:
        try:
            return not self.layout(c).cpu
        except PlacementError:
            return False

    def prepare(self, c: Candidate) -> tuple[Config, None, dict]:
        found = self.layout(c)
        k = self.layered(c, found.counts)
        cache = min(PROMPT_CACHE_MIB, int(k.get("--cache-ram") or PROMPT_CACHE_MIB), max(0, int(self.left(found)) // 256 * 256))
        k.set("--cache-ram", str(cache))
        layers = {d.id: n for d, n in zip(self.gpus, found.counts) if n}
        layers[list(layers)[-1]] -= 1  # the output is not a layer
        return k, None, {"experts_mib": {}, "layers_used_per_pass": {**{d: n for d, n in layers.items() if n}, **({"CPU": found.cpu} if found.cpu else {})}}

    # search

    def contexts(self) -> list[int]:
        """The usual contexts, and the largest one that keeps the whole model on the GPUs: beyond it, the speed falls."""
        self.progress(tr("Calcul de la memoire de chaque contexte", "Computing the memory of each context"))
        out = super().contexts()
        top = min(self.goals.max_context or self.model.n_ctx_train, self.model.n_ctx_train)
        whole = [n for n in out if self.is_whole(self.largest(self.candidate(n)))]
        small = replace(self.candidate(0), ubatch=UBATCHES[-1])
        if whole:
            low = whole[-1]
            high = next((n for n in out if n > low), low)
            while high - low > STEP:
                middle = (low + high) // 2 // STEP * STEP
                if middle <= low:
                    break
                low, high = (middle, high) if self.is_whole(replace(small, context=middle)) else (low, middle)
            self.whole = low
        else:
            self.whole = next((n for n in SMALL_CONTEXTS if self.goals.min_context <= n <= top and self.is_whole(replace(small, context=n))), 0)
        return sorted({*out, *([self.whole] if self.whole else [])})

    def first(self) -> list[int]:
        return [self.whole] if self.whole else []

    def steps(self, best: Candidate) -> dict[str, tuple[int, ...]]:
        out = super().steps(best)
        return {"draft": (2, 4, 0) if self.model.n_auxiliary else (), "threads": () if self.is_whole(best) else out["threads"], "ubatch": (128, 256, 1024)}

    def useful(self, c: Candidate, start: Candidate) -> bool:
        """A setting that sends more layers to the system memory is slower, no need to measure it."""
        try:
            return self.layout(c).cpu <= self.layout(start).cpu
        except PlacementError:
            return False
