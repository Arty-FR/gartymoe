"""Runs prompts on a server started for the occasion: activity collection and speed measures."""
from __future__ import annotations

import contextlib
import json
import socket
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from .activity import Activity, merge, read_trace
from .config import Config, start
from .i18n import tr
from .system import engine_path

ACTIVITIES = Path(__file__).with_name("activities")


class SessionError(RuntimeError):
    pass


def read_prompts(name: str | Path) -> dict:
    """Name of a built-in activity, or a file: moe-prompts JSON, or text with one prompt per paragraph."""
    path = Path(name)
    if not path.suffix and (ACTIVITIES / f"{name}.json").is_file():
        path = ACTIVITIES / f"{name}.json"
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        d = json.loads(text)
        if d.get("format") != "moe-prompts" or d.get("version") != 1:
            raise SessionError(tr(f"{path} : fichier de prompts de version inconnue", f"{path}: file of prompts of an unknown version"))
        return d
    prompts = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
    # one prompt out of five is kept to check the placement
    return {"name": path.stem, "n_predict": 384, "train": [p for i, p in enumerate(prompts) if i % 5 != 4], "validation": prompts[4::5]}


def display_name(prompts: dict) -> str:
    """"name" identifies the activity in the profiles and does not depend on the language."""
    return tr(prompts["name"], prompts.get("name_en", prompts["name"]))


def _post(port: int, route: str, body: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{route}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


@contextlib.contextmanager
def server(config: Config, log_path: str | Path, timeout: float = 600):
    """Starts the server on the loopback interface and stops only this process."""
    config = config.copy()
    config.close_access()
    port = int(config.get("--port", "8080"))
    config.set("--port", str(port))
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise SessionError(tr(f"le port {port} est deja utilise", f"port {port} is already in use"))
    with open(log_path, "wb") as log:
        process = start(config, log)
        try:
            t0 = time.monotonic()
            while True:
                if process.poll() is not None:
                    raise SessionError(tr(f"le serveur s'est arrete (code {process.returncode}), voir {log_path}", f"the server stopped (code {process.returncode}), see {log_path}"))
                if time.monotonic() - t0 > timeout:
                    raise SessionError(tr(f"le serveur n'est pas pret apres {timeout:.0f} s, voir {log_path}", f"the server is not ready after {timeout:.0f} s, see {log_path}"))
                with contextlib.suppress(OSError):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                time.sleep(0.5)
            yield port
        finally:
            process.kill()
            process.wait()


def generate(port: int, prompt: str, n_predict: int, temperature: float = 0.0, seed: int = 1) -> dict:
    """Uses the chat template of the model, as a client would."""
    text = _post(port, "/apply-template", {"messages": [{"role": "user", "content": prompt}]})["prompt"]
    return _post(port, "/completion", {"prompt": text, "n_predict": n_predict, "temperature": temperature, "seed": seed, "cache_prompt": False, "return_tokens": True})


def collect(config: Config, model: dict, activities: list[tuple[str, float]], log_path: str | Path, n_predict: int | None = None, part: str = "train",
            progress=print) -> dict[str, Activity]:
    """One activity profile per workload. Each one runs on the same server; the trace is cut by request."""
    config = config.copy()
    sets = [read_prompts(name) for name, _ in activities]
    trace = Path(log_path).resolve().with_name("trace.bin")  # kept if it cannot be read
    trace.unlink(missing_ok=True)
    config.env.update({"LLAMA_EXPERT_TRACE": engine_path(trace), "LLAMA_EXPERT_TRACE_MAX_MIB": "2048"})
    bounds, done, total = [], 0, sum(len(s[part]) for s in sets)
    with server(config, log_path) as port:
        for s in sets:
            first = done
            for prompt in s[part]:
                r = generate(port, prompt, n_predict or s.get("n_predict", 384), temperature=0.6, seed=1000 + done)
                done += 1
                if not trace.exists():
                    raise SessionError(tr(f"le moteur n'ecrit pas la trace des experts, voir {log_path}", f"the engine does not write the trace of the experts, see {log_path}"))
                t = r["timings"]
                progress(tr(f"[{done}/{total}] {display_name(s)} : {t['predicted_n']} tokens, {t['predicted_per_second']:.1f} t/s (profilage actif)", f"[{done}/{total}] {display_name(s)}: {t['predicted_n']} tokens, {t['predicted_per_second']:.1f} t/s (profiling on)"))
            bounds.append((s["name"], first, done))
        time.sleep(1.5)  # the trace is flushed every second
        _post(port, "/completion", {"prompt": "a", "n_predict": 1, "cache_prompt": False})
    whole = read_trace(trace, model, max_passes=200000)
    trace.unlink()
    out = {}
    for name, first, last in bounds:
        keep = (whole.group >= first) & (whole.group < last)
        if not keep.any():
            raise SessionError(tr(f"aucune passe enregistree pour {name}", f"no pass recorded for {name}"))
        used, phase = whole.used[keep], whole.phase[keep]
        out[name] = Activity(model, whole.request_counts(first, last), used, phase, whole.tokens[keep], whole.group[keep] - first,
                             {"source": "trace", "name": name, "part": part, "requests": last - first, "passes": int(keep.sum())})
    return out


def mix(profiles: dict[str, Activity], weights: dict[str, float] | None = None) -> Activity:
    return merge([(a, (weights or {}).get(name, 1.0)) for name, a in profiles.items()])


def bench(config: Config, prompts: list[str], log_path: str | Path, n_predict: int = 256, repeat: int = 2, progress=print, reading: str = "") -> dict:
    """Speed without any profiling, greedy sampling. reading: a long prompt, to measure the speed of the reading."""
    config = config.copy()
    for k in [k for k in config.env if k in ("LLAMA_EXPERT_TRACE", "LLAMA_EXPERT_PROFILE", "LLAMA_EXPERT_STATS")]:
        del config.env[k]
    runs = []
    with server(config, log_path) as port:
        _post(port, "/completion", {"prompt": "Bonjour", "n_predict": 32, "cache_prompt": False})
        for r in range(repeat):
            for i, prompt in enumerate(prompts):
                x = generate(port, prompt, n_predict)
                t = x["timings"]
                runs.append({"prompt": i, "repeat": r, "tokens": x["tokens"], "n": t["predicted_n"], "ms": t["predicted_ms"], "prompt_n": t["prompt_n"], "prompt_ms": t["prompt_ms"], "draft": t.get("draft_n", 0), "accepted": t.get("draft_n_accepted", 0)})
                progress(f"[{len(runs)}/{repeat * len(prompts)}] {t['predicted_per_second']:.2f} t/s")
        read = generate(port, reading, 1)["timings"] if reading else None
    rate = 1000 * sum(r["n"] for r in runs) / sum(r["ms"] for r in runs)
    # a pass of the main model gives one token plus the accepted drafts: independent of the luck of the drafts
    ms_pass = sum(r["ms"] for r in runs) / sum(r["n"] - r["accepted"] for r in runs)
    prompt = 1000 * sum(r["prompt_n"] for r in runs) / max(1e-9, sum(r["prompt_ms"] for r in runs))
    if read:
        prompt = 1000 * read["prompt_n"] / max(1e-9, read["prompt_ms"])
    return {"tokens_per_second": rate, "prompt_per_second": prompt, "ms_per_pass": ms_pass, "median": statistics.median(1000 * r["n"] / r["ms"] for r in runs), "runs": runs}
