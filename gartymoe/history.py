"""Past sessions of AI agents: read in memory, replayed on the local server, then only counters are kept.

A replay reads the recorded text again. Tool calls and results are plain text here: nothing in this module can run a tool.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .activity import DECODE, PREFILL, TRACE_HEADER, Activity, ActivityError, _Builder, trace_header
from .config import Config
from .i18n import tr
from .session import _post, server
from .system import engine_path

ROLES = {"system": "system", "developer": "system", "user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant", "model": "assistant",
         "tool": "tool", "function": "tool", "tool_result": "tool"}
PASS_TOKENS = 3  # tokens of one generation pass, with two draft tokens


class HistoryError(ValueError):
    pass


@dataclass
class Session:
    key: str        # hash, the original name is never written
    started: float  # unix time
    messages: list[dict] = field(repr=False)

    @property
    def kind(self) -> str:
        """Local label, from the shape of the session only."""
        if any(m["role"] == "tool" or m.get("tool_calls") for m in self.messages):
            return "agent"
        return "code" if any("```" in m["content"] for m in self.messages) else "conversation"

    @property
    def characters(self) -> int:
        return sum(len(m["content"]) + len(m.get("reasoning_content", "")) + len(json.dumps(m.get("tool_calls", ""))) for m in self.messages)


def _decoded(value):
    """Some exports keep lists as JSON text."""
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def _tool_call(name, arguments, key="") -> dict:
    return {"id": str(key or ""), "type": "function", "function": {"name": str(name or "tool"), "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {}, ensure_ascii=False)}}


def _messages(raw: dict) -> list[dict]:
    """One message of any known format. A message that mixes text and tool results gives several ones."""
    body = raw["message"] if isinstance(raw.get("message"), dict) else raw
    role = ROLES.get(str(body.get("role") or body.get("from") or raw.get("type") or "").lower())
    if role is None:
        return []
    if raw.get("active") in (0, False) and not raw.get("compacted"):  # cancelled by the user
        return []
    content = body.get("content", body.get("value"))
    calls = [_tool_call(c["function"].get("name"), c["function"].get("arguments"), c.get("id")) for c in _decoded(body.get("tool_calls")) or []
             if isinstance(c, dict) and isinstance(c.get("function"), dict)] if isinstance(_decoded(body.get("tool_calls")), list) else []
    reasoning = next((body[k] for k in ("reasoning_content", "reasoning") if isinstance(body.get(k), str)), "")
    text, results = [], []
    if isinstance(content, str) and content.startswith('[{"type"'):
        content = _decoded(content)
    for part in content if isinstance(content, list) else [content]:
        if isinstance(part, str):
            text.append(part)
        elif isinstance(part, dict):
            kind = part.get("type")
            if kind == "tool_use":
                calls.append(_tool_call(part.get("name"), part.get("input"), part.get("id")))
            elif kind == "tool_result":
                inner = part.get("content")
                inner = "\n".join(str(x.get("text", "")) for x in inner if isinstance(x, dict)) if isinstance(inner, list) else str(inner or "")
                results.append({"role": "tool", "content": inner, "tool_call_id": str(part.get("tool_use_id") or "")})
            elif kind == "thinking":
                reasoning += str(part.get("thinking") or "")
            elif isinstance(part.get("text"), str):  # images have no text
                text.append(part["text"])
    out = {"role": role, "content": "\n".join(text)}
    if role == "tool":
        out["tool_call_id"] = str(body.get("tool_call_id") or "")
    if role == "assistant":
        if calls:
            out["tool_calls"] = calls
        if reasoning:
            out["reasoning_content"] = reasoning
    return results + ([out] if out["content"].strip() or calls or reasoning else [])


def _time(value, default: float) -> float:
    if isinstance(value, (int, float)) and value > 0:
        return value / 1000 if value > 1e11 else float(value)
    try:
        return datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return default


def _session(d: dict, default_time: float) -> Session | None:
    raw = next((d[k] for k in ("messages", "conversations", "conversation") if isinstance(d.get(k), list)), [])
    messages = [m for r in raw if isinstance(r, dict) for m in _messages(r)]
    prompt = d.get("system_prompt") or d.get("system")
    if isinstance(prompt, str) and prompt and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": prompt})
    if not any(m["role"] == "assistant" for m in messages):
        return None
    first = raw[0].get("timestamp") if isinstance(raw[0], dict) else None
    started = _time(next((v for v in (d.get("started_at"), d.get("timestamp"), d.get("created_at"), first) if v), None), default_time)
    name = str(d.get("id") or d.get("session_id") or json.dumps(messages, sort_keys=True))
    return Session(hashlib.sha256(name.encode("utf-8", "replace")).hexdigest()[:12], started, messages)


def read_history(path: str | Path) -> list[Session]:
    """JSON or JSONL: Hermes export (sessions or trajectories), OpenAI messages, ShareGPT, or one message per line. Oldest first."""
    path = Path(path)
    text, stamp = path.read_text(encoding="utf-8-sig", errors="replace"), path.stat().st_mtime
    try:
        items = json.loads(text)
        items = items if isinstance(items, list) else [items]
    except ValueError:
        items, bad = [], 0
        for line in text.splitlines():
            if line.strip():
                try:
                    items.append(json.loads(line))
                except ValueError:
                    bad += 1
        if not items or bad > 1:  # the last line can be cut
            raise HistoryError(tr(f"{path.name} : ce n'est pas un historique JSON ou JSONL lisible", f"{path.name}: not a readable JSON or JSONL history")) from None
    items = [d for d in items if isinstance(d, dict)]
    found = [s for d in items if (s := _session(d, stamp))]
    if not found and (s := _session({"messages": items}, stamp)):
        found = [s]
    if not found:
        raise HistoryError(tr(f"{path.name} : aucune session avec des reponses dans ce fichier", f"{path.name}: no session with answers in this file"))
    return sorted({s.key: s for s in found}.values(), key=lambda s: s.started)


def select(sessions: list[Session], folder: Path, budget: int = 300_000, max_tokens: int = 16384) -> tuple[list[Session], int]:
    """The most recent sessions that were not replayed yet, and the estimated number of tokens to read."""
    known, out, total = {f.stem.rpartition("-")[2] for f in folder.glob("*.npz")}, [], 0
    for s in reversed(sessions):
        n = min(max_tokens, s.characters // 3)
        if s.key in known:
            continue
        if out and total + n > budget:
            break
        out.append(s)
        total += n
    return out[::-1], total


def answer_marks(port: int) -> tuple[str, str]:
    """Text of the chat template before and after an answer."""
    def render(messages):
        return _post(port, "/apply-template", {"messages": messages, "add_generation_prompt": False})["prompt"]
    before = render([{"role": "user", "content": "AAA"}])
    whole = render([{"role": "user", "content": "AAA"}, {"role": "assistant", "content": "XMARKX"}, {"role": "user", "content": "BBB"}])
    head, found, tail = whole.partition("XMARKX")
    if not found or not head.startswith(before):
        raise HistoryError(tr("gabarit de conversation non reconnu", "chat template not recognized"))
    start = head[len(before):].split("<think>")[0].split("\n")[0]
    end = tail[:tail.find(">") + 1] if ">" in tail else tail.split("BBB")[0]
    if not start or not end:
        raise HistoryError(tr("gabarit de conversation non reconnu", "chat template not recognized"))
    return start, end


def answer_mask(text: str, pieces: list[bytes], start: str, end: str) -> np.ndarray:
    """bool per token: written by the model during the session."""
    data, a, b = text.encode("utf-8"), start.encode("utf-8"), end.encode("utf-8")
    inside, pos = np.zeros(len(data) + 1, bool), 0
    while (i := data.find(a, pos)) >= 0:
        i += len(a)
        j = data.find(b, i)
        pos = len(data) if j < 0 else j + len(b)
        inside[i:pos] = True
    first = np.cumsum([0] + [len(p) for p in pieces])[:-1]
    return inside[np.minimum(first, len(data))]


def replayed(data: bytes, masks: list[np.ndarray], model: dict):
    """Trace of a replay -> one after the other, for each session: generation passes bool [pass, layer, expert], and counts [layer, expert] of the read tokens."""
    trace_header(data, model)
    n_main, n_expert = model["n_layer"] - model["n_auxiliary"], model["n_expert"]
    pos, current, last, used, read = TRACE_HEADER, -1, None, None, None
    while pos + 4 <= len(data):
        size, = struct.unpack_from("<I", data, pos)
        end = pos + 4 + size
        if end > len(data):
            break
        _, n_tokens, _, n_layers, first, _ = struct.unpack_from("<4HiI", data, pos + 4)
        p, pos, main = pos + 20, end, False
        for _ in range(n_layers):
            il, rows, n_used = struct.unpack_from("<3H", data, p)
            ids = np.frombuffer(data, "<u2", rows * n_used, p + 6).reshape(rows, n_used)
            p += 6 + 2 * rows * n_used
            if il >= n_main:
                continue
            if not main:
                main = True
                if last is None or first <= last:  # a new session starts again at 0
                    if current >= 0:
                        yield used, read
                    current += 1
                    if current >= len(masks):
                        raise ActivityError(tr("rejeu : trop de sessions dans la trace", "replay: too many sessions in the trace"))
                    index = (np.cumsum(masks[current]) - 1) // PASS_TOKENS
                    used, read = np.zeros((index[-1] + 1, n_main, n_expert), bool), np.zeros((n_main, n_expert), np.uint64)
                last = first
            if rows != n_tokens:  # the last layer of some models keeps only the output tokens
                continue
            mask = masks[current][first:first + rows]
            if len(mask) < rows or ids.size and ids.max() >= n_expert:
                raise ActivityError(tr("rejeu : la trace ne correspond pas aux tokens envoyes", "replay: the trace does not match the tokens that were sent"))
            used[np.repeat(index[first:first + rows][mask], n_used), il, ids[mask].ravel()] = True
            read[il] += np.bincount(ids[~mask].ravel(), minlength=n_expert).astype(np.uint64)
    if current + 1 != len(masks):
        raise ActivityError(tr(f"rejeu : {current + 1} session(s) dans la trace au lieu de {len(masks)}", f"replay: {current + 1} session(s) in the trace instead of {len(masks)}"))
    yield used, read


def _pieces(port: int, text: str) -> tuple[list[int], list[bytes]]:
    tokens = _post(port, "/tokenize", {"content": text, "parse_special": True, "add_special": False, "with_pieces": True})["tokens"]
    return [t["id"] for t in tokens], [t["piece"].encode("utf-8") if isinstance(t["piece"], str) else bytes(t["piece"]) for t in tokens]


def replay(config: Config, model: dict, sessions: list[Session], folder: Path, max_tokens: int = 16384, progress=print) -> int:
    """Reads the sessions on a local server and writes one profile of counters per session in the folder. Returns the number of profiles."""
    folder.mkdir(parents=True, exist_ok=True)
    config = config.copy()
    if config.get("--rpc"):
        raise HistoryError(tr("rejeu refuse avec un GPU distant : les sessions ne quittent pas cette machine", "replay refused with a remote GPU: the sessions do not leave this machine"))
    limit = min(max_tokens, int(config.get("-c", "0") or 0) - 64 if config.get("-c") else max_tokens)
    trace, log = folder.resolve() / "rejeu.tmp", folder.resolve() / "rejeu.log"
    trace.unlink(missing_ok=True)
    config.env.update({"LLAMA_EXPERT_TRACE": engine_path(trace), "LLAMA_EXPERT_TRACE_EVERY": "1", "LLAMA_EXPERT_TRACE_MAX_MIB": "4096"})
    masks, done, seconds, total = [], [], 0.0, 0
    try:
        with server(config, log) as port:
            start, end = answer_marks(port)
            for i, s in enumerate(sessions, 1):
                try:
                    text = _post(port, "/apply-template", {"messages": s.messages, "add_generation_prompt": False})["prompt"]
                except OSError:  # the template refuses the order of the messages
                    progress(tr(f"[{i}/{len(sessions)}] session ignoree : le gabarit du modele refuse sa forme", f"[{i}/{len(sessions)}] session ignored: the template of the model refuses its form"))
                    continue
                ids, pieces = _pieces(port, text)
                mask = answer_mask(text, pieces, start, end)[-limit:]
                if mask.sum() < 20 * PASS_TOKENS:
                    progress(tr(f"[{i}/{len(sessions)}] session ignoree : reponses trop courtes", f"[{i}/{len(sessions)}] session ignored: answers too short"))
                    continue
                t0 = time.monotonic()
                _post(port, "/completion", {"prompt": ids[-limit:], "n_predict": 1, "cache_prompt": False})
                seconds, total = seconds + time.monotonic() - t0, total + len(mask)
                masks.append(mask)
                done.append(s)
                progress(tr(f"[{i}/{len(sessions)}] {len(mask)} tokens relus dont {int(mask.sum())} de reponse, {total / seconds:.0f} tokens/s", f"[{i}/{len(sessions)}] {len(mask)} tokens read again, {int(mask.sum())} of them from answers, {total / seconds:.0f} tokens/s"))
            time.sleep(1.5)  # the trace is flushed every second
            _post(port, "/completion", {"prompt": "a", "n_predict": 1, "cache_prompt": False})
        if not done:
            return 0
        # the closing request is one more session, without answer
        parts = replayed(trace.read_bytes(), masks + [np.zeros(8, bool)], model)
        for s, (used, read) in zip([*done, None], parts, strict=True):
            if s is None:
                continue
            out = _Builder(used.shape[1], used.shape[2], 2000)
            for table in used:
                out.add(table, DECODE, PASS_TOKENS, 0)
            out.requests[0][PREFILL] += read
            out.finish(model, {"source": "replay", "name": "session", "kind": s.kind, "every": 1}).save(folder / f"{int(s.started)}-{s.key}.npz")
        log.unlink(missing_ok=True)
        return len(done)
    finally:
        trace.unlink(missing_ok=True)
