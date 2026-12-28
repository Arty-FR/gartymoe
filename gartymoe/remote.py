"""Control of a GartyMoE from another PC of the local network: watch, start a configuration that was already measured, stop.

Pairing happens once. The PC to control shows a short code, both sides turn it into a common key (SPEKE, a Diffie-Hellman whose generator
comes from the code): the code never travels, and listening to the network does not allow to guess it. Then every request and every answer
is signed with this key. The content is signed, not encrypted: local network only.

The other PC can only name one of the ACTIONS and one of the configurations listed by this PC, never a path, an option or a command.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import platform
import secrets
import socket
import socketserver
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from . import __version__
from .system import lan_address

PORT = 47800
CODE_SECONDS, CODE_TRIES = 300, 5
MAX_BODY = 64 << 10
ACTIONS = ("status", "list", "experts", "start", "stop")
# 2048-bit safe prime of RFC 3526
P = int("FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22514A08798E3404DDEF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
        "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7EDEE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3DC2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
        "83655D23DCA3AD961C62F356208552BB9ED529077096966D670C354E4ABC9804F1746C08CA18217C32905E462E36CE3BE39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
        "DE2BCBF6955817183995497CEA956AE515D2261898FA051015728E5A8AACAA68FFFFFFFFFFFFFFFF", 16)


class RemoteError(RuntimeError):
    """kind: unreachable, code, closed, forgotten, or the answer of the other PC (busy, port, missing, failed)."""
    def __init__(self, kind: str, detail: str = ""):
        super().__init__(detail or kind)
        self.kind, self.detail = kind, detail


def sign(key: bytes, *parts: bytes) -> str:
    return hmac.new(key, b"".join(len(p).to_bytes(4, "big") + p for p in parts), hashlib.sha256).hexdigest()


class Exchange:
    """One side of a pairing."""
    def __init__(self, code: str, salt: str):
        generator = pow(int.from_bytes(hashlib.sha512(f"GartyMoE pairing {salt} {code}".encode()).digest(), "big"), 2, P)
        self.secret = secrets.randbits(512) | 1
        self.public = pow(generator, self.secret, P)

    def key(self, client: int, host: int, other: int) -> bytes:
        if not 1 < other < P - 1:
            raise ValueError("invalid public value")
        size = P.bit_length() // 8
        return hashlib.sha256(b"".join(x.to_bytes(size, "big") for x in (client, host, pow(other, self.secret, P)))).digest()


def name_here() -> str:
    return (platform.node() or "PC")[:60]


class Settings:
    """PCs allowed to control this one, and PCs that this one controls."""
    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = {}
        self.enabled: bool = bool(d.get("enabled"))
        self.vpn: bool = bool(d.get("vpn"))
        self.peers: dict[str, dict] = d.get("peers", {})   # id -> name, key: they control this PC
        self.hosts: dict[str, dict] = d.get("hosts", {})   # id -> name, address, key: this PC controls them

    def save(self) -> None:
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
                json.dump({"enabled": self.enabled, "vpn": self.vpn, "peers": self.peers, "hosts": self.hosts}, f)
            os.replace(tmp, self.path)


class Listener(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows it would share the port with another program

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)  # without the search of the name of this machine, slow on some networks
        self.server_name, self.server_port = self.server_address[:2]


class Host:
    """The PC that is controlled."""
    def __init__(self, settings: Settings, act: Callable[[str, dict], dict], changed: Callable[[], None] = lambda: None):
        """act: does one of the ACTIONS, called from any thread, raises RemoteError. changed: the list of the PCs or the code changed."""
        self.settings, self.act, self.changed = settings, act, changed
        self.session = secrets.token_hex(16)  # a request recorded before a restart is worth nothing after it
        self.last: dict[str, int] = {}
        self.code, self.until, self.tries = "", 0.0, 0
        self.pending: dict[str, tuple[str, bytes]] = {}
        self.lock = threading.Lock()
        self.server: Listener | None = None

    def start(self, address: str = "0.0.0.0", port: int = 0) -> None:
        host = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 15

            def log_message(self, *_):
                pass

            def answer(self, status: int, body: dict, key: bytes = b"", request: str = ""):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if key:
                    self.send_header("X-Signature", sign(key, b"answer", request.encode(), data))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.answer(200, host.hello()) if self.path == "/hello" else self.answer(404, {})

            def do_POST(self):
                try:
                    size = int(self.headers.get("Content-Length", ""))
                    if not 0 < size <= MAX_BODY:
                        raise ValueError
                    data = self.rfile.read(size)
                    body = json.loads(data)
                    if self.path == "/pair":
                        self.answer(*host.pair(body))
                    elif self.path == "/finish":
                        self.answer(*host.finish(body))
                    elif self.path == "/do":
                        mark = self.headers.get("X-Signature", "")
                        self.answer(*host.do(data, body, mark), mark)
                    else:
                        self.answer(404, {})
                except (ValueError, KeyError, TypeError, AttributeError):
                    self.answer(400, {"error": "invalid"})
        self.server = Listener((address, port or PORT), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def hello(self) -> dict:
        return {"app": "GartyMoE", "version": __version__, "name": name_here(), "session": self.session}

    # pairing

    def new_code(self) -> str:
        with self.lock:
            self.code, self.until, self.tries = f"{secrets.randbelow(10**6):06}", time.monotonic() + CODE_SECONDS, 0
            self.pending.clear()
            return self.code

    def close_code(self) -> None:
        with self.lock:
            self.code = ""
            self.pending.clear()

    def pair(self, body: dict) -> tuple[int, dict]:
        with self.lock:
            # each exchange allows one guess
            if not self.code or time.monotonic() > self.until or self.tries >= CODE_TRIES:
                self.code = ""
                return 403, {"error": "closed"}
            self.tries += 1
            code = self.code
        client = int(body["public"], 16)
        exchange = Exchange(code, self.session)
        key = exchange.key(client, exchange.public, client)
        ident = secrets.token_hex(8)
        with self.lock:
            self.pending[ident] = (str(body["name"])[:60], key)
        return 200, {"id": ident, "name": name_here(), "public": f"{exchange.public:x}", "proof": sign(key, b"host")}

    def finish(self, body: dict) -> tuple[int, dict]:
        with self.lock:
            name, key = self.pending.pop(str(body["id"]), ("", b""))
            if not key or not hmac.compare_digest(sign(key, b"client"), str(body["proof"])):
                return 403, {"error": "code"}
            self.code = ""  # used once
            self.pending.clear()
            self.settings.peers[body["id"]] = {"name": name, "key": sign(key, b"key")}
        self.settings.save()
        self.changed()
        return 200, {}

    def forget(self, ident: str) -> None:
        self.settings.peers.pop(ident, None)
        self.settings.save()

    # requests

    def do(self, data: bytes, body: dict, mark: str) -> tuple[int, dict, bytes]:
        peer = self.settings.peers.get(str(body["peer"]))
        if not peer:
            return 401, {"error": "forgotten"}, b""
        key = bytes.fromhex(peer["key"])
        if not hmac.compare_digest(sign(key, b"request", data), mark):
            return 401, {"error": "signature"}, b""
        if body["session"] != self.session:
            return 409, {"error": "session"}, key
        with self.lock:
            number = int(body["number"])
            if number <= self.last.get(body["peer"], 0):
                return 409, {"error": "replay", "last": self.last[body["peer"]]}, key
            self.last[body["peer"]] = number
        if body["action"] not in ACTIONS:
            return 400, {"error": "invalid"}, key
        try:
            return 200, self.act(body["action"], body.get("arguments") or {}), key
        except RemoteError as e:
            return 422, {"error": e.kind, "detail": e.detail}, key


# the PC that controls

def _open(url: str, data: bytes | None = None, headers: dict | None = None, timeout: float = 10) -> tuple[int, bytes, str]:
    request = urllib.request.Request(url, data, {"Content-Type": "application/json", **(headers or {})})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy
    try:
        with opener.open(request, timeout=timeout) as r:
            return r.status, r.read(4 << 20), r.headers.get("X-Signature", "")
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.read(MAX_BODY), e.headers.get("X-Signature", "")
    except (OSError, ValueError) as e:
        raise RemoteError("unreachable", str(e)) from None


def hello(address: str, port: int = 0, timeout: float = 3) -> dict | None:
    """What answers at this address, None if it is not a GartyMoE."""
    try:
        status, data, _ = _open(f"http://{address}:{port or PORT}/hello", timeout=timeout)
        d = json.loads(data)
        return d if status == 200 and d.get("app") == "GartyMoE" else None
    except (RemoteError, ValueError, AttributeError):
        return None


def find(port: int = 0) -> list[tuple[str, str]]:
    """(address, name) of the other GartyMoE of the local network that accept to be controlled."""
    here = lan_address()
    if not here:
        return []
    base = here.rpartition(".")[0]

    def look(address):
        with socket.socket() as s:
            s.settimeout(0.8)
            if s.connect_ex((address, port or PORT)):
                return None
        d = hello(address, port)
        return (address, str(d.get("name", address))) if d else None
    with ThreadPoolExecutor(127) as pool:
        return [x for x in pool.map(look, (f"{base}.{i}" for i in range(1, 255) if f"{base}.{i}" != here)) if x]


def pair(settings: Settings, address: str, code: str, port: int = 0) -> str:
    """Returns the id of the PC, which can then be controlled."""
    port = port or PORT
    d = hello(address, port)
    if not d:
        raise RemoteError("unreachable")
    exchange = Exchange("".join(c for c in code if c.isdigit()), d["session"])
    status, data, _ = _open(f"http://{address}:{port}/pair", json.dumps({"name": name_here(), "public": f"{exchange.public:x}"}).encode())
    try:
        r = json.loads(data)
        if status != 200:
            raise RemoteError(r.get("error", "failed"))
        key = exchange.key(exchange.public, int(r["public"], 16), int(r["public"], 16))
        if not hmac.compare_digest(sign(key, b"host"), r["proof"]):
            raise RemoteError("code")
        status, _, _ = _open(f"http://{address}:{port}/finish", json.dumps({"id": r["id"], "proof": sign(key, b"client")}).encode())
        if status != 200:
            raise RemoteError("code")
    except (ValueError, KeyError, TypeError) as e:
        raise RemoteError("failed", str(e)) from None
    for old in [k for k, h in settings.hosts.items() if h["address"] == address]:
        del settings.hosts[old]
    settings.hosts[r["id"]] = {"name": str(r["name"])[:60], "address": address, "port": port, "key": sign(key, b"key")}
    settings.save()
    return r["id"]


class Client:
    """Signed requests to a paired PC. One at a time: the numbers must arrive in order."""
    def __init__(self, ident: str, host: dict):
        self.id, self.name, self.address, self.port, self.key = ident, host["name"], host["address"], host.get("port", PORT), bytes.fromhex(host["key"])
        self.session, self.number, self.lock = "", 0, threading.Lock()

    def do(self, action: str, **arguments) -> dict:
        with self.lock:
            for _ in range(2):
                if not self.session:
                    d = hello(self.address, self.port)
                    if not d:
                        raise RemoteError("unreachable")
                    self.session = d["session"]
                self.number = max(self.number + 1, time.time_ns())
                data = json.dumps({"peer": self.id, "session": self.session, "number": self.number, "action": action, "arguments": arguments}).encode()
                mark = sign(self.key, b"request", data)
                status, answer, signature = _open(f"http://{self.address}:{self.port}/do", data, {"X-Signature": mark}, 60)
                signed = hmac.compare_digest(sign(self.key, b"answer", mark.encode(), answer), signature)
                try:
                    r = json.loads(answer)
                except ValueError:
                    raise RemoteError("failed") from None
                if status == 200 and signed:
                    return r
                if status == 409 and signed:  # GartyMoE was restarted there, or the clock of this PC went back
                    if r.get("error") == "replay":
                        self.number = int(r["last"])
                    else:
                        self.session = ""
                    continue
                if status == 401 and not signed:
                    raise RemoteError("forgotten")
                raise RemoteError(str(r.get("error", "failed")) if signed else "failed", str(r.get("detail", "")) if signed else "")
            raise RemoteError("failed")
