"""Control of another PC: only a paired PC is obeyed, and only for the actions of the list."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gartymoe import remote
from gartymoe.lights import Lights, Picture
from gartymoe.remote import Client, Host, RemoteError, Settings


class Remote(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.calls = []
        self.host = Host(Settings(self.dir / "host.json"), self.act)
        self.serve()
        self.other = Settings(self.dir / "client.json")
        self.traffic = []
        real = remote._open

        def spy(url, data=None, headers=None, timeout=10):
            answer = real(url, data, headers, timeout)
            self.traffic.append((url, data, headers, answer))
            return answer
        p = mock.patch.object(remote, "_open", spy)
        p.start()
        self.addCleanup(p.stop)

    def serve(self):
        class Free(remote.Listener):
            def __init__(self, address, handler):
                super().__init__(("127.0.0.1", 0), handler)
        with mock.patch.object(remote, "Listener", Free):
            self.host.start()
        self.addCleanup(self.host.stop)
        self.port = self.host.server.server_address[1]

    def act(self, action, arguments):
        self.calls.append((action, arguments))
        if arguments.get("id") == "busy":
            raise RemoteError("busy", "x")
        return {"value": action}

    def pair(self, code=None) -> Client:
        ident = remote.pair(self.other, "127.0.0.1", code or self.host.new_code(), self.port)
        return Client(ident, self.other.hosts[ident])

    def refused(self, kind, action):
        with self.assertRaises(RemoteError) as e:
            action()
        self.assertEqual(e.exception.kind, kind)

    def test_pair_and_ask(self):
        code = self.host.new_code()
        client = self.pair(f"{code[:3]} {code[3:]}")
        self.assertEqual(client.do("status"), {"value": "status"})
        self.assertEqual(client.do("start", id="a"), {"value": "start"})
        self.assertEqual(self.calls, [("status", {}), ("start", {"id": "a"})])
        self.refused("busy", lambda: client.do("start", id="busy"))
        self.assertTrue(self.host.code == "")  # used once
        self.refused("closed", lambda: self.pair(code))
        # both sides remember it, nothing secret was sent
        key = Settings(self.dir / "host.json").peers[client.id]["key"]
        self.assertEqual(key, Settings(self.dir / "client.json").hosts[client.id]["key"])
        for secret in (code, key):
            self.assertNotIn(secret, str(self.traffic).replace("public", ""))
        self.host.forget(client.id)
        self.refused("forgotten", lambda: client.do("status"))

    def test_wrong_code(self):
        code = self.host.new_code()
        wrong = f"{(int(code) + 1) % 10**6:06}"
        for _ in range(remote.CODE_TRIES):
            self.refused("code", lambda: self.pair(wrong))
        self.refused("closed", lambda: self.pair(code))  # even the right one, after too many trials
        self.host.new_code()
        with mock.patch.object(remote.time, "monotonic", return_value=self.host.until + 1):
            self.refused("closed", lambda: self.pair(self.host.code or code))
        self.assertEqual((self.host.settings.peers, self.other.hosts), ({}, {}))

    def test_no_pairing_without_a_code(self):
        self.refused("closed", lambda: self.pair("000000"))
        for value in ("0", "1", f"{remote.P - 1:x}", f"{remote.P:x}", "zz"):
            self.host.new_code()
            status, _, _ = remote._open(f"http://127.0.0.1:{self.port}/pair", json.dumps({"name": "x", "public": value}).encode())
            self.assertEqual(status, 400, value)

    def test_nothing_else_is_obeyed(self):
        client = self.pair()
        client.do("status")
        url, data, headers, _ = self.traffic[-1]
        self.assertEqual(remote._open(url, data, headers)[0], 409)  # the same request again
        body = json.loads(data)
        for changed in ({**body, "number": body["number"] + 1}, {**body, "action": "stop"}):
            self.assertEqual(remote._open(url, json.dumps(changed).encode(), headers)[0], 401)  # changed on the way
        self.assertEqual(remote._open(url, data, {})[0], 401)
        for bad in (b"[]", b"{", b"{}", b"x" * (remote.MAX_BODY + 1)):
            try:
                self.assertEqual(remote._open(url, bad)[0], 400)
            except RemoteError as e:
                self.assertEqual(e.kind, "unreachable")  # closed before the end of a body that is too large
        self.refused("invalid", lambda: client.do("run"))
        self.assertEqual(self.calls, [("status", {})])

    def test_false_answer(self):
        client = self.pair()
        real = remote._open
        with mock.patch.object(remote, "_open", lambda url, *a, **k: (200, b'{"value": "x"}', "") if url.endswith("/do") else real(url, *a, **k)):
            self.refused("failed", lambda: client.do("status"))

    def test_restart(self):
        """A new start of the other GartyMoE, or a clock that goes back, does not need a new code."""
        client = self.pair()
        client.do("status")
        self.host.stop()
        self.refused("unreachable", lambda: client.do("status"))
        self.host = Host(Settings(self.dir / "host.json"), self.act)
        self.serve()
        client.port = self.port
        client.do("status")
        client.number = 0
        with mock.patch.object(remote.time, "time_ns", return_value=5):
            client.do("status")
        self.assertEqual(len(self.calls), 3)

    def test_find(self):
        with mock.patch.object(remote, "lan_address", return_value="127.0.0.9"):
            self.assertEqual({name for _, name in remote.find(self.port)}, {remote.name_here()})


class Experts(unittest.TestCase):
    def test_picture(self):
        lights = Lights((2, 16), ["CUDA0", "CPU"], np.eye(2, 16, dtype=np.int16))
        table = np.zeros((2, 16), np.uint32)
        table[1, 3] = 2
        lights.add(table)
        p = Picture()
        p.receive(json.loads(json.dumps(lights.since(p.when))))
        self.assertEqual((p.glow.max(), p.total, p.devices), (0, 2, ["CUDA0", "CPU"]))  # the past does not light up
        np.testing.assert_array_equal(p.device, np.eye(2, 16))
        lights.add(table)
        p.receive(lights.since(p.when))
        self.assertEqual(np.argwhere(p.glow).tolist(), [[1, 3]])
        p.receive(lights.since(p.when))
        self.assertLess(p.glow.max(), 1)  # goes out
        for bad in ({"shape": [1 << 20, 1 << 20]}, {"shape": [2, 16], "lit": "AA==", "use": "AA==", "now": 1, "total": 1}):
            with self.assertRaises(ValueError):
                p.receive(bad)


if __name__ == "__main__":
    unittest.main()
