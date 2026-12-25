import json
import struct
import unittest

import numpy as np

from expert_profiler import history

from .test_core import MODEL, TempCase

HERMES = {"id": "20250601_120000_ab12cd34", "system_prompt": "You are an agent.", "started_at": 1748779200.5, "messages": [
    {"role": "user", "content": "list the files", "active": 1},
    {"role": "user", "content": "cancelled", "active": 0, "compacted": 0},
    {"role": "assistant", "content": None, "reasoning": "I need a tool", "active": 0, "compacted": 1,
     "tool_calls": json.dumps([{"id": "c1", "type": "function", "function": {"name": "run", "arguments": "{\"cmd\": \"ls\"}"}}])},
    {"role": "tool", "content": "a.txt", "tool_call_id": "c1", "tool_name": "run"},
    {"role": "assistant", "content": "There is one file."},
    {"role": "session_meta", "content": "ignored"}]}


class History(TempCase):
    def write(self, name, text):
        (self.dir / name).write_text(text, encoding="utf-8")
        return self.dir / name

    def test_hermes(self):
        later = {**HERMES, "id": "b", "started_at": 1748779999, "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "```py\n1\n```"}]}
        path = self.write("h.jsonl", json.dumps(later) + "\n" + json.dumps(HERMES) + "\n" + json.dumps(HERMES)[:50])  # cut last line
        first, second = history.read_history(path)
        self.assertEqual([m["role"] for m in first.messages], ["system", "user", "assistant", "tool", "assistant"])
        call = first.messages[2]
        self.assertEqual((call["tool_calls"][0]["function"]["name"], call["content"], call["reasoning_content"]), ("run", "", "I need a tool"))
        self.assertEqual(first.messages[3]["tool_call_id"], "c1")
        self.assertEqual((first.kind, second.kind, first.started), ("agent", "code", 1748779200.5))
        self.assertNotIn("20250601", first.key)
        self.assertNotIn("one file", repr(first))

    def test_other_formats(self):
        trajectory = {"timestamp": "2026-03-30T14:22:31.456789", "conversations": [{"from": "system", "value": "s"}, {"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]}
        s, = history.read_history(self.write("t.jsonl", json.dumps(trajectory)))
        self.assertEqual([m["role"] for m in s.messages], ["system", "user", "assistant"])
        lines = [{"type": "summary", "summary": "x"}, {"type": "user", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": "user", "content": "hi"}},
                 {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "t", "name": "read", "input": {"path": "a"}}]}},
                 {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "data"}]}]}}]
        s, = history.read_history(self.write("lines.jsonl", "\n".join(map(json.dumps, lines))))
        self.assertEqual([m["role"] for m in s.messages], ["user", "assistant", "tool"])
        self.assertEqual(json.loads(s.messages[1]["tool_calls"][0]["function"]["arguments"]), {"path": "a"})
        for bad in ("not json\nat all\n", "[]", json.dumps({"messages": [{"role": "user", "content": "alone"}]})):
            with self.assertRaises(history.HistoryError):
                history.read_history(self.write("bad.jsonl", bad))

    def test_answer_mask(self):
        text = "<u>é?</e><a>yes</e><u>b</e><a>no"
        pieces = [c.encode() for c in text]
        mask = history.answer_mask(text, pieces, "<a>", "</e>")
        self.assertEqual("".join(c for c, m in zip(text, mask) if m), "yes</e>no")

    def test_replayed(self):
        """Two sessions of 6 and 4 tokens, in ubatches of 4: the token at position p uses the experts p and p + 1."""
        def record(first, rows, context=0, layers=(0, 1)):
            body = struct.pack("<4HiI", context, rows, 1, len(layers), first, 0)
            for il in layers:
                body += struct.pack("<3H", il, rows, 2) + b"".join(struct.pack("<2H", p, p + 1) for p in range(first, first + rows))
            return struct.pack("<I", len(body)) + body
        data = b"MOETRACE" + struct.pack("<4I", 1, 3, 16, 0) + record(0, 4) + record(0, 4, 1, (2,)) + record(4, 2) + record(0, 4)
        masks = [np.array([0, 1, 1, 1, 1, 0], bool), np.array([0, 0, 0, 1], bool)]
        (used, read), (second, _) = list(history.replayed(data, masks, MODEL))
        self.assertEqual([np.flatnonzero(t[0]).tolist() for t in used], [[1, 2, 3, 4], [4, 5]])  # tokens 1 to 3, then 4
        self.assertEqual(np.flatnonzero(read[1]).tolist(), [0, 1, 5, 6])
        self.assertEqual(np.flatnonzero(second[0, 0]).tolist(), [3, 4])
        with self.assertRaises(ValueError):
            list(history.replayed(data, masks[:1] * 3, MODEL))

    def test_select(self):
        found = [history.Session(f"k{i}", i, [{"role": "assistant", "content": "x" * 3000}]) for i in range(10)]
        picked, total = history.select(found, self.dir, budget=3500)
        self.assertEqual([s.key for s in picked], ["k7", "k8", "k9"])
        self.assertLessEqual(total, 3500)
        (self.dir / "9-k9.npz").write_bytes(b"")
        self.assertEqual([s.key for s in history.select(found, self.dir, budget=1)[0]], ["k8"])


if __name__ == "__main__":
    unittest.main()
