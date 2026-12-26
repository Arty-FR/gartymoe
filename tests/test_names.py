"""Every global name used by a function must exist: a missing import is only seen at run time otherwise."""
import builtins
import dis
import importlib
import pkgutil
import types
import unittest

import gartymoe


def global_names(code: types.CodeType):
    for i in dis.get_instructions(code):
        if i.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            yield i.argval, code.co_name
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            yield from global_names(c)


class Names(unittest.TestCase):
    def test_no_undefined_name(self):
        missing = []
        for info in pkgutil.iter_modules(gartymoe.__path__):
            module = importlib.import_module(f"gartymoe.{info.name}")
            with open(module.__file__, encoding="utf-8") as f:
                code = compile(f.read(), module.__file__, "exec")
            for c in code.co_consts:
                if isinstance(c, types.CodeType):
                    local = set(c.co_names) if c.co_flags & 2 == 0 else set()  # the body of a class
                    missing += [f"{info.name}.{where}: {name}" for name, where in global_names(c) if not hasattr(module, name) and not hasattr(builtins, name) and name not in local]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
