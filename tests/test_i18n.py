"""Both languages: no text without a translation, and the same values in both."""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gartymoe
from gartymoe import i18n, session
from gartymoe.__main__ import main

FRENCH = re.compile(r"[àâçéèêëîïôùûœ]|(?<![\w-])(le|les|la|du|des|une|aucune?|est|et|pas|avec|sans|pour|sur|dans|par|modele|fichier|couches?|memoire|mesures?|lancer|ouvrir|vitesse|contexte|serveur|passe|poids|dossier|Mio|Gio)(?![\w.-])| [:?!]", re.I)
# names in the files of the user or in the engine, and data that is not shown
INTERNAL = {"rapide", "approfondi", "exhaustif", "Français", "Bonjour", "serveur{}"}


def text(node) -> str:
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def values(node) -> list[str]:
    return sorted(ast.dump(v.value) for v in ast.walk(node) if isinstance(v, ast.FormattedValue))


class Languages(unittest.TestCase):
    def test_every_text_is_translated(self):
        missing, english, different, count = [], [], [], 0
        for path in sorted(Path(gartymoe.__file__).parent.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body and isinstance(n.body[0], ast.Expr)}

            def visit(node, inside=False):
                nonlocal count
                if id(node) in docs:
                    return
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tr" and path.name != "i18n.py":
                    count += 1
                    french, other = node.args
                    if values(french) != values(other) and "or '" not in ast.unparse(node) and "Mio" not in ast.unparse(french):
                        different.append(f"{path.name}:{node.lineno}")
                    english.extend(f"{path.name}:{node.lineno} {text(n)}" for n in ast.walk(other) if FRENCH.search(text(n)) and text(n) not in INTERNAL)
                    return
                if text(node) in INTERNAL or text(node).startswith("[Desktop Entry]"):  # a menu entry holds its own translations
                    return
                if FRENCH.search(text(node)) and path.name != "i18n.py":
                    missing.append(f"{path.name}:{node.lineno} {text(node)}")
                    return
                for child in ast.iter_child_nodes(node):
                    visit(child)
            visit(tree)
        self.assertGreater(count, 250)
        self.assertEqual((missing, english, different), ([], [], []))

    def test_activities(self):
        for path in session.ACTIVITIES.glob("*.json"):
            self.assertIn("name_en", json.loads(path.read_text(encoding="utf-8")), path.name)

    def test_choice(self):
        self.addCleanup(i18n.set_language, "fr")
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ):
            i18n.load(d)
            self.assertEqual((i18n.tr("a", "b"), i18n.number(1.5), i18n.thousands(12345)), ("a", "1,5", "12 345"))
            del os.environ["GARTYMOE_LANG"]
            with mock.patch("gartymoe.i18n.system_language", return_value="en"):
                i18n.load(d)
                self.assertEqual((i18n.tr("a", "b"), i18n.number(1.5), i18n.thousands(12345)), ("b", "1.5", "12,345"))
                Path(d, i18n.SETTINGS).write_text('{"language": "fr"}', encoding="utf-8")
                i18n.load(d)
                self.assertEqual(i18n.language(), "fr")
                Path(d, i18n.SETTINGS).write_text("[1]", encoding="utf-8")  # damaged
                i18n.load(d)
                self.assertEqual(i18n.language(), "en")

    def test_command_line(self):
        for name, word in (("fr", "Ouvrir l'application"), ("en", "Open the application")):
            r = subprocess.run([sys.executable, "-m", "gartymoe", "--help"], env={**os.environ, "GARTYMOE_LANG": name, "PYTHONIOENCODING": "utf-8"}, capture_output=True, cwd=Path(gartymoe.__file__).parents[1])
            self.assertIn(word, r.stdout.decode("utf-8"))
        with mock.patch("gartymoe.__main__.data_folder", side_effect=RuntimeError), mock.patch.object(sys, "argv", ["gartymoe", "--version"]), mock.patch("sys.stdout"):
            self.addCleanup(i18n.set_language, "fr")
            with self.assertRaises(SystemExit) as end:
                main()
            self.assertEqual(end.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
