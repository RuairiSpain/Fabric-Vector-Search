"""The guides: code compiles, imports and links work, and every feature of the matrix names a test that exists."""
import ast
import asyncio
import contextlib
import glob
import html
import importlib
import io
import json
import os
import re
import textwrap
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from test_identity_modes import ALICE, TEAM, make_index
from test_sdk import FakeKusto
from fabric_search import _destinations
from fabric_search._http import Response
from fabric_search.identity import StaticTokenCredential
from fabric_search.indexes import SearchIndexClient
from fabric_search.knowledgebases import KnowledgeBase, KnowledgeSource

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
GUIDES = sorted(glob.glob(os.path.join(ROOT, "docs", "search", "*.md")))
PAGES = GUIDES + sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))) + \
    [os.path.join(ROOT, "README.md")] + \
    sorted(glob.glob(os.path.join(ROOT, "samples", "**", "*.md"), recursive=True))
OLD_NAMES = re.compile(r"fabric_vecsearch|fabric_vecindex|fvx_perf|experiments/|SearchTable|SearchIndexerClient|"
                       r"FABRIC_VECSEARCH|query_source_authorization|HnswAlgorithm")


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "fabric_search":
            for a in node.names:
                yield node.module, a.name


def check_code(test, text, where):
    tree = ast.parse(text, where)
    for module, name in imports(tree):
        test.assertTrue(hasattr(importlib.import_module(module), name), f"{where}: {module}.{name}")


class TestDocs(unittest.TestCase):
    def test_python_blocks(self):
        for path in PAGES:
            for i, block in enumerate(re.findall(r"^ *```python\n(.*?)^ *```", read(path), re.S | re.M)):
                with self.subTest(os.path.relpath(path, ROOT), block=i):
                    check_code(self, textwrap.dedent(block), f"{os.path.basename(path)}#{i}")

    def test_code_in_the_architecture_diagram(self):
        """The boxes of the hosted agent are one program. It runs here with stand-ins for Azure and the Eventhouse."""
        diagram = re.search(r"```mermaid\n(.*?)```", read(os.path.join(ROOT, "docs", "02-architecture.md")), re.S)[1]
        boxes = [html.unescape(re.sub(r"</?b>", "", box.replace("<br/>", "\n"))).replace("\xa0", " ")
                 for box in re.findall(r'\["(<b># .*?)"\]', diagram)]
        self.assertEqual(len(boxes), 3)
        eventhouse = FakeKusto()
        eventhouse.registry.append({"kind": "index", "name": "plans", "definition": make_index().to_json(), "etag": "e",
                                    "deleted": False})
        admin = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, _connection=eventhouse)
        admin.create_or_update_knowledge_source(KnowledgeSource(name="plans", index_name="plans"))
        admin.create_or_update_knowledge_base(KnowledgeBase(name="support", knowledge_sources=["plans"],
                                                            reasoning_effort="minimal"))

        def connect(endpoint, *args, **kwargs):
            _destinations.check_kusto_endpoint(endpoint)
            return eventhouse
        names = {"EVENTHOUSE_HOST": "x.kusto.fabric.microsoft.com", "question": "plan",
                 "get_request_context": lambda: SimpleNamespace(user_id=ALICE),
                 "DefaultAzureCredential": lambda: StaticTokenCredential("agent")}
        program = re.sub(r"^from azure\..*$", "", "\n".join(boxes), flags=re.M)
        program = compile(program, "architecture diagram", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        graph = Response(200, {}, json.dumps({"id": ALICE, "value": [TEAM]}).encode())
        with patch.dict(_destinations._KUSTO_TRUSTED, clear=True), \
                patch("fabric_search._runtime.KustoConnection", connect), \
                patch("fabric_search.indexes._index_client.KustoConnection", connect), \
                patch("fabric_search._http.HttpPipeline.send", return_value=graph):
            asyncio.run(eval(program, names))
        self.assertEqual(names["result"].references, [])
        self.assertTrue(any(ALICE in kql and TEAM in kql for kql, _ in eventhouse.queries))
    def test_code_on_the_landing_page(self):
        page = read(os.path.join(ROOT, "website", "templates", "landing.html"))
        blocks = re.findall(r"{% filter python %}\n(.*?){% endfilter %}", page, re.S)
        self.assertEqual(len(blocks), 2)
        for i, block in enumerate(blocks):
            check_code(self, block, f"landing.html#{i}")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(blocks[1], {})     # the sample that needs no Fabric
        self.assertIn("Reset your password", out.getvalue())
        self.assertNotIn("Download an invoice", out.getvalue())

    def test_samples_and_tools_compile_and_import_what_exists(self):
        files = glob.glob(os.path.join(ROOT, "samples", "**", "*.py"), recursive=True) + \
            glob.glob(os.path.join(ROOT, "tools", "*.py")) + glob.glob(os.path.join(ROOT, "benchmarks", "*.py"))
        self.assertGreater(len(files), 8)
        for path in files:
            with self.subTest(os.path.relpath(path, ROOT)):
                check_code(self, read(path), path)
                self.assertIsNone(OLD_NAMES.search(read(path)))

    def test_notebooks(self):
        for path in glob.glob(os.path.join(ROOT, "notebooks", "**", "*.ipynb"), recursive=True):
            book = json.loads(read(path))
            cells = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
            text = "\n".join(line for cell in cells for line in cell.splitlines() if not line.startswith("%"))
            with self.subTest(os.path.relpath(path, ROOT)):
                check_code(self, text, path)
                self.assertIsNone(OLD_NAMES.search(read(path)))

    def test_links(self):
        for path in PAGES:
            for target in re.findall(r"\]\(([^)\s]+)\)", read(path)):
                if re.match(r"https?:", target):
                    continue
                name, _, anchor = target.partition("#")
                file = os.path.normpath(os.path.join(os.path.dirname(path), name)) if name else path
                with self.subTest(os.path.relpath(path, ROOT), link=target):
                    self.assertTrue(os.path.exists(file))
                    if anchor:
                        titles = re.findall(r"^#+ (.*)$", read(file), re.M)
                        self.assertIn(anchor, [re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-") for t in titles])

    def test_old_names_are_only_in_the_migration_guide(self):
        for path in PAGES:
            if not path.endswith("13-migration.md"):
                with self.subTest(os.path.relpath(path, ROOT)):
                    self.assertIsNone(OLD_NAMES.search(read(path)))

    def test_every_feature_has_a_test(self):
        defined = set()
        for path in glob.glob(os.path.join(ROOT, "tests*", "*.py")):
            defined |= set(re.findall(r"def (test_\w+)", read(path)))
        text = read(os.path.join(ROOT, "docs", "search", "12-feature-matrix.md")).split("## Not available")[0]
        rows = [r for r in text.splitlines() if r.startswith("| ") and not r.startswith("| Feature")]
        self.assertGreater(len(rows), 45)
        for row in rows:
            named = re.findall(r"`(test_\w+)`", row)
            with self.subTest(row.split("|")[1].strip()):
                self.assertTrue(named)
                self.assertEqual([n for n in named if n not in defined], [])


if __name__ == "__main__":
    unittest.main()
