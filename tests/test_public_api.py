"""The public surface: what can be imported, definitions stored by earlier versions, and the async clients."""
import asyncio
import inspect
import json
import os
import unittest

import fabric_search
from fabric_search import SearchClient, aio, indexes, indexing, knowledgebases
from fabric_search.indexes import SearchIndexClient
from fabric_search.indexes.models import SearchIndex, _Model
from fabric_search.knowledgebases import KnowledgeBaseClient
from fake_eventhouse import FakeEventhouse
from test_sdk import FakeKusto, make_docs, make_index

HERE = os.path.dirname(os.path.abspath(__file__))


class TestSurface(unittest.TestCase):
    def test_every_exported_name_exists_and_is_documented(self):
        for module in (fabric_search, indexes, knowledgebases, aio, indexing):
            self.assertTrue(module.__doc__, module.__name__)
            for name in module.__all__:
                obj = getattr(module, name)
                if inspect.isclass(obj) or inspect.isfunction(obj):
                    self.assertTrue(inspect.getdoc(obj), f"{module.__name__}.{name}")

    def test_names_of_the_azure_ai_search_sdk_are_gone(self):
        for name in ("SearchIndexerClient", "HnswAlgorithmConfiguration", "SearchIndexerSkillset", "SearchTable",
                     "SearchIndexerDataSourceConnection"):
            for module in (fabric_search, indexes, indexes.models, indexing):
                self.assertFalse(hasattr(module, name), f"{module.__name__}.{name}")

    def test_no_argument_has_the_old_prefix(self):
        for cls in (SearchClient, SearchIndexClient, KnowledgeBaseClient):
            for name, method in inspect.getmembers(cls, inspect.isfunction):
                self.assertFalse([p for p in inspect.signature(method).parameters if p.startswith("fabric_")],
                                 f"{cls.__name__}.{name}")

    def test_unknown_arguments_are_refused(self):
        docs, _ = make_docs()
        client = SearchClient.from_documents(make_index(), docs[:5])
        for bad in ({"fabric_debug": True}, {"query_source_authorization": "t"}, {"tpo": 3}):
            with self.assertRaises((TypeError, ValueError), msg=bad):
                list(client.search("alpha", **bad))
            with self.assertRaises(TypeError, msg=bad):
                client.get_document_count(**bad)


class TestFilterValues(unittest.TestCase):
    def test_odata_quotes_values(self):
        from datetime import date, datetime, timedelta, timezone
        attack = "x' or category ne 'y"
        text = fabric_search.odata("category eq {c} and year ge {y}", c=attack, y=2024)
        self.assertEqual(text, "category eq 'x'' or category ne ''y' and year ge 2024")
        docs, _ = make_docs()
        client = SearchClient.from_documents(make_index(), docs[:50])
        self.assertEqual(list(client.search(filter=text)), [])
        found = docs[3]["category"]
        self.assertTrue(list(client.search(filter=fabric_search.odata("category eq {c}", c=found))))
        when = datetime(2026, 1, 2, 3, tzinfo=timezone(timedelta(hours=1)))
        self.assertEqual(fabric_search.odata("{a} {b} {c} {d} {e}", a=when, b=date(2026, 1, 2), c=None, d=True, e=1.5),
                         "2026-01-02T02:00:00.000000Z 2026-01-02T00:00:00Z null true 1.5")
        for bad in (float("nan"), ["a"], object()):
            with self.assertRaises(TypeError):
                fabric_search.odata("x eq {v}", v=bad)


class TestAsyncClients(unittest.TestCase):
    def test_every_public_method_has_an_async_twin(self):
        for sync, asynchronous in ((SearchClient, aio.SearchClient), (SearchIndexClient, aio.SearchIndexClient),
                                   (KnowledgeBaseClient, aio.KnowledgeBaseClient)):
            names = {n for n, _ in inspect.getmembers(sync) if not n.startswith("_")}
            missing = {n for n in names if not hasattr(asynchronous, n)}
            self.assertEqual(missing, set(), sync.__name__)

    def test_index_client(self):
        async def run():
            async with aio.SearchIndexClient("https://x.kusto.fabric.microsoft.com", None,
                                             _connection=FakeKusto()) as client:
                await client.create_or_update_synonym_map(indexes.models.SynonymMap(name="s", synonyms=["a, b"]))
                return (await client.get_synonym_map("s")).synonyms
        self.assertEqual(asyncio.run(run()), ["a, b"])


class TestStoredDefinitions(unittest.TestCase):
    """Definitions saved by version 0.3 are read as today's classes."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(HERE, "data", "definitions_0_3.json"), encoding="utf-8") as fh:
            cls.stored = json.load(fh)

    def client(self):
        conn = FakeEventhouse()

        def put(kind, name, definition):
            conn.registry.append({"kind": kind, "name": name, "definition": definition, "etag": "1", "deleted": False})
        for name in ("docs", "hotels"):
            put("index", name, self.stored[name])
        put("synonymMap", "syn", self.stored["synonym_map"])
        put("sensitivityLabel", "L1", self.stored["label"])
        put("knowledgeBase", "kb", self.stored["knowledge_base"])
        for source in self.stored["knowledge_sources"]:
            put("knowledgeSource", source["name"], source)
        return SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, _connection=conn), conn

    def test_indexes(self):
        client, conn = self.client()
        for name in ("docs", "hotels"):
            old, index = self.stored[name], client.get_index(name)
            indexes._index_client.validate_index(index)
            self.assertEqual([(f.name, f.type) for f in index.fields], [(f["name"], f["type"]) for f in old["fields"]])
            self.assertEqual({p.name for p in index.vector_profiles},
                             {p["name"] for p in old["vector_search"]["profiles"]})
            self.assertEqual({c.name for c in index.semantic_configurations},
                             {c["name"] for c in (old.get("semantic_search") or {}).get("configurations") or []})
            self.assertEqual({p.name for p in index.scoring_profiles}, {p["name"] for p in old.get("scoring_profiles") or []})
            again = SearchIndex.from_json(json.loads(json.dumps(index.to_json())))
            self.assertEqual(again.to_json(), index.to_json(), "the new form is stable")
            client.create_or_update_index(index)
            self.assertIn("vector_profiles", conn.registry[-1]["definition"], "saving writes the new form")

    def test_search_over_an_old_definition(self):
        client, _ = self.client()
        docs, _ = make_docs()
        search = SearchClient.from_documents(client.get_index("docs"), docs, vectorizer=lambda t, v: docs[0]["contentVector"])
        self.assertEqual(next(iter(search.search(mode="vector", search_text="x", top=1)))["id"], "d0")

    def test_other_objects(self):
        client, _ = self.client()
        self.assertEqual(client.list_synonym_maps()[0].synonyms, ["a, b"])
        self.assertEqual(client.list_sensitivity_labels()[0].allowed_principals, ["all"])
        base = client.get_knowledge_base("kb")
        self.assertEqual(base.knowledge_sources, ["a"])
        kinds = {s.name: s.kind for s in client.list_knowledge_sources()}
        self.assertEqual(set(kinds), {s["name"] for s in self.stored["knowledge_sources"]})
        self.assertLessEqual(set(kinds.values()), {"searchIndex", "sharePoint", "web"})

    def test_conflicting_permission_option_is_an_error(self):
        broken = json.loads(json.dumps(self.stored["docs"]))
        broken["permission_filter_option"] = "enabled"
        with self.assertRaisesRegex(ValueError, "permission"):
            SearchIndex.from_json(broken)
        with self.assertRaisesRegex(ValueError, "unknown"):
            _Model.from_dict({"_type": "NoSuchClass"})


if __name__ == "__main__":
    unittest.main()
