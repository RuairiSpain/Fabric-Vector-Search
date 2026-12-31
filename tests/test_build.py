"""Building an index: reading the source, skills, the embedding cache, and the replacement of the documents."""
import io
import json
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from fake_eventhouse import FakeEventhouse
from test_sdk import DIM, hashing_vectorizer
from fabric_search import FeatureNotSupportedError, HttpResponseError, SearchClient
from fabric_search._engines.engine import LocalEngine
from fabric_search._http import HttpPipeline, Response
from fabric_search._ingest import build as build_module
from fabric_search._ingest.build import LocalTarget, run_build
from fabric_search._ingest.embedding_cache import KustoEmbeddingCache, MemoryEmbeddingCache, fingerprint, publish
from fabric_search._ingest.reader import Reader, apply_mapping_function, extract_text, parse_records
from fabric_search._ingest.skills import SkillRunner, split_text
from fabric_search.identity import CallableTokenCredential, StaticTokenCredential, wrap
from fabric_search.indexes import SearchIndexClient
from fabric_search.indexes.models import (AzureOpenAIEmbeddingSkill, AzureOpenAIVectorizer, DataSource, FieldMapping,
                                          SearchableField, SearchIndex, SimpleField, SplitSkill, VectorField,
                                          VectorSearchProfile, WebApiSkill, skill)
from fabric_search.indexes import _index_client

EH = "https://x.kusto.fabric.microsoft.com"
AOAI = dict(endpoint="https://aoai.openai.azure.com", deployment="emb", model="emb", dimensions=DIM)
GUID = "00000000-0000-0000-0000-0000000000{:02d}"


def embed_skill(**kw):
    return AzureOpenAIEmbeddingSkill(source="text", target="vector", **{**AOAI, **kw})


def records(n=6):
    return [{"id": f"a{i}", "text": f"Article number {i}. " + "Reset the password on the sign-in page. " * 3,
             "category": "account"} for i in range(n)]


def make_index(name="docs", *, chunked=True, skills=None, metric="cosine", extra=(), **source):
    if skills is None:
        skills = ([SplitSkill(source="text", max_length=60, overlap=0)] if chunked else []) + [embed_skill()]
    source = {"kind": "inline", "parent_key_field": "parent" if chunked else None, "skills": skills, **source}
    return SearchIndex(name=name, fields=[
        SimpleField(name="id", type="Edm.String", key=True, filterable=True),
        SimpleField(name="parent", type="Edm.String", filterable=True), SearchableField(name="text"),
        SimpleField(name="category", type="Edm.String", filterable=True), VectorField(name="vector", dimensions=DIM),
        *extra], vector_profiles=[VectorSearchProfile(metric=metric, vectorizer=AzureOpenAIVectorizer(**AOAI))],
        data_source=DataSource(**source))


class Embedder:
    def __init__(self):
        self.texts = []

    def __call__(self, texts, _skill):
        self.texts += texts
        return [hashing_vectorizer(t) for t in texts]


class BuildCase(unittest.TestCase):
    def setUp(self):
        self.conn, self.embedder = FakeEventhouse(), Embedder()
        self.client = SearchIndexClient(EH, StaticTokenCredential("t"), _connection=self.conn, embedder=self.embedder)
        sleep = patch.object(build_module.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def create(self, index=None, **kw):
        return self.client.create_index(index or make_index(**kw))

    def build(self, rows=None, name="docs", **kw):
        return self.client.build_index(name, records=records() if rows is None else rows, **kw)

    def rows(self, table="docs"):
        return self.conn.tables[table]["rows"]

    def staging(self):
        return [t for t in self.conn.tables if "_build_" in t or "_previous_" in t]


class TestBuild(BuildCase):
    def test_documents_are_complete_before_the_swap(self):
        self.create()
        result = self.build()
        self.assertEqual((result.status, result.row_count, result.failed_count), ("success", 6, 0), result.errors)
        self.assertEqual(result.document_count, len(self.rows()))
        self.assertGreater(result.document_count, 6)
        self.assertEqual({r["parent"] for r in self.rows()}, {f"a{i}" for i in range(6)})
        self.assertTrue(all(r["id"].startswith(r["parent"] + "_") and len(r["vector"]) == DIM for r in self.rows()))
        self.assertEqual(self.staging(), [])
        self.assertEqual({t for t, *_ in self.conn.ingested if not t.endswith("_embcache")},
                         {t for t, *_ in self.conn.ingested if "docs_build_" in t}, "never write to the live table")
        swap = next(c for c in self.conn.cmds if c.startswith(".rename tables"))
        self.assertRegex(swap, r"^\.rename tables docs_previous_\w+ = docs ifexists, docs = docs_build_\w+$")
        self.assertEqual(result.vector_index["vector"]["status"], "skipped")
        last = self.client.get_index_status("docs")["last_build"]
        self.assertEqual((last.status, last.document_count), ("success", result.document_count))

    def test_a_small_index_is_not_trained_automatically(self):
        self.create()
        with patch.object(SearchIndexClient, "_spark", return_value=object()), \
                patch.object(SearchIndexClient, "get_vector_index_manager",
                             side_effect=AssertionError("trained")) as manager:
            result = self.build()
        self.assertEqual(result.vector_index["vector"]["status"], "skipped")
        self.assertIn("below 50000", result.vector_index["vector"]["reason"])
        manager.assert_not_called()

    def test_a_rebuild_removes_deleted_rows_and_embeds_only_changed_text(self):
        self.create(chunked=False)
        rows = records()
        first = self.build(rows)
        self.assertEqual((first.embeddings_created, first.embeddings_reused), (6, 0))
        rows[0]["text"] = "Refunds take five days."
        again = self.build(rows[:5])
        self.assertEqual((again.embeddings_created, again.embeddings_reused), (1, 4))
        self.assertEqual(self.embedder.texts[6:], ["Refunds take five days."])
        self.assertEqual({r["id"] for r in self.rows()}, {f"a{i}" for i in range(5)})
        fresh = self.build(rows[:5], reuse_embeddings=False)
        self.assertEqual((fresh.embeddings_created, fresh.embeddings_reused), (5, 0))

    def test_another_embedding_model_reuses_nothing(self):
        self.create(chunked=False)
        self.build()
        changed = make_index(chunked=False, skills=[embed_skill(deployment="large", model="large")])
        changed.vector_profiles[0].vectorizer.deployment = changed.vector_profiles[0].vectorizer.model = "large"
        with self.assertRaisesRegex(ValueError, "embedding model of vector"):
            self.client.create_or_update_index(changed)
        self.client.create_or_update_index(changed, allow_index_downtime=True)
        result = self.build()
        self.assertEqual((result.embeddings_created, result.embeddings_reused), (6, 0))

    def test_search_finds_the_built_documents(self):
        index = self.create()
        self.build(records(3) + [{"id": "ship", "text": "Parcels are tracked by email.", "category": "shipping"}])
        engine = LocalEngine(index, [{k: v for k, v in r.items() if not k.startswith("fvs_")} for r in self.rows()])
        hits = list(SearchClient(None, "docs", engine=engine, vectorizer=hashing_vectorizer).search(
            "tracked parcels", filter="category eq 'shipping'"))
        self.assertEqual([h["parent"] for h in hits], ["ship"])

    def test_empty_source_needs_consent(self):
        self.create(chunked=False)
        self.assertEqual(self.build([]).status, "success")           # nothing is lost
        self.build()
        refused = self.build([])
        self.assertEqual((refused.status, refused.document_count), ("failed", 0))
        self.assertIn("allow_empty", refused.errors[0]["message"])
        self.assertEqual(len(self.rows()), 6)
        self.assertEqual(self.build([], allow_empty=True).status, "success")
        self.assertEqual(self.rows(), [])

    def test_failed_rows_stop_the_build_unless_tolerated(self):
        rows = records()
        rows[2]["id"] = None
        self.create(chunked=False)
        result = self.build(rows)
        self.assertEqual((result.status, result.failed_count, self.rows(), self.staging()), ("failed", 1, [], []))
        self.assertIn("max_failed_items=0", result.errors[0]["message"])
        self.assertIn("no value for the key field", result.errors[1]["message"])
        self.create(name="tolerant", chunked=False, max_failed_items=1)
        result = self.build(rows, "tolerant")
        self.assertEqual((result.status, result.document_count, result.failed_count), ("success", 5, 1))

    def test_duplicate_keys_stop_the_build(self):
        self.create(chunked=False, max_failed_items=-1)
        result = self.build(records(2) + records(1))
        self.assertEqual(result.status, "failed")
        self.assertIn("same document key 'a0'", result.errors[0]["message"])

    def test_a_source_that_breaks_off_keeps_the_previous_documents(self):
        self.create(chunked=False)
        self.build()

        def broken():
            yield {"id": "new", "text": "one"}
            raise OSError("connection lost")
        result = self.build(broken())
        self.assertEqual(result.status, "failed")
        self.assertIn("reading the source failed: OSError", result.errors[0]["message"])
        self.assertEqual((len(self.rows()), self.staging()), (6, []))

    def test_configuration_errors(self):
        for change, message in ((dict(data_source=None), "no data_source"), ({}, "records= is for an inline"),):
            index = make_index(**({} if change else {"kind": "eventhouseTable", "table": "Src"}))
            for k, v in change.items():
                setattr(index, k, v)
            index.name = "x" + str(len(message))
            self.client.create_index(index)
            with self.assertRaisesRegex(ValueError, message):
                self.build(name=index.name)
        with self.assertRaisesRegex(ValueError, "parent_key_field needs a SplitSkill"):
            self.client.create_index(make_index("y", skills=[], parent_key_field="parent"))
        index = make_index("z")
        index.source_table = "Existing"
        with self.assertRaises(FeatureNotSupportedError):
            self.client.create_index(index)
        self.create()
        with self.assertRaisesRegex(ValueError, "not stored; pass records="):
            result = self.client.build_index("docs")
            raise ValueError(result.errors[0]["message"])
        with self.assertRaisesRegex(RuntimeError, "Spark"):
            self.build(train="always")


class TestReplacement(BuildCase):
    """What can go wrong between the new table and the live one."""

    def setUp(self):
        super().setUp()
        self.create(chunked=False)
        self.build()
        self.live = self.conn.tables["docs"]

    def failed(self, result, message):
        self.assertEqual(result.status, "failed")
        self.assertRegex(result.errors[0]["message"], message)

    def test_unverified_table_is_dropped(self):
        write = self.conn.ingest_stream
        self.conn.ingest_stream = lambda table, rows, *a: write(table, rows[1:] if "_build_" in table else rows, *a)
        self.failed(self.build(), "holds 5 rows with 5 keys instead of 6")
        self.assertIs(self.conn.tables["docs"], self.live)
        self.assertEqual(self.staging(), [])

    def test_documents_written_meanwhile_are_not_lost(self):
        def rows():
            yield from records()
            self.conn.ingest_stream("docs", [{"id": "late"}], "FvsJsonMapping")
        self.failed(self.build(rows()), "written to the index during the build")
        self.assertIn("late", {r["id"] for r in self.rows()})

    def test_changed_definition_stops_the_swap(self):
        def rows():
            yield from records()
            index = self.client.get_index("docs")
            index.description = "changed"
            self.client.create_or_update_index(index)
        self.failed(self.build(rows()), "definition changed")

    def test_lost_reply_after_the_swap_is_a_success(self):
        def lost(run):
            run()
            raise OSError("connection reset")
        self.conn.fail[".rename tables"] = lost
        result = self.build(records(2))
        self.assertEqual((result.status, len(self.rows()), self.staging()), ("success", 2, []))

    def test_refused_swap_keeps_the_live_table(self):
        self.conn.fail[".rename tables"] = HttpResponseError("not a table admin", status_code=403)
        self.failed(self.build(records(2)), "not a table admin")
        self.assertIs(self.conn.tables["docs"], self.live)
        self.assertEqual(self.staging(), [])

    def test_unknown_outcome_drops_nothing(self):
        def unreachable(run):
            self.conn.fail[".show tables"] = OSError("offline")
            raise OSError("connection reset")
        self.conn.fail[".rename tables"] = unreachable
        self.failed(self.build(records(2)), "Check whether table")
        self.assertEqual(len(self.staging()), 1)

    def test_a_table_of_an_earlier_version_is_kept(self):
        self.live["doc"] = ""
        result = self.build(records(2))
        self.assertEqual(result.status, "success")
        self.assertIn("was not created by", " ".join(result.warnings))
        self.assertEqual([self.conn.tables[t] is self.live for t in self.staging()], [True])

    def test_row_level_security_covers_every_moment(self):
        self.conn.functions["FvsRls_docs"] = ""
        self.live["rls"] = ("FvsRls_docs", "docs")
        protected = []
        write = self.conn.ingest_stream

        def ingest(table, rows, *a):
            if "_build_" in table:
                protected.append(self.conn.tables[table]["rls"])
            write(table, rows, *a)
        self.conn.ingest_stream = ingest
        self.assertEqual(self.build(records(3)).status, "success")
        self.assertTrue(protected and all(p and p[0] == "FvsRls_docs" for p in protected))
        self.assertEqual(self.conn.tables["docs"]["rls"], ("FvsRls_docs", "docs"))

    def test_policy_that_cannot_be_set_fails_closed(self):
        self.conn.functions["FvsRls_docs"] = ""
        self.live["rls"] = ("FvsRls_docs", "docs")
        self.conn.fail[".alter table docs policy row_level_security"] = HttpResponseError("busy", status_code=429)
        self.failed(self.build(records(3)), r"enable_row_level_security\('docs'\)")
        with self.assertRaises(HttpResponseError):
            self.conn.query("docs | count")
        del self.conn.fail[".alter table docs policy row_level_security"]

    def test_one_build_at_a_time(self):
        later = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        put = self.client._reg.put
        put(_index_client.CLAIM_KIND, "docs", {"owner": "other", "released": False, "expires_at": later})
        with self.assertRaisesRegex(RuntimeError, "another build"):
            self.build()
        self.assertTrue(self.client.get_index_status("docs")["build_running"])
        put(_index_client.CLAIM_KIND, "docs", {"owner": "other", "released": True, "expires_at": later})
        self.assertEqual(self.build().status, "success")
        past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
        put(_index_client.CLAIM_KIND, "docs", {"owner": "crashed", "released": False, "expires_at": past})
        self.assertEqual(self.build().status, "success")
        self.assertFalse(self.client.get_index_status("docs")["build_running"])

    def test_interrupted_build_releases_its_claim(self):
        def rows():
            yield records(1)[0]
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.build(rows())
        self.assertEqual(self.staging(), [])
        self.assertFalse(self.client.get_index_status("docs")["build_running"])

    def test_foreign_table_is_not_changed(self):
        self.conn.add_table("other", [{"id": "1"}])
        before = dict(self.conn.tables["other"]["columns"])
        with self.assertRaisesRegex(ValueError, "does not change a table that it did not create"):
            self.client.create_index(make_index("other"))
        self.assertEqual(self.conn.tables["other"]["columns"], before)

    def test_update_that_does_not_fit_the_documents(self):
        for change, message in ((dict(metric="euclidean"), "metric of vector"),
                                (dict(extra=[SimpleField(name="year", type="Edm.Int32")]), None)):
            index = make_index(chunked=False, **change)
            if message is None:
                self.client.create_or_update_index(index)
                self.assertIn("year", self.conn.tables["docs"]["columns"])
            else:
                with self.assertRaisesRegex(ValueError, message):
                    self.client.create_or_update_index(index)
        for field, value in (("type", "Edm.Int32"), ("analyzer_name", "keyword")):
            index = make_index(chunked=False)
            setattr(index.field("category" if field == "type" else "text"), field, value)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "allow_index_downtime"):
                self.client.create_or_update_index(index)


class TestSkills(unittest.TestCase):
    def run_local(self, index, rows, *, functions=(), cache=None, http=None, embedder=None, allowed=None, **kw):
        engine = LocalEngine(index, [])
        runner = SkillRunner(http, None, index.data_source.skills, functions=functions, cache=cache,
                             embedder=embedder or Embedder(), allowed_destinations=allowed)
        index.data_source._records = rows
        result = run_build(index, Reader(index.data_source, http, None), runner, LocalTarget(engine), cache=cache, **kw)
        return result, engine.docs

    def test_python_skill(self):
        @skill(outputs=["category"])
        def classify(record):
            record["text"] = "changes to the argument are ignored"
            return {"category": "billing" if "invoice" in record["id"] else "other", "extra": "ignored"}

        index = make_index(chunked=False, skills=[classify, embed_skill()])
        stored = SearchIndex.from_json(json.loads(json.dumps(index.to_json())))
        with self.assertRaisesRegex(ValueError, r"skills=\[classify\]"):
            self.run_local(stored, records(1))
        with self.assertRaisesRegex(ValueError, "no Python skill named"):
            self.run_local(make_index(), records(1), functions=[classify])
        result, docs = self.run_local(stored, [{"id": "invoice-1", "text": "pay"}, {"id": "b", "text": "x"}],
                                      functions=[classify])
        self.assertEqual(result.status, "success", result.errors)
        self.assertEqual({k: (d["category"], d["text"]) for k, d in docs.items()},
                         {"invoice-1": ("billing", "pay"), "b": ("other", "x")})

    def test_python_skill_errors_belong_to_their_row(self):
        @skill(outputs=["category"], name="classify")
        def fn(record):
            return {"a0": None, "a1": {}, "a2": {"category": "ok"}}[record["id"]]
        result, docs = self.run_local(make_index(chunked=False, skills=[fn], max_failed_items=-1), records(3))
        self.assertEqual([e["key"] for e in result.errors], ["a0", "a1"])
        self.assertIn("must return a dict", result.errors[0]["message"])
        self.assertIn("did not return ['category']", result.errors[1]["message"])
        self.assertEqual(list(docs), ["a2"])

    def test_web_api_skill(self):
        sent = []

        def transport(method, url, headers, body):
            values = json.loads(body)["values"]
            sent.append(values)
            return Response(200, {}, json.dumps({"values": [
                {"recordId": v["recordId"], "data": {"category": v["data"]["id"].upper()}} for v in reversed(values)]}
            ).encode())
        web = WebApiSkill(url="https://skill.example.com/c", inputs=["id"], outputs=["category"], batch_size=2)
        result, docs = self.run_local(make_index(chunked=False, skills=[web]), records(3), http=HttpPipeline(transport=transport),
                                      allowed={"https://skill.example.com": None})
        self.assertEqual(result.status, "success", result.errors)
        self.assertEqual([len(v) for v in sent], [2, 1])
        self.assertEqual(sent[0][0]["data"], {"id": "a0"}, "only the inputs are sent")
        self.assertEqual([d["category"] for d in docs.values()], ["A0", "A1", "A2"])

    def test_incomplete_web_api_answers_are_errors(self):
        web = WebApiSkill(url="https://skill.example.com/c", inputs=["id"], outputs=["category"])
        good = {"recordId": "0", "data": {"category": "x"}}
        for answer, message in (({"values": []}, "count"), ({"values": [{**good, "recordId": "9"}]}, "record ID"),
                                ({"values": [{"recordId": "0"}]}, "data object"), ([], "count"),
                                ({"values": [{**good, "errors": [{"message": "x"}]}]}, "record error"),
                                ({"values": [{"recordId": "0", "data": {}}]}, "did not return")):
            http = HttpPipeline(transport=lambda *a: Response(200, {}, json.dumps(answer).encode()))
            with self.subTest(answer=answer):
                result, docs = self.run_local(make_index(chunked=False, skills=[web]), records(1), http=http,
                                              allowed={"https://skill.example.com": None})
                self.assertEqual((result.status, docs), ("failed", {}))
                self.assertIn(message, result.errors[1]["message"])

    def test_embedding_answers_are_checked(self):
        for vectors in ([[1.0] * (DIM - 1)], [[float("nan")] * DIM], [["1"] * DIM], [[1e300] * DIM], ["ab"], [],
                        [[0.0] * DIM], [[1e-60] * DIM]):
            with self.subTest(vectors=str(vectors)[:40]):
                result, docs = self.run_local(make_index(chunked=False), records(1), embedder=lambda t, s: vectors)
                self.assertEqual((result.status, docs), ("failed", {}))
        result, docs = self.run_local(make_index(chunked=False, metric="euclidean"), records(1),
                                      embedder=lambda t, s: [[0.0] * DIM])
        self.assertEqual((result.status, len(docs)), ("success", 1))

    def test_azure_openai_answers_are_matched_by_index(self):
        def transport(method, url, headers, body):
            texts = json.loads(body)["input"]
            self.assertIn("/openai/deployments/emb/embeddings?api-version=", url)
            data = [{"index": i, "embedding": [float(i + 1)] * DIM} for i in range(len(texts))]
            return Response(200, {}, json.dumps({"data": order(data)}).encode())
        http = HttpPipeline(transport=transport)
        runner = SkillRunner(http, wrap(StaticTokenCredential("t")), [embed_skill()])
        for order, ok in ((lambda d: d[::-1], True), (lambda d: d[:1], False), (lambda d: [d[0], d[0]], False),
                          (lambda d: [d[0], {**d[1], "index": True}], False)):
            if ok:
                out = runner.run([{"text": "a"}, {"text": "b"}])
                self.assertEqual([r[0][0]["vector"][0] for r in out], [1.0, 2.0])
            else:
                with self.assertRaises(ValueError):
                    runner.run([{"text": "a"}, {"text": "b"}])

    def test_unusable_stored_vector_is_embedded_again(self):
        cache = MemoryEmbeddingCache()
        index, rows = make_index(chunked=False), records(2)
        for bad in ([1.0], [float("nan")] * DIM, "text", [0.0] * DIM):
            cache.data = {fingerprint(embed_skill(), rows[0]["text"]): bad}
            with self.subTest(bad=str(bad)[:20]):
                result, docs = self.run_local(index, rows, cache=cache)
                self.assertEqual((result.status, len(docs)), ("success", 2), result.errors)
                self.assertEqual(len(cache.data[fingerprint(embed_skill(), rows[0]["text"])]), DIM)

    def test_your_own_code_runs_once_per_row(self):
        calls, cache, rows = [], MemoryEmbeddingCache(), records(2)

        @skill(outputs=["category"])
        def count(record):
            calls.append(record["id"])
            return {"category": "x"}
        cache.data = {fingerprint(embed_skill(), r["text"]): [0.0] * DIM for r in rows}
        result, docs = self.run_local(make_index(chunked=False, skills=[count, embed_skill()]), rows, cache=cache)
        self.assertEqual((result.status, calls, result.embeddings_reused), ("success", ["a0", "a1"], 0))

    def test_equal_chunks_are_embedded_once_and_empty_text_never(self):
        embedder = Embedder()
        rows = [{"id": "1", "text": "same"}, {"id": "2", "text": "same"}, {"id": "3", "text": " "}, {"id": "4"}]
        result, docs = self.run_local(make_index(chunked=False), rows, embedder=embedder)
        self.assertEqual((result.status, embedder.texts), ("success", ["same"]))
        self.assertEqual(docs["1"]["vector"], docs["2"]["vector"])
        self.assertIsNone(docs["3"].get("vector"))

    def test_split_text(self):
        text = "First sentence. Second sentence. Third one here."
        self.assertEqual(split_text(text, "sentences", 0, 0, 0, "characters"),
                         ["First sentence.", "Second sentence.", "Third one here."])
        self.assertEqual(split_text(text, "pages", 33, 0, 0, "characters"),
                         ["First sentence. Second sentence.", "Third one here."])
        self.assertEqual(split_text("x" * 25, "pages", 10, 0, 0, "characters"), ["x" * 10, "x" * 10, "x" * 5])
        self.assertEqual(len(split_text("x" * 25, "pages", 10, 0, 1, "characters")), 1)
        self.assertTrue(split_text(text, "pages", 33, 9, 0, "characters")[1].startswith("sentence. Third"))
        self.assertEqual(split_text("", "pages", 10, 0, 0, "characters"), [])


class TestEmbeddingCache(unittest.TestCase):
    def test_lookups_are_batched_and_model_settings_change_the_fingerprint(self):
        conn = FakeEventhouse()
        cache = KustoEmbeddingCache(conn, "idx_embcache", lookup_size=2)
        items = {fingerprint(embed_skill(), f"text {i}"): [float(i)] * 3 for i in range(5)}
        cache.put_many(items)
        before = len(conn.queries)
        self.assertEqual(cache.get_many([*items, "not-a-hash'; drop"]), items)
        self.assertEqual(len(conn.queries) - before, 3)
        base = fingerprint(embed_skill(), "hello")
        self.assertEqual(base, fingerprint(embed_skill(endpoint="https://AOAI.openai.azure.com/"), "hello"))
        for other in (embed_skill(deployment="b"), embed_skill(model="b"), embed_skill(dimensions=8)):
            self.assertNotEqual(base, fingerprint(other, "hello"))
        self.assertNotEqual(base, fingerprint(embed_skill(), "hello "))

    def test_publication_is_bounded_and_never_fails_the_build(self):
        sizes = []

        class Cache(MemoryEmbeddingCache):
            def put_many(self, items):
                sizes.append(len(items))
                if len(sizes) == 2:
                    raise OSError("busy")
                super().put_many(items)
        warnings, cache = [], Cache()
        with patch("fabric_search._engines.engine.INGEST_MAX_DOCS", 2), \
                patch("fabric_search._engines.engine.INGEST_MAX_BYTES", 2000):
            publish(cache, {**{f"{i:064d}": [1.0] for i in range(5)}, "f" * 64: [1.5] * 1000}, warnings)
        self.assertEqual((sizes, len(cache.data)), ([2, 2, 1], 3))
        self.assertIn("2 failed, 1 too large", warnings[0])

    def test_embeddings_of_a_failed_build_are_kept(self):
        cache, engine = MemoryEmbeddingCache(), LocalEngine(make_index(chunked=False), [])
        index = make_index(chunked=False, records=records(2) + [{"text": "no key"}])
        embedder = Embedder()
        for expected in (2, 2):                                         # the second build embeds nothing
            runner = SkillRunner(None, None, index.data_source.skills, embedder=embedder, cache=cache)
            result = run_build(index, Reader(index.data_source, None, None), runner, LocalTarget(engine), cache=cache,
                               rows_per_batch=2)
            self.assertEqual((result.status, len(cache.data), len(embedder.texts)), ("failed", 2, expected))

    def test_new_embeddings_are_cached_while_the_build_runs(self):
        published = []

        class Cache(MemoryEmbeddingCache):
            def put_many(self, items):
                published.append((len(items), len(embedder.texts)))
                super().put_many(items)
        index = make_index(chunked=False, records=records(5))
        cache, engine, embedder = Cache(), LocalEngine(make_index(chunked=False), []), Embedder()
        runner = SkillRunner(None, None, index.data_source.skills, embedder=embedder, cache=cache)
        with patch.object(build_module, "CACHE_FLUSH_SIZE", 2):
            result = run_build(index, Reader(index.data_source, None, None), runner, LocalTarget(engine), cache=cache,
                               rows_per_batch=2)
        self.assertEqual(result.status, "success", result.errors)
        self.assertEqual(published, [(2, 2), (2, 4), (1, 5)])          # (published, embedded so far)


def docx(text):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("word/document.xml", '<w:document xmlns:w="x"><w:body><w:p><w:r><w:t>' + text +
                   "</w:t></w:r></w:p></w:body></w:document>")
    return b.getvalue()


class TestSources(unittest.TestCase):
    MODIFIED = "Sat, 19 Dec 2026 10:00:00 GMT"

    def test_onelake_files(self):
        files = {"lh/Files/docs/a.html": b"<html><script>x</script><h1>Title</h1><p>Hello <b>world</b>.</p></html>",
                 "lh/Files/docs/b.docx": docx("Word document text."), "lh/Files/docs/c.bin": b"\x00\x01"}
        urls, scopes = [], []

        def transport(method, url, headers, body):
            urls.append(url)
            self.assertEqual(headers["Authorization"], "Bearer t")
            if "resource=filesystem" in url:
                names = list(files)[2:] if "continuation=next" in url else list(files)[:2]
                more = {} if "continuation=next" in url else {"x-ms-continuation": "next"}
                return Response(200, more, json.dumps({"paths": [
                    {"name": n, "lastModified": self.MODIFIED, "contentLength": len(files[n])} for n in names]
                    + [{"name": "lh/Files/docs", "isDirectory": "true"}]}).encode())
            return Response(200, {}, files[url.split("/ws/", 1)[1]])
        ds = DataSource(kind="oneLakeFiles", workspace="ws", lakehouse="lh", path="docs")
        reader = Reader(ds, HttpPipeline(transport=transport),
                        wrap(CallableTokenCredential(lambda s: scopes.append(s) or "t")))
        rows = list(reader.read())
        self.assertEqual([r["metadata_storage_name"] for r in rows], ["a.html", "b.docx"])
        self.assertIn("Hello world", rows[0]["content"])
        self.assertNotIn("x</script>", rows[0]["content"])
        self.assertEqual(rows[1]["content"], "Word document text.")
        self.assertEqual(rows[0]["metadata_storage_last_modified"], "2026-12-19T10:00:00Z")
        self.assertIn("unsupported file type .bin", reader.warnings[0])
        self.assertTrue(urls[0].startswith("https://onelake.dfs.fabric.microsoft.com/ws?resource=filesystem"))
        self.assertEqual(set(scopes), {"https://storage.azure.com/.default"})

    def test_blob_records_get_keys_from_their_position(self):
        def transport(method, url, headers, body):
            if "comp=list" in url:
                return Response(200, {}, f"""<EnumerationResults><Blobs><Blob><Name>in/x.jsonl</Name><Properties>
                    <Last-Modified>{self.MODIFIED}</Last-Modified><Content-Length>9</Content-Length></Properties></Blob>
                    </Blobs><NextMarker/></EnumerationResults>""".encode())
            return Response(200, {}, b'{"text": "one"}\n\n{"text": "two"}\n')
        ds = DataSource(kind="azureBlob", endpoint="https://account.blob.core.windows.net", path="c/in",
                        parsing_mode="jsonLines")
        http, cred = HttpPipeline(transport=transport), wrap(StaticTokenCredential("t"))
        index = make_index(chunked=False)
        index.data_source = ds
        engine = LocalEngine(index, [])
        result = run_build(index, Reader(ds, http, cred), SkillRunner(http, cred, []), LocalTarget(engine))
        self.assertEqual((result.status, sorted(d["text"] for d in engine.docs.values())), ("success", ["one", "two"]), result.errors)
        self.assertTrue(all(set(k) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
                            for k in engine.docs))

    def test_large_eventhouse_table_is_read_in_slices(self):
        conn = FakeEventhouse()
        conn.add_table("Source Docs", [{"id": str(i), "deleted": i == 3} for i in range(50)])
        ds = DataSource(kind="eventhouseTable", table="Source Docs", delete_column="deleted")
        with patch("fabric_search._ingest.reader.ROWS_PER_QUERY", 20):
            rows = list(Reader(ds, None, None, kusto_factory=lambda e, d: conn, key_column="id").read())
        self.assertEqual(sorted(int(r["id"]) for r in rows), [i for i in range(50) if i != 3])
        self.assertEqual(sum("hash(" in c for c, _ in conn.queries), 3)

    def test_formats_and_mapping_functions(self):
        self.assertEqual(parse_records("a", '[{"a": 1}]', "jsonArray"), [{"a": 1}])
        self.assertEqual(parse_records("a", "a;b\n1;2\n", "delimitedText", ";"), [{"a": "1", "b": "2"}])
        with self.assertRaises(ValueError):
            parse_records("a", "{}", "jsonArray")
        with self.assertRaises(UnicodeDecodeError):
            extract_text("a.txt", b"\xff", [])
        for name, params, value, want in (("base64Encode", None, "a/b?", "YS9iPw"), ("base64Decode", None, "YS9iPw", "a/b?"),
                                          ("urlEncode", None, "a b/", "a%20b%2F"), ("urlDecode", None, "a%20b", "a b"),
                                          ("extractTokenAtPosition", {"delimiter": "-", "position": 1}, "a-b", "b"),
                                          ("jsonArrayToStringCollection", None, "[1, 2]", ["1", "2"])):
            self.assertEqual(apply_mapping_function(name, params, value), want, name)
        with self.assertRaises(ValueError):
            apply_mapping_function("nope", None, "x")

    def test_mapped_key(self):
        index = make_index(chunked=False, skills=[], field_mappings=[FieldMapping(source="url", target="id",
                                                                                  function="base64Encode")],
                           records=[{"url": "https://a/b", "text": "x"}])
        engine = LocalEngine(index, [])
        run_build(index, Reader(index.data_source, None, None), SkillRunner(None, None, []), LocalTarget(engine))
        self.assertEqual(list(engine.docs), ["aHR0cHM6Ly9hL2I"])


class TestFabricJob(unittest.TestCase):
    def client(self, statuses):
        calls, statuses = [], iter(statuses)

        def transport(method, url, headers, body):
            calls.append((method, url, json.loads(body) if body else None))
            if method == "POST":
                return Response(202, {"location": url.split("?")[0] + "/job-1"}, b"")
            return Response(200, {}, json.dumps(next(statuses)).encode())
        conn = FakeEventhouse()
        conn.http = HttpPipeline(transport=transport)
        client = SearchIndexClient(EH, StaticTokenCredential("t"), _connection=conn)
        client.create_index(make_index())
        return client, calls

    def test_poller(self):
        client, calls = self.client([{"status": "InProgress"}, {"status": "Completed"}])
        poller = client.begin_build_index("docs", workspace_id="ws", item_id="nb", parameters={"full": True})
        self.assertIn("/v1/workspaces/ws/items/nb/jobs/instances?jobType=RunNotebook", calls[0][1])
        self.assertEqual(calls[0][2]["executionData"]["parameters"]["index_name"], {"value": "docs", "type": "string"})
        self.assertFalse(poller.done())
        client._reg.put(_index_client.BUILD_KIND, "docs", {"status": "success", "document_count": 4})
        self.assertEqual(poller.result().document_count, 4)
        self.assertEqual(poller.status(), "Completed")
        self.assertEqual(len(calls), 3, "a finished job is not asked again")

    def test_failed_job_and_timeout(self):
        client, _ = self.client([{"status": "Failed", "failureReason": {"message": "out of capacity"}}])
        with self.assertRaisesRegex(RuntimeError, "out of capacity"):
            client.begin_build_index("docs", workspace_id="ws", item_id="nb").result()
        client, _ = self.client([{"status": "InProgress"}] * 3)
        with self.assertRaises(TimeoutError):
            client.begin_build_index("docs", workspace_id="ws", item_id="nb").result(timeout=0)


class TestRowLevelSecurity(unittest.TestCase):
    def setUp(self):
        self.conn = FakeEventhouse()
        self.client = SearchIndexClient(EH, StaticTokenCredential("t"), _connection=self.conn)
        index = make_index(chunked=False, extra=[
            SimpleField(name="readers", type="Collection(Edm.String)", filterable=True, permission_filter="groupIds")])
        self.client.create_index(index)
        for t in ("docs_embcache", "docs_VecIndex_v1", "docs_VecCentroids_v1", "docs_VecState", "docs_VecIndexNotes"):
            self.conn.add_table(t)
        answer = self.conn.handler

        def handler(csl, params):
            if "current_principal_details" in csl:
                return [[{"object_id": GUID.format(1), "tenant": GUID.format(99), "ObjectId": GUID.format(1),
                          "TenantId": GUID.format(99)}]]
            if "readers" in csl:
                return [[{"groups": [GUID.format(50)], "p": GUID.format(50), "id": GUID.format(50)}]]
            return answer(csl, params)
        self.conn.handler = handler

    def test_update_policy_is_refused_before_any_change(self):
        answer = self.conn.mgmt

        def mgmt(csl, credential=None):
            if csl == ".show table docs_VecIndex_v1 policy update":
                return [[{"Policy": '[{"IsEnabled": true, "Source": "docs"}]'}]]
            return answer(csl, credential)
        self.conn.mgmt = mgmt
        with patch("fabric_search._engines.engine.EventhouseEngine.current_principal",
                   return_value={"object_id": GUID.format(1), "tenant": GUID.format(99)}):
            with self.assertRaisesRegex(ValueError, 'assign_mode="scheduled"'):
                self.client.enable_row_level_security("docs")
        self.assertFalse([n for n, t in self.conn.tables.items() if t["rls"]])

    def test_enable_and_disable(self):
        with patch("fabric_search._engines.engine.EventhouseEngine.current_principal",
                   return_value={"object_id": GUID.format(1), "tenant": GUID.format(99)}), \
                patch("fabric_search._engines.engine.EventhouseEngine.known_groups", return_value=[GUID.format(50)]):
            self.client.enable_row_level_security("docs", full_access_ids=[GUID.format(2)])
        protected = {n: t["rls"] for n, t in self.conn.tables.items() if t["rls"]}
        self.assertEqual(protected, {"docs": ("FvsRls_docs", "docs"), **{
            t: ("FvsRlsIndex_docs", t) for t in ("docs_embcache", "docs_VecIndex_v1", "docs_VecCentroids_v1")}})
        body = self.conn.functions["FvsRls_docs"]
        for part in (GUID.format(1), GUID.format(2), f"aadgroup={GUID.format(50)};{GUID.format(99)}",
                     "set_intersect(todynamic(readers), fvs_ids)"):
            self.assertIn(part, body)
        closed = self.conn.functions["FvsRlsIndex_docs"]
        self.assertNotIn("current_principal_is_member_of", closed)
        policies = [c for c in self.conn.cmds if "policy row_level_security" in c]
        self.assertTrue(policies[-1].startswith(".alter table docs "), "the vectors are closed first")
        self.client.disable_row_level_security("docs")
        self.assertFalse(any(t["rls"] for t in self.conn.tables.values()))
        self.assertEqual(self.conn.functions, {})

    def test_index_without_permission_fields(self):
        self.client.create_index(make_index("open"))
        with patch("fabric_search._engines.engine.EventhouseEngine.current_principal",
                   return_value={"object_id": GUID.format(1), "tenant": GUID.format(99)}), \
                self.assertRaisesRegex(ValueError, "needs permission fields"):
            self.client.enable_row_level_security("open")
        self.assertEqual(self.conn.functions, {})


if __name__ == "__main__":
    unittest.main()
