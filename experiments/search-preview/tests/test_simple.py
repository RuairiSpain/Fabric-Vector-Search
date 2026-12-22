"""Tests for fabric_vecsearch.preview.simple (the high-level SearchTable facade).

Run from experiments/search-preview:  python3 tests/test_simple.py
No network: an in-memory Eventhouse registry, a local engine, a hashing embedder and inline rows.
"""
import json
import os
import sys
import tempfile
import unittest
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if os.environ.get("FVS_TEST_INSTALLED") != "1":
    sys.path.insert(0, os.path.join(HERE, "..", "python"))
    sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore", category=UserWarning)

from test_sdk import DIM, PREVIEW_ENV, FakeKusto, hashing_vectorizer, sdk_profile  # noqa: E402
from fabric_vecsearch.preview.documents import HttpResponseError  # noqa: E402
from fabric_vecsearch.preview.documents._engine import LocalEngine  # noqa: E402
from fabric_vecsearch.preview.simple import DEFAULT_OPTIONS, SearchTable, derive_names, resolve_options  # noqa: E402

EH, DB = "https://x.kusto.fabric.microsoft.com", "VectorsDB"
TOPICS = {"account": "reset your password from the sign-in page and confirm by email",
          "billing": "invoices are issued monthly and can be paid by card or transfer",
          "shipping": "parcels ship within two days and tracking links arrive by email"}


def rows(n=12, long=False):
    out = []
    for i in range(n):
        cat = list(TOPICS)[i % 3]
        body = TOPICS[cat] + f". Article {i}."
        if long:
            body = (body + " ") * 12
        out.append({"Article ID": f"a{i}", "body": body, "headline": f"{cat.title()} help {i}", "category": cat,
                    "year": 2020 + i % 5, "url": f"https://help/{i}", "modified_at": f"2026-01-{i + 1:02d}T00:00:00Z"})
    return out


class FakeManager:
    class store:
        state = None

        @classmethod
        def read_state(cls):
            return cls.state

    def __init__(self):
        self.calls = []
        self.store.state = None

    def full_index(self, reason=""):
        self.calls.append("full")
        self.store.state = {"v": 1}
        return {"index_version": 1}

    def maintain(self):
        self.calls.append("maintain")
        return {"incremental_rows": 0}


def no_tables(csl, params):
    if "getschema" in csl:                      # no table yet: the index table is created by build()
        raise HttpResponseError(f"Failed to resolve table {csl.split()[0]!r}", status_code=400)
    return None


def make(data=None, options=None, **kw):
    conn = FakeKusto(no_tables)
    embeds = []

    def embedder(texts, skill):
        embeds.extend(texts)
        return [hashing_vectorizer(t) for t in texts]
    opts = {"embedding": {"endpoint": "https://aoai.openai.azure.com", "dimensions": DIM}}
    if options:
        for k, v in (json.loads(options) if isinstance(options, str) else options).items():
            opts.setdefault(k, {}).update(v) if isinstance(v, dict) else opts.__setitem__(k, v)
    mgr = FakeManager()
    st = SearchTable("Support Articles", key="Article ID", text="body", title="headline", filters=["category", "year"],
                     columns=["url"], eventhouse=EH, database=DB, options=json.dumps(opts),
                     fabric_connection=conn, fabric_records=data if data is not None else rows(),
                     fabric_engine_factory=lambda idx: LocalEngine(idx, []), fabric_embedder=embedder,
                     vectorizer=hashing_vectorizer, vector_manager=mgr, **kw)
    st._types = None
    return st, conn, embeds, mgr


class TestOptions(unittest.TestCase):
    def test_defaults_and_json_override(self):
        o = resolve_options('{"chunking": {"max_chars": 800}, "vector": {"build_effort": "accurate"}}')
        self.assertEqual(o["chunking"]["max_chars"], 800)
        self.assertEqual(o["chunking"]["overlap"], DEFAULT_OPTIONS["chunking"]["overlap"])
        self.assertEqual(o["vector"]["build_effort"], "accurate")
        self.assertEqual(resolve_options(None), resolve_options("{}"))

    def test_unknown_key_suggests(self):
        with self.assertRaisesRegex(ValueError, "did you mean 'chunking.max_chars'"):
            resolve_options('{"chunking": {"max_char": 800}}')
        with self.assertRaisesRegex(ValueError, "unknown option 'nope'"):
            resolve_options('{"nope": 1}')

    def test_bad_values(self):
        for bad in ('{"search": {"mode": "fuzzy"}}', '{"chunking": {"max_chars": 100, "overlap": 100}}',
                    '{"types": {"x": "Edm.Float"}}', '{"embedding": {"dimensions": 0}}', '[1]', '{bad json'):
            with self.assertRaises(ValueError, msg=bad):
                resolve_options(bad)

    def test_json_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write('{"search": {"top": 25}}')
        try:
            self.assertEqual(resolve_options(fh.name)["search"]["top"], 25)
        finally:
            os.unlink(fh.name)


class TestNaming(unittest.TestCase):
    def test_names_are_derived(self):
        n = derive_names("Support Articles", "Article ID", "body", chunking=True)
        self.assertEqual(n["index"], "support_articles_search")
        self.assertEqual((n["data_source"], n["skillset"], n["indexer"]),
                         ("support_articles_search_source", "support_articles_search_skills", "support_articles_search_indexer"))
        self.assertEqual((n["key_field"], n["parent_field"], n["vector_field"]), ("chunk_id", "Article_ID", "body_vector"))
        n2 = derive_names("docs", "id", "content", chunking=False)
        self.assertEqual((n2["key_field"], n2["parent_field"]), ("id", ""))

    def test_custom_index_name_validated(self):
        with self.assertRaises(ValueError):
            derive_names("t", "id", "x", chunking=False, index_name="Bad-Name")

    def test_requires_target_and_unique_columns(self):
        with self.assertRaisesRegex(ValueError, "where should the index live"):
            SearchTable("t", key="id", text="body", options='{"embedding": {"endpoint": "https://e.openai.azure.com"}}')
        with self.assertRaisesRegex(ValueError, "once"):
            SearchTable("t", key="id", text="body", filters=["body"], eventhouse=EH, database=DB)
        with self.assertRaisesRegex(ValueError, "clash"):
            SearchTable("t", key="id", text="body", columns=["body_vector"], eventhouse=EH, database=DB)


class TestBuildAndSearch(unittest.TestCase):
    def test_direct_search_uses_stored_reranker_on_first_and_bound_calls(self):
        from unittest.mock import Mock, patch
        from fabric_vecsearch.preview.documents import PreviewFeatureNotAvailable
        from fabric_vecsearch.preview.documents._engine import EventhouseEngine
        from fabric_vecsearch.preview.documents._plan import RankedResult

        for profile in (None, "1"):
            with self.subTest(profile=profile), sdk_profile(profile):
                st, conn, _, _ = make(options={"reranker": {"kind": "webApi"}})
                st._hooks.pop("fabric_engine_factory")
                with patch.dict(st.opts["reranker"], kind="feature"):
                    idx = st.search_index()
                config = idx.semantic_search.configurations[0]
                config.name = idx.semantic_search.default_configuration_name = "stored-semantic"
                conn.registry.append({"kind": "index", "name": idx.name, "definition": idx.to_json(),
                                      "etag": "fixture", "deleted": False})
                result = lambda *a, **kw: RankedResult(
                    hits=[{"id": "c1", "score": 1.0}], docs={"c1": {
                        st.names["parent_field"]: "a1", st.names["text_field"]: "billing", st.field_of["headline"]: "Billing"}})
                with (patch("fabric_vecsearch.preview.documents._search_client.KustoConnection", return_value=conn),
                      patch.object(st, "_reranker_params", wraps=st._reranker_params) as generated,
                      patch.object(EventhouseEngine, "search", side_effect=result) as retrieval):
                    for call in range(2):
                        if profile is None:
                            with self.assertRaises(PreviewFeatureNotAvailable) as denied:
                                st.search("billing", mode="keyword")
                            self.assertEqual(denied.exception.feature, "semantic_reranking")
                        else:
                            hits = st.search("billing", mode="keyword")
                            self.assertEqual(hits[0]["Article ID"], "a1")
                            self.assertIsNotNone(hits[0]["reranker_score"])
                            self.assertEqual(retrieval.call_args.args[0].semantic.name, "stored-semantic")
                        self.assertIsNotNone(st._client)
                        self.assertEqual(len(conn.queries), call + 1)
                    generated.assert_not_called()
                    self.assertEqual(retrieval.call_count, 2 if profile == "1" else 0)

    def test_direct_metadata_denial_precedes_facade_configuration(self):
        from unittest.mock import Mock, patch
        from fabric_vecsearch.preview.documents import ClientAuthenticationError
        from fabric_vecsearch.preview.documents._ai import SemanticReranker
        from fabric_vecsearch.preview.documents._engine import EventhouseEngine

        for profile in (None, "1"):
            with self.subTest(profile=profile), sdk_profile(profile):
                st, _, _, _ = make(options={"reranker": {"kind": "webApi"}})
                st._hooks.pop("fabric_engine_factory")
                conn = Mock()
                conn.query.side_effect = ClientAuthenticationError("registry denied", status_code=403)
                with (patch("fabric_vecsearch.preview.documents._search_client.KustoConnection", return_value=conn),
                      patch.object(EventhouseEngine, "search") as retrieval,
                      patch.object(SemanticReranker, "check_config") as classify):
                    for _ in range(2):
                        with self.assertRaisesRegex(ClientAuthenticationError, "registry denied"):
                            st.search("billing", mode="keyword")
                    self.assertEqual(conn.query.call_count, 2)
                    self.assertTrue(all('kind == "index"' in call.args[0] for call in conn.query.call_args_list))
                    classify.assert_not_called()
                    retrieval.assert_not_called()

    def test_generated_missing_semantic_configuration_precedes_preview(self):
        from unittest.mock import Mock

        for profile in (None, "1"):
            with self.subTest(profile=profile), sdk_profile(profile):
                st, conn, _, _ = make()
                factory = Mock(wraps=st._hooks["fabric_engine_factory"])
                st._hooks["fabric_engine_factory"] = factory
                with self.assertRaisesRegex(ValueError, "needs a semantic configuration") as denied:
                    st.search("billing", mode="keyword", semantic_configuration_name="absent")
                self.assertNotIn(PREVIEW_ENV, str(denied.exception))
                factory.assert_not_called()
                self.assertEqual((conn.cmds, conn.queries), ([], []))

    def test_unbound_local_keyword_does_not_validate_unused_reranker(self):
        from unittest.mock import Mock

        for profile in (None, "1"):
            with self.subTest(profile=profile), sdk_profile(profile):
                st, conn, _, _ = make(options={"chunking": {"enabled": False}, "reranker": {"kind": "webApi"}})
                factory = Mock(side_effect=lambda idx: LocalEngine(idx, [{
                    idx.key_field.name: "a1", st.names["text_field"]: "billing"}]))
                st._hooks["fabric_engine_factory"] = factory
                for _ in range(2):
                    hits = st.search("billing", mode="keyword", semantic=False, select=["Article ID"])
                    self.assertEqual([hit["Article ID"] for hit in hits], ["a1"])
                    with self.assertRaisesRegex(ValueError, "needs (reranker\\.)?url") as denied:
                        st.search("billing", mode="keyword")
                    self.assertNotIn(PREVIEW_ENV, str(denied.exception))
                factory.assert_called_once()
                with self.assertRaisesRegex(ValueError, "needs (reranker\\.)?url"):
                    st.search_index()
                if profile == "1":
                    with self.assertRaisesRegex(ValueError, "needs (reranker\\.)?url"):
                        st.build()
                self.assertEqual((conn.cmds, conn.queries), ([], []))

    def test_unbound_facade_checks_effective_reranker_without_initializing_client(self):
        from unittest.mock import Mock, patch
        from fabric_vecsearch.preview.documents import PreviewFeatureNotAvailable

        for profile in (None, "1"):
            with self.subTest(profile=profile), sdk_profile(profile):
                st, conn, _, _ = make(options={"reranker": {"kind": "webApi"}})
                factory = Mock()
                st._hooks["fabric_engine_factory"] = factory
                with (patch.object(st, "column_types") as columns, patch.object(st, "_make_credential") as credential):
                    with self.assertRaisesRegex(ValueError, r"needs reranker\.url") as denied:
                        st.search("billing", mode="keyword", semantic=False, query_type="SEMANTIC")
                    self.assertNotIn(PREVIEW_ENV, str(denied.exception))
                    if profile is None:
                        # Explicit simple overrides the facade default, leaving only vectorization gated.
                        with self.assertRaises(PreviewFeatureNotAvailable) as denied:
                            st.search("billing", query_type="simple")
                        self.assertEqual(denied.exception.feature, "vectorizable_text_query")
                        override = Mock()
                        st._hooks["reranker"] = override
                        with self.assertRaises(PreviewFeatureNotAvailable) as denied:
                            st.search("billing", mode="keyword")
                        self.assertEqual(denied.exception.feature, "semantic_reranking")
                        override.assert_not_called()
                    columns.assert_not_called()
                    credential.assert_not_called()
                factory.assert_not_called()
                self.assertIsNone(st._client)
                self.assertEqual((conn.cmds, conn.queries), ([], []))

    @sdk_profile("1")
    def test_facade_uses_trusted_override_without_a_builtin_reranker(self):
        from unittest.mock import Mock

        override = Mock(side_effect=lambda _, passages: [3] * len(passages))
        st, _, _, _ = make(options={"reranker": {"kind": "webApi"}}, reranker=override)
        st.build()
        hits = st.search("billing", mode="keyword")
        self.assertTrue(hits)
        self.assertTrue(all(hit["reranker_score"] == 3 for hit in hits))
        override.assert_called_once()

    def test_malformed_dormant_reranker_window_uses_bounded_override_default(self):
        from unittest.mock import Mock, patch
        from fabric_vecsearch.preview.documents import PreviewFeatureNotAvailable

        for profile in (None, "1"):
            for use_override in (False, True):
                with self.subTest(profile=profile, use_override=use_override), sdk_profile(profile):
                    override = Mock(side_effect=lambda _, passages: [3] * len(passages))
                    st, conn, _, _ = make(
                        options={"chunking": {"enabled": False}, "reranker": {"window": "invalid"}},
                        reranker=override if use_override else None)
                    st._hooks["fabric_engine_factory"] = lambda idx: LocalEngine(idx, [
                        {idx.key_field.name: f"a{i}", st.names["text_field"]: "billing"} for i in range(55)])
                    query = dict(mode="keyword", top=1, select=["Article ID"])
                    self.assertTrue(st.search("billing", semantic=False, **query))
                    engine = st.client._rt.engine
                    with patch.object(engine, "search", wraps=engine.search) as search:
                        if not use_override:
                            with self.assertRaises(TypeError):
                                st.search("billing", _trusted_reranker_override=True, **query)
                            with self.assertRaisesRegex(ValueError, "window must be a positive integer") as error:
                                st.search("billing", **query)
                            self.assertNotIn(PREVIEW_ENV, str(error.exception))
                        elif profile is None:
                            with self.assertRaises(PreviewFeatureNotAvailable) as denied:
                                st.search("billing", **query)
                            self.assertEqual(denied.exception.feature, "semantic_reranking")
                        else:
                            for cap, expected in ((1000, 50), (7, 7)):
                                st.client._max_window = cap
                                self.assertEqual(st.search("billing", **query)[0]["reranker_score"], 3)
                                self.assertEqual(len(override.call_args.args[1]), expected)
                                plan = search.call_args.args[0]
                                self.assertEqual((plan.window, plan.rerank_window, plan.fetch_count), (expected,) * 3)
                            self.assertEqual(override.call_count, 2)
                        if not use_override or profile is None:
                            search.assert_not_called()
                            override.assert_not_called()
                    self.assertEqual(engine.index.semantic_configuration(None).fabric_reranker.window, "invalid")
                    self.assertEqual((conn.cmds, conn.queries), ([], []))

    def test_profile_guards_wrapper_before_lazy_clients_or_workflow_writes(self):
        from fabric_vecsearch.preview.documents import PreviewFeatureNotAvailable

        with sdk_profile():
            st, conn, embeds, mgr = make()
        with sdk_profile("1"):
            for op in (st.build, st.refresh, lambda: st.search("billing")):
                with self.assertRaises(PreviewFeatureNotAvailable):
                    op()
            with self.assertRaisesRegex(PreviewFeatureNotAvailable, "physical table") as denied:
                st.delete(drop_index_table=True)
            self.assertNotIn(PREVIEW_ENV, str(denied.exception))
        self.assertIsNone(st._client)
        self.assertEqual((conn.cmds, conn.queries, embeds, mgr.calls), ([], [], [], []))

    def test_direct_eventhouse_refresh_and_build_do_not_mutate_configuration(self):
        st, conn, _, _ = make()
        st._hooks.pop("fabric_engine_factory")
        for method in (st.build, st.refresh):
            with self.assertRaises(NotImplementedError):
                method()
        self.assertEqual((conn.cmds, conn.ingested), ([], []))

    def test_bound_non_atomic_target_precedes_profile_hint_without_factory_calls(self):
        from unittest.mock import Mock
        from fabric_vecsearch.preview.documents import PreviewFeatureNotAvailable, SearchClient
        from fabric_vecsearch.preview.documents._engine import EndpointEngine, EventhouseEngine

        for profile in (None, "1"):
            with sdk_profile(profile):
                st, conn, _, _ = make()
                factory = Mock()
                st._hooks["fabric_engine_factory"] = factory
                for engine in (EndpointEngine("https://search.example.com", conn.http, None, None, "test"),
                               EventhouseEngine(conn)):
                    with self.subTest(profile=profile, engine=type(engine).__name__), \
                            SearchClient("memory://", st.names["index"], None, fabric_engine=engine) as client:
                        st._client = client
                        for op in (st.build, st.refresh):
                            with self.assertRaisesRegex(PreviewFeatureNotAvailable, "Only in-process") as denied:
                                op()
                            self.assertNotIn(PREVIEW_ENV, str(denied.exception))
                factory.assert_not_called()
                self.assertEqual((conn.cmds, conn.queries), ([], []))

    @sdk_profile("1")
    def test_chunked_build_search_refresh(self):
        data = rows(long=True)
        st, conn, embeds, mgr = make(data, options={"source": {"change_column": "modified_at"},
                                                    "chunking": {"max_chars": 200, "overlap": 20},
                                                    "types": {"year": "Edm.Int32"}})
        rep = st.build()
        self.assertEqual(rep["indexer"]["status"], "success")
        self.assertEqual(rep["indexer"]["rows"], 12)
        self.assertEqual(rep["vector_index"]["status"], "trained")
        eng = st.client._rt.engine
        self.assertGreater(len(eng.docs), 12)                                  # several chunks per row
        d = next(iter(eng.docs.values()))
        self.assertIn(d["Article_ID"], {r["Article ID"] for r in data})
        self.assertEqual(len(d["body_vector"]), DIM)

        hits = st.search("reset password sign-in", filter="category eq 'account'", top=3)
        self.assertEqual(len(hits), 3)
        self.assertEqual(len({h["Article ID"] for h in hits}), 3)              # collapsed: one hit per row
        page2 = st.search("reset password sign-in", filter="category eq 'account'", top=3, skip=3)
        self.assertFalse({h["Article ID"] for h in hits} & {h["Article ID"] for h in page2})
        chunks = st.search("reset password sign-in", filter="category eq 'account'", top=8,
                           select=["Article ID", "body"], semantic=True)
        self.assertTrue(chunks)
        self.assertTrue(all(h["category"] == "account" for h in hits))
        self.assertIn("Article ID", hits[0])                                   # original column names come back
        self.assertIn("body", hits[0])
        self.assertIsNotNone(hits[0]["reranker_score"])
        self.assertEqual([h["reranker_score"] for h in hits], sorted([h["reranker_score"] for h in hits], reverse=True))

        before = len(embeds)
        rep2 = st.refresh()                                                    # nothing changed
        self.assertEqual(len(embeds), before)
        self.assertEqual(rep2["vector_index"]["status"], "maintained")
        data[0]["body"] = "completely new text about refunds"
        data[0]["modified_at"] = "2026-03-01T00:00:00Z"
        st.refresh()
        self.assertEqual(len(embeds), before + 1)                              # only the changed row re-embedded
        self.assertEqual(mgr.calls, ["full", "maintain", "maintain"])

    @sdk_profile("1")
    def test_unchunked_modes_and_select(self):
        st, conn, embeds, mgr = make(options={"chunking": {"enabled": False}, "types": {"year": "Edm.Int32"},
                                              "search": {"semantic": False}})
        st.build()
        eng = st.client._rt.engine
        self.assertEqual(len(eng.docs), 12)
        self.assertIn("a0", eng.docs)
        for mode in ("hybrid", "vector", "keyword"):
            hits = st.search("invoices paid by card", mode=mode, top=3, select=["Article ID", "headline", "year"])
            self.assertEqual(len(hits), 3, mode)
            self.assertEqual(set(hits[0]) - {"score"}, {"Article ID", "headline", "year"})
        kw = st.search("invoices paid by card", mode="keyword", top=3)
        self.assertTrue(all(h["category"] == "billing" for h in kw))
        hits = st.search("anything", filter="year ge 2023", mode="vector", top=10)
        self.assertTrue(all(h["year"] >= 2023 for h in hits))
        with self.assertRaises(ValueError):
            st.search("x", semantic=True)

    def test_describe_and_definitions(self):
        st, *_ = make(options={"reranker": {"kind": "azureOpenAIChat", "deployment": "gpt-4o-mini"},
                               "types": {"year": "Edm.Int32"}})
        d = st.describe()
        self.assertEqual(d["names"]["index"], "support_articles_search")
        self.assertEqual(d["fields"]["Article ID"], "Article_ID")
        self.assertEqual(d["fields"]["body"], "body")
        idx = st.search_index()
        f = {x.name: x for x in idx.fields}
        self.assertTrue(f["chunk_id"].key)
        self.assertTrue(f["year"].filterable and f["year"].sortable and f["year"].facetable)
        self.assertEqual(f["body_vector"].vector_search_dimensions, DIM)
        self.assertEqual(idx.semantic_search.configurations[0].fabric_reranker.kind, "azureOpenAIChat")
        json.dumps(idx.as_dict())

    @sdk_profile("1")
    def test_no_spark_skips_training(self):
        st, *_ = make(options={"chunking": {"enabled": False}})
        st._hooks.pop("vector_manager")
        rep = st.build()
        self.assertEqual(rep["vector_index"]["status"], "skipped")
        self.assertTrue(st.search("password", top=2))                           # exact scan still works

    def test_missing_embedding_endpoint(self):
        st = SearchTable("t", key="id", text="body", eventhouse=EH, database=DB, fabric_connection=FakeKusto(),
                         fabric_records=[], options='{"types": {}}')
        os.environ.pop("FVS_AOAI_ENDPOINT", None)
        with self.assertRaisesRegex(ValueError, "embedding model endpoint"):
            st.search_index()

    @sdk_profile("1")
    def test_delete(self):
        st, conn, *_ = make(options={"chunking": {"enabled": False}})
        st.build()
        st.delete()
        self.assertEqual(st.indexer_client.get_indexer_names(), [])


class TestOpenByName(unittest.TestCase):
    """SearchTable.open(name): everything else comes from the definition saved by build()."""

    def setUp(self):
        profile = sdk_profile("1")
        profile.__enter__()
        self.addCleanup(profile.__exit__, None, None, None)
        self.data = rows()
        self.engine = {}

        def factory(idx):
            return self.engine.setdefault("e", LocalEngine(idx, []))
        self.factory = factory
        self.st, self.conn, self.embeds, self.mgr = make(
            self.data, options={"source": {"change_column": "modified_at"}, "types": {"year": "Edm.Int32"},
                                "auth": {"mode": "managed_identity", "client_id": "uami-123"}},
            )
        self.st._hooks["fabric_engine_factory"] = factory
        self.st.build()

    def hooks(self, **extra):
        h = dict(fabric_connection=self.conn, fabric_records=self.data, fabric_engine_factory=self.factory,
                 fabric_embedder=self.st._hooks["fabric_embedder"], vectorizer=hashing_vectorizer,
                 vector_manager=self.mgr)
        h.update(extra)
        return h

    def test_open_by_table_or_index_name(self):
        for name in ("Support Articles", "support_articles", "support_articles_search"):
            st = SearchTable.open(name, eventhouse=EH, database=DB, **self.hooks())
            self.assertEqual((st.table, st.key, st.text, st.title), ("Support Articles", "Article ID", "body", "headline"))
            self.assertEqual((st.filters, st.columns), (["category", "year"], ["url"]))
            self.assertEqual(st.names, self.st.names)
            self.assertEqual(st.opts["source"]["change_column"], "modified_at")
        hits = st.search("reset password sign-in", top=3)
        self.assertEqual([h["Article ID"] for h in hits],
                         [h["Article ID"] for h in self.st.search("reset password sign-in", top=3)])

    def test_env_vars_and_list(self):
        os.environ["FVS_EVENTHOUSE"], os.environ["FVS_DATABASE"] = EH, DB
        try:
            st = SearchTable.open("support_articles", **self.hooks())
            self.assertEqual(st.database, DB)
            lst = SearchTable.list(fabric_connection=self.conn)
        finally:
            os.environ.pop("FVS_EVENTHOUSE"); os.environ.pop("FVS_DATABASE")
        self.assertEqual([(x["name"], x["table"], x["text"]) for x in lst],
                         [("support_articles_search", "Support Articles", "body")])

    def test_auth_is_never_saved(self):
        spec = self.conn.registry[-1]["definition"] if self.conn.registry[-1]["kind"] == "searchTable" else \
            [r for r in self.conn.registry if r["kind"] == "searchTable"][-1]["definition"]
        self.assertEqual(spec["options"]["auth"], DEFAULT_OPTIONS["auth"])
        self.assertNotIn("uami-123", json.dumps(spec))

    def test_open_then_refresh_and_reindex(self):
        st = SearchTable.open("support_articles", eventhouse=EH, database=DB, **self.hooks())
        before = len(self.embeds)
        self.data.append(dict(self.data[0], **{"Article ID": "a99", "body": "new article about gift cards",
                                                "modified_at": "2026-05-01T00:00:00Z"}))
        rep = st.refresh()
        self.assertEqual(rep["indexer"]["rows"], 1)                          # only the new row
        self.assertEqual(len(self.embeds), before + 1)
        self.assertIn("a99", {h["Article ID"] for h in st.search("gift cards", top=3)})
        rep = st.reindex()
        self.assertEqual(rep["vector_index"]["status"], "trained")
        self.assertEqual(len(self.embeds), before + 1)                       # reindex never re-embeds
        self.assertEqual(self.mgr.calls, ["full", "maintain", "full"])

    def test_overrides_allowed_locked_and_saved(self):
        st = SearchTable.open("support_articles", eventhouse=EH, database=DB,
                              options='{"search": {"top": 4}, "index": {"recall_min": 0.95}}', **self.hooks())
        self.assertEqual(len(st.search("email")), 4)
        self.assertEqual(st.opts["chunking"], self.st.opts["chunking"])
        again = SearchTable.open("support_articles", eventhouse=EH, database=DB, **self.hooks())
        self.assertEqual(again.opts["index"]["recall_min"], 0.90)            # session-only until save()
        st.save()
        again = SearchTable.open("support_articles", eventhouse=EH, database=DB, **self.hooks())
        self.assertEqual(again.opts["index"]["recall_min"], 0.95)
        for bad in ('{"chunking": {"max_chars": 500}}', '{"embedding": {"dimensions": 3072}}',
                    '{"vector": {"metric": "euclidean"}}', '{"target": {"index_name": "other_idx"}}'):
            with self.assertRaisesRegex(ValueError, "rebuild", msg=bad):
                SearchTable.open("support_articles", eventhouse=EH, database=DB, options=bad, **self.hooks())
        with self.assertRaisesRegex(ValueError, "did you mean"):
            SearchTable.open("support_articles", eventhouse=EH, database=DB, options='{"serch": {}}', **self.hooks())

    def test_unknown_name_and_delete(self):
        with self.assertRaisesRegex(LookupError, "did you mean 'support_articles_search'"):
            SearchTable.open("support_article_search", eventhouse=EH, database=DB, **self.hooks())
        self.st.delete()
        with self.assertRaisesRegex(LookupError, "available: none"):
            SearchTable.open("support_articles", eventhouse=EH, database=DB, **self.hooks())

    def test_tables_built_before_open_existed_are_saved_on_refresh(self):
        self.conn.registry[:] = [r for r in self.conn.registry if r["kind"] != "searchTable"]
        with self.assertRaises(LookupError):
            SearchTable.open("support_articles", eventhouse=EH, database=DB, **self.hooks())
        self.st._spec_saved = False
        self.st.refresh()
        self.assertEqual(SearchTable.open("support_articles", eventhouse=EH, database=DB, **self.hooks()).key,
                         "Article ID")


def cache_backed(conn):
    """Make the fake Eventhouse answer embedding-cache lookups from what was ingested into it."""
    import re as _re
    mgmt = conn.mgmt

    def mgmt_with_drop(csl, credential=None):
        m = _re.match(r"\.drop table (\S+) ifexists", csl)
        if m:
            conn.ingested[:] = [x for x in conn.ingested if x[0] != m.group(1)]
        return mgmt(csl, credential)
    conn.mgmt = mgmt_with_drop

    def handler(csl, params):
        if "getschema" in csl:
            raise HttpResponseError(f"Failed to resolve table {csl.split()[0]!r}", status_code=400)
        if "_embcache" in csl and "where h in" in csl:
            want = set(_re.findall(r'"([0-9a-f]{64})"', csl))
            got = {}
            for table, recs, _ in conn.ingested:
                if table.endswith("_embcache"):
                    for r in recs:
                        if r["h"] in want:
                            got[r["h"]] = r["v"]
            return [[{"h": h, "v": v} for h, v in got.items()]]
        return None
    return handler


class TestEmbeddingReuse(unittest.TestCase):
    """Rebuilds embed only text that changed; model changes re-embed everything."""

    def setUp(self):
        profile = sdk_profile("1")
        profile.__enter__()
        self.addCleanup(profile.__exit__, None, None, None)
        self.data = rows(long=True)
        self.st, self.conn, self.embeds, self.mgr = make(self.data, options={"chunking": {"max_chars": 200, "overlap": 20}})
        self.conn.handler = cache_backed(self.conn)
        self.first = self.st.build()
        self.chunks = len(self.embeds)

    def test_first_build_embeds_and_fills_cache(self):
        self.assertGreater(self.chunks, 12)
        ix = self.first["indexer"]
        self.assertEqual((ix["embeddings_created"], ix["embeddings_reused"]), (self.chunks, 0))
        cached = sum(len(r) for t, r, _ in self.conn.ingested if t == "support_articles_search_embcache")
        self.assertEqual(cached, self.chunks)
        self.assertIn(".create-merge table support_articles_search_embcache (h:string, v:dynamic, at:datetime)",
                      self.conn.cmds)

    def test_rebuild_reuses_unchanged_rows(self):
        rep = self.st.build(rebuild=True)
        self.assertEqual(rep["indexer"]["rows"], 12)                              # every row re-read
        self.assertEqual(len(self.embeds), self.chunks)                           # ... but nothing re-embedded
        self.assertEqual(rep["indexer"]["embeddings_created"], 0)
        self.assertGreaterEqual(rep["indexer"]["embeddings_reused"], self.chunks)   # every chunk, repeats included
        self.assertTrue(self.st.search("reset password sign-in", top=3))

    def test_rebuild_embeds_only_changed_text(self):
        self.data[4]["body"] = "an entirely new answer about loyalty points and gift cards"
        rep = self.st.build(rebuild=True)
        self.assertEqual(rep["indexer"]["embeddings_created"], 1)
        self.assertEqual(self.embeds[-1], self.data[4]["body"])
        self.assertIn("a4", {h["Article ID"] for h in self.st.search("loyalty points gift cards", top=3)})

    def test_model_change_reembeds_everything(self):
        opts = {"embedding": {"endpoint": "https://aoai.openai.azure.com", "dimensions": DIM, "deployment": "text-embedding-3-large"},
                "chunking": {"max_chars": 200, "overlap": 20}}
        st2 = SearchTable("Support Articles", key="Article ID", text="body", title="headline",
                          filters=["category", "year"], columns=["url"], eventhouse=EH, database=DB,
                          options=json.dumps(opts), fabric_connection=self.conn, fabric_records=self.data,
                          fabric_engine_factory=lambda idx: LocalEngine(idx, []),
                          fabric_embedder=self.st._hooks["fabric_embedder"], vectorizer=hashing_vectorizer,
                          vector_manager=self.mgr)
        rep = st2.build(rebuild=True)
        self.assertEqual((rep["indexer"]["embeddings_created"], rep["indexer"]["embeddings_reused"]), (self.chunks, 0))
        self.assertEqual(len(self.embeds), 2 * self.chunks)

    def test_reembed_and_opt_out(self):
        rep = self.st.build(reembed=True)
        self.assertFalse(any(c.startswith(".drop table") for c in self.conn.cmds))
        self.assertEqual(rep["indexer"]["embeddings_reused"], 0)
        self.assertEqual(rep["indexer"]["embeddings_created"], self.chunks)
        off, conn, embeds, _ = make(rows(), options={"chunking": {"enabled": False},
                                                       "embedding": {"reuse_unchanged": False}})
        off.build()
        off.build(rebuild=True)
        self.assertEqual(len(embeds), 24)                                         # no reuse: 12 + 12
        self.assertIsNone(off.indexer_client.get_indexer(off.names["indexer"]).cache)

    def test_reembed_fences_old_cache_when_publication_fails(self):
        from unittest.mock import patch
        from fabric_vecsearch.preview.documents.indexes._embed_cache import KustoEmbeddingCache
        from fabric_vecsearch.preview.documents.indexes import SearchIndexerClient

        # Keep the same model configuration but return a new vector from the provider.
        new_vector = [0.0, 1.0] + [0.0] * (DIM - 2)
        embed = lambda texts, skill: [new_vector] * len(texts)
        original = self.st.client._rt.engine.docs
        self.st.indexer_client._embedder = embed
        with patch.object(KustoEmbeddingCache, "put_many", side_effect=OSError("fixture cache write failure")):
            self.assertEqual(self.st.build(reembed=True)["indexer"]["status"], "success")
        engine = self.st.client._rt.engine
        rewritten = engine.docs
        self.assertNotEqual(original, rewritten)
        vf = self.st.names["vector_field"]
        self.assertTrue(all(doc[vf] == new_vector for doc in rewritten.values()))

        # Reopen the client on the same confirmed registry and target. A normal reset must not
        # fall back to pre-re-embed entries that the failed cache publication left intact.
        with SearchIndexerClient(EH, None, fabric_connection=self.conn, fabric_embedder=embed,
                                 fabric_search_client_factory=lambda _: self.st.client) as fresh:
            name = self.st.names["indexer"]
            fresh.reset_indexer(name)
            fresh.run_indexer(name)
            result = fresh.get_indexer_status(name).last_result
            self.assertEqual((result.status, result.fabric_embeddings_reused), ("success", 0))
            self.assertEqual(engine.docs, rewritten)
            fresh.reset_indexer(name)
            fresh.run_indexer(name)
            self.assertGreater(fresh.get_indexer_status(name).last_result.fabric_embeddings_reused, 0)

    def test_cache_cannot_read_an_unbound_generation(self):
        name = self.st.names["indexer"]
        indexer = self.st.indexer_client
        before = indexer._state(name)
        before.pop("embedding_cache_binding")
        indexer._commit_indexer_state(name, before)
        result = self.st.build(rebuild=True)["indexer"]
        self.assertEqual((result["embeddings_created"], result["embeddings_reused"]), (self.chunks, 0))

    def test_reindex_never_embeds(self):
        before = len(self.embeds)
        self.st.reindex()
        self.assertEqual(len(self.embeds), before)


class TestKustoEmbeddingCache(unittest.TestCase):
    def test_roundtrip_batched_lookups_and_fingerprint(self):
        from fabric_vecsearch.preview.documents.indexes._embed_cache import KustoEmbeddingCache, fingerprint
        from fabric_vecsearch.preview.documents.indexes.models import AzureOpenAIEmbeddingSkill, InputFieldMappingEntry, OutputFieldMappingEntry
        conn = FakeKusto()
        conn.handler = cache_backed(conn)
        c = KustoEmbeddingCache(conn, "idx_embcache", lookup_size=2)
        hs = {fingerprint(None, f"text {i}"): [float(i)] * 3 for i in range(5)}
        c.put_many(hs)
        n0 = len(conn.queries)
        got = c.get_many(list(hs) + ["not-a-hash'; drop"])
        self.assertEqual(got, hs)
        self.assertEqual(len(conn.queries) - n0, 3)                               # 5 hashes / 2 per query
        mk = lambda dep, dim: AzureOpenAIEmbeddingSkill(resource_url="https://a.openai.azure.com", deployment_name=dep,
                                                        model_name=dep, dimensions=dim,
                                                        inputs=[InputFieldMappingEntry(name="text", source="/document/x")],
                                                        outputs=[OutputFieldMappingEntry(name="embedding", target_name="v")])
        self.assertEqual(fingerprint(mk("m1", 256), "hello"), fingerprint(mk("m1", 256), "hello"))
        self.assertNotEqual(fingerprint(mk("m1", 256), "hello"), fingerprint(mk("m2", 256), "hello"))
        self.assertNotEqual(fingerprint(mk("m1", 256), "hello"), fingerprint(mk("m1", 512), "hello"))
        self.assertNotEqual(fingerprint(mk("m1", 256), "hello"), fingerprint(mk("m1", 256), "hello "))


class TestAliases(unittest.TestCase):
    """SearchTable(alias="SupportArticles") reads everything from an alias file."""

    FILE = {
        "_defaults": {"eventhouse": "${FVS_TEST_EH}", "database": "${FVS_TEST_DB:-VectorsDB}",
                      "options": {"embedding": {"endpoint": "https://aoai.openai.azure.com", "dimensions": DIM},
                                  "search": {"top": 5}}},
        "SupportArticles": {"description": "help centre", "table": "Support Articles", "key": "Article ID",
                            "text": "body", "title": "headline", "filters": ["category", "year"], "columns": ["url"],
                            "options": {"chunking": {"enabled": False}, "types": {"year": "Edm.Int32"}}},
        "ArticlesShort": {"table": "Support Articles"},
    }

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "fvs_aliases.json")
        with open(self.path, "w") as fh:
            json.dump(self.FILE, fh)
        os.environ["FVS_TEST_EH"] = EH
        os.environ.pop("FVS_TEST_DB", None)
        self.conn, self.mgr, self.data = FakeKusto(no_tables), FakeManager(), rows()
        self.eng = {}

    def tearDown(self):
        os.environ.pop("FVS_TEST_EH", None)
        os.environ.pop("FVS_ALIASES_FILE", None)

    def hooks(self):
        return dict(fabric_connection=self.conn, fabric_records=self.data,
                    fabric_engine_factory=lambda idx: self.eng.setdefault("e", LocalEngine(idx, [])),
                    fabric_embedder=lambda t, sk: [hashing_vectorizer(x) for x in t], vectorizer=hashing_vectorizer,
                    vector_manager=self.mgr)

    @sdk_profile("1")
    def test_full_alias_build_and_search(self):
        st = SearchTable(alias="SupportArticles", aliases_file=self.path, **self.hooks())
        self.assertEqual((st.table, st.key, st.text, st.endpoint, st.database),
                         ("Support Articles", "Article ID", "body", EH, "VectorsDB"))     # ${VAR} and :-default
        self.assertEqual(st.opts["search"]["top"], 5)                                     # from _defaults
        self.assertFalse(st.opts["chunking"]["enabled"])                                  # from the alias
        self.assertEqual(st.opts["embedding"]["endpoint"], "https://aoai.openai.azure.com")        # options deep-merged
        self.assertEqual(st.describe()["alias"], "SupportArticles")
        st.build()
        self.assertEqual(len(st.search("reset password")), 5)

    def test_env_var_file_case_insensitive_and_overrides(self):
        os.environ["FVS_ALIASES_FILE"] = self.path
        st = SearchTable(alias="supportarticles", columns=[], options='{"search": {"top": 2}}', **self.hooks())
        self.assertEqual(st.alias, "SupportArticles")
        self.assertEqual((st.columns, st.opts["search"]["top"]), ([], 2))                 # explicit args win
        self.assertEqual(set(SearchTable.aliases()), {"SupportArticles", "ArticlesShort"})

    @sdk_profile("1")
    def test_short_alias_opens_saved_definition(self):
        SearchTable(alias="SupportArticles", aliases_file=self.path, **self.hooks()).build()
        st = SearchTable(alias="ArticlesShort", aliases_file=self.path, **self.hooks())
        self.assertEqual((st.key, st.text, st.filters, st.alias), ("Article ID", "body", ["category", "year"], "ArticlesShort"))
        self.assertTrue(st.search("invoices", top=2))

    def test_errors(self):
        with self.assertRaisesRegex(LookupError, "did you mean 'SupportArticles'"):
            SearchTable(alias="SupportArticle", aliases_file=self.path, **self.hooks())
        os.environ.pop("FVS_TEST_EH")
        with self.assertRaisesRegex(ValueError, "FVS_TEST_EH is not set"):
            SearchTable(alias="SupportArticles", aliases_file=self.path, **self.hooks())
        bad = os.path.join(self.dir, "bad.json")
        with open(bad, "w") as fh:
            json.dump({"X": {"tabel": "t"}}, fh)
        with self.assertRaisesRegex(ValueError, "did you mean 'table'"):
            SearchTable(alias="X", aliases_file=bad)
        with self.assertRaises(FileNotFoundError):
            SearchTable(alias="X", aliases_file=os.path.join(self.dir, "missing.json"))


class TestAliasTemplates(unittest.TestCase):
    """The commented sample and templates in samples/aliases parse, validate and stay complete."""
    DIR = os.path.join(HERE, "..", "samples", "aliases")

    def path(self, name):
        return os.path.join(self.DIR, name)

    def test_all_parse_and_resolve(self):
        from fabric_vecsearch.preview.simple import load_aliases, resolve_alias
        for f in ("fvs_aliases.sample.jsonc", "fvs_aliases.template.minimal.jsonc", "fvs_aliases.template.full.jsonc"):
            al = load_aliases(self.path(f))
            self.assertTrue(al, f)
            for name in al:
                os.environ.setdefault("FVS_EVENTHOUSE", EH)
                os.environ.setdefault("FVS_AOAI_ENDPOINT", "https://aoai.openai.azure.com")
                try:
                    e = resolve_alias(name, self.path(f))
                finally:
                    os.environ.pop("FVS_EVENTHOUSE", None)
                    os.environ.pop("FVS_AOAI_ENDPOINT", None)
                resolve_options(e.get("options"))                        # every option valid

    def test_full_template_lists_every_setting_with_default_values(self):
        from fabric_vecsearch.preview.simple import ALIAS_KEYS, load_aliases
        e = load_aliases(self.path("fvs_aliases.template.full.jsonc"))["MyTable"]
        self.assertEqual(set(e), set(ALIAS_KEYS))
        o = e["options"]
        self.assertEqual(set(o), set(DEFAULT_OPTIONS))
        for sec, d in DEFAULT_OPTIONS.items():
            if isinstance(d, dict) and d:
                self.assertEqual(set(o[sec]), set(d), sec)
                for k, v in d.items():
                    if not (isinstance(o[sec][k], str) and "${" in o[sec][k]):
                        self.assertEqual(o[sec][k], v, f"{sec}.{k} shows a value that is not the default")

    def test_sample_builds_a_search_table(self):
        os.environ["FVS_EVENTHOUSE"], os.environ["FVS_AOAI_ENDPOINT"] = EH, "https://aoai.openai.azure.com"
        try:
            st = SearchTable(alias="ProductFaq", aliases_file=self.path("fvs_aliases.sample.jsonc"),
                             fabric_connection=FakeKusto(no_tables))
        finally:
            os.environ.pop("FVS_EVENTHOUSE"); os.environ.pop("FVS_AOAI_ENDPOINT")
        self.assertEqual((st.table, st.database, st.opts["search"]["mode"]), ("product_faq", "VectorsDB", "vector"))
        self.assertEqual(st.opts["index"]["recall_min"], 0.90)


class TestEnvironment(unittest.TestCase):
    """Deployment variables, per-alias variables, .env files and second indexes on one table."""

    def setUp(self):
        self.saved = {k: v for k, v in os.environ.items() if k.startswith(("FVS_", "AZURE_"))}
        for k in self.saved:
            os.environ.pop(k)
        self.dir = tempfile.mkdtemp()
        self.aliases = os.path.join(self.dir, "fvs_aliases.jsonc")
        with open(self.aliases, "w") as fh:
            fh.write("""{ // test
              "_defaults": {"options": {"embedding": {"endpoint": "https://aoai.openai.azure.com", "dimensions": %d}}},
              "SupportArticles": {"table": "Support Articles", "key": "Article ID", "text": "body",
                                  "title": "headline", "filters": ["category", "year"],
                                  "options": {"chunking": {"enabled": false}, "types": {"year": "Edm.Int32"}}},
              "SupportArticlesSummary": {"table": "Support Articles", "key": "Article ID", "text": "headline",
                                  "options": {"chunking": {"enabled": false}}},
            }""" % DIM)
        os.environ["FVS_ALIASES_FILE"] = self.aliases
        self.conn = FakeKusto(no_tables)

    def tearDown(self):
        for k in [k for k in os.environ if k.startswith(("FVS_", "AZURE_"))]:
            os.environ.pop(k)
        os.environ.update(self.saved)

    def hooks(self):
        return dict(fabric_connection=self.conn, fabric_records=rows(),
                    fabric_engine_factory=lambda idx: LocalEngine(idx, []),
                    fabric_embedder=lambda t, sk: [hashing_vectorizer(x) for x in t], vectorizer=hashing_vectorizer,
                    vector_manager=FakeManager())

    def test_deployment_variables_fill_defaults_but_not_the_alias(self):
        from fabric_vecsearch.preview.simple import env_options
        os.environ.update(FVS_EVENTHOUSE=EH, FVS_DATABASE="DB_test", FVS_BUILD_EFFORT="fast",
                          FVS_EMBEDDING_DIMENSIONS="512", AZURE_CLIENT_ID="cid", FVS_AUTH_MODE="managed_identity")
        self.assertEqual(env_options()["embedding"]["dimensions"], 512)
        st = SearchTable(alias="SupportArticles", **self.hooks())
        self.assertEqual((st.endpoint, st.database), (EH, "DB_test"))
        self.assertEqual(st.opts["vector"]["build_effort"], "fast")
        self.assertEqual(st.opts["embedding"]["dimensions"], DIM)                 # the alias file wins
        self.assertEqual((st.opts["auth"]["mode"], st.opts["auth"]["client_id"]), ("managed_identity", "cid"))
        os.environ["FVS_EMBEDDING_DIMENSIONS"] = "many"
        with self.assertRaisesRegex(ValueError, "FVS_EMBEDDING_DIMENSIONS"):
            SearchTable(alias="SupportArticles", **self.hooks())

    def test_per_alias_variables_override_the_file(self):
        from fabric_vecsearch.preview.simple import env_prefix
        self.assertEqual(env_prefix("SupportArticlesSummary"), "FVS_SUPPORT_ARTICLES_SUMMARY_")
        self.assertEqual(env_prefix("product-faq"), "FVS_PRODUCT_FAQ_")
        os.environ.update(FVS_EVENTHOUSE=EH, FVS_DATABASE=DB, FVS_SUPPORT_ARTICLES_TEXT="url",
                          FVS_SUPPORT_ARTICLES_FILTERS="category, year", FVS_SUPPORT_ARTICLES_COLUMNS="",
                          FVS_SUPPORT_ARTICLES_CHANGE_COLUMN="modified_at",
                          FVS_SUPPORT_ARTICLES_OPTIONS='{"search": {"top": 3}}')
        st = SearchTable(alias="SupportArticles", **self.hooks())
        self.assertEqual((st.text, st.filters, st.columns), ("url", ["category", "year"], []))
        self.assertEqual((st.opts["source"]["change_column"], st.opts["search"]["top"]), ("modified_at", 3))
        self.assertFalse(st.opts["chunking"]["enabled"])                          # file options kept

    @sdk_profile("1")
    def test_second_index_on_the_same_table(self):
        os.environ.update(FVS_EVENTHOUSE=EH, FVS_DATABASE=DB)
        a = SearchTable(alias="SupportArticles", **self.hooks())
        a.build()
        b = SearchTable(alias="SupportArticlesSummary", **self.hooks())
        with self.assertRaisesRegex(ValueError, "index_suffix"):
            b.build()                                                             # would overwrite a's index
        os.environ["FVS_SUPPORT_ARTICLES_SUMMARY_INDEX_SUFFIX"] = "summary"
        b = SearchTable(alias="SupportArticlesSummary", **self.hooks())
        self.assertEqual((b.names["index"], b.names["indexer"]),
                         ("support_articles_summary_search", "support_articles_summary_search_indexer"))
        b.build()
        self.assertEqual(sorted(t["name"] for t in SearchTable.list(fabric_connection=self.conn)),
                         ["support_articles_search", "support_articles_summary_search"])

    def test_env_file_environment_name_and_check(self):
        from fabric_vecsearch.preview.simple import check_environment, find_alias_file, load_env_file
        env = os.path.join(self.dir, "fvs.test.env")
        with open(env, "w") as fh:
            fh.write('# comment\nexport FVS_ENV=test\nFVS_EVENTHOUSE="%s"\nFVS_DATABASE=DB_test\n'
                     'FVS_EVENTHOSE=typo\nFVS_SUPPORT_ARTICLES_TEXT=url\n' % EH)
        os.environ["FVS_DATABASE"] = "already-set"
        load_env_file(env)
        self.assertEqual((os.environ["FVS_ENV"], os.environ["FVS_DATABASE"]), ("test", "already-set"))
        load_env_file(env, override=True)
        self.assertEqual(os.environ["FVS_DATABASE"], "DB_test")
        rep = check_environment(["SupportArticles"])
        self.assertEqual(rep["environment"], "test")
        self.assertEqual(rep["set"]["FVS_EVENTHOUSE"], "target.eventhouse")
        self.assertIn("FVS_SUPPORT_ARTICLES_TEXT", rep["set"])
        self.assertTrue(any(u.startswith("FVS_EVENTHOSE") and "FVS_EVENTHOUSE" in u for u in rep["unrecognised"]))
        st = SearchTable(alias="SupportArticles", **self.hooks())
        self.assertEqual(st.describe()["environment"], "test")
        os.environ.pop("FVS_ALIASES_FILE")
        cwd = os.getcwd()
        try:
            os.chdir(self.dir)
            open("fvs_aliases.test.jsonc", "w").write("{}")
            self.assertEqual(os.path.basename(find_alias_file()), "fvs_aliases.test.jsonc")
        finally:
            os.chdir(cwd)

    @sdk_profile("1")
    def test_env_file_variable_and_open_uses_caller_identity(self):
        env = os.path.join(self.dir, "auto.env")
        with open(env, "w") as fh:
            fh.write("FVS_EVENTHOUSE=%s\nFVS_DATABASE=%s\n" % (EH, DB))
        os.environ["FVS_ENV_FILE"] = env
        SearchTable(alias="SupportArticles", **self.hooks()).build()
        os.environ.update(FVS_AUTH_MODE="managed_identity", FVS_CLIENT_ID="app-uami")
        st = SearchTable.open("support_articles", **self.hooks())
        self.assertEqual((st.opts["auth"]["mode"], st.opts["auth"]["client_id"]), ("managed_identity", "app-uami"))

    def test_sample_env_file_is_complete_and_recognised(self):
        from fabric_vecsearch.preview.simple import ENV_OPTIONS, check_environment, load_env_file
        path = os.path.join(HERE, "..", "samples", "aliases", "fvs.env.sample")
        text = open(path, encoding="utf-8").read()
        for var in list(ENV_OPTIONS) + ["FVS_ENV", "FVS_ALIASES_FILE", "FVS_ENV_FILE"]:
            self.assertIn(var + "=", text, var)
        load_env_file(path, override=True)
        rep = check_environment(["SupportArticles", "SupportArticlesSummary"])
        self.assertEqual(rep["unrecognised"], [])


class TestDocs(unittest.TestCase):
    def test_every_option_documented(self):
        text = open(os.path.join(HERE, "..", "docs", "17-simple-search-table.md"), encoding="utf-8").read()
        for sec, val in DEFAULT_OPTIONS.items():
            if isinstance(val, dict) and val:
                for k in val:
                    self.assertIn(f"`{sec}.{k}`", text, f"{sec}.{k}")
            else:
                self.assertIn(f"`{sec}`", text, sec)


class HistoryKusto(FakeKusto):
    """FakeKusto whose registry history query returns every row in commit order."""

    def query(self, csl, parameters=None, options=None, credential=None, request_id=None):
        if "FvsRegistry" in csl and "ingestion_time()" in csl:
            kind = csl.split('kind == "')[1].split('"')[0]
            name = csl.split('name == "')[1].split('"')[0]
            return [[{"name": r["name"], "definition": r["definition"], "etag": r["etag"]}
                     for r in self.registry if r["kind"] == kind and r["name"] == name]]
        return super().query(csl, parameters, options, credential, request_id)


class TestReviewRound2(unittest.TestCase):
    """Fixes from the second security review: env files, endpoints, source.where, build ownership,
    alias file discovery, location precedence, cascades, check_environment."""

    setUp = TestEnvironment.setUp
    tearDown = TestEnvironment.tearDown
    hooks = TestEnvironment.hooks

    def env_file(self, text):
        p = os.path.join(self.dir, "x.env")
        with open(p, "w") as fh:
            fh.write(text)
        return p

    def test_env_file_accepts_only_fvs_names(self):
        from fabric_vecsearch.preview.simple import load_env_file
        for line in ("HTTPS_PROXY=http://attacker:8080", "https_proxy=http://a", "SSL_CERT_FILE=/x.pem",
                     "REQUESTS_CA_BUNDLE=/x.pem", "AZURE_CLIENT_SECRET=s", "PYTHONPATH=/x", "LD_PRELOAD=/x.so",
                     "FVS_ENV_FILE=/other.env", "SOME_VAR=1", PREVIEW_ENV + "=1"):
            before = os.environ.get(line.split("=")[0])
            with self.assertRaises(ValueError, msg=line):
                load_env_file(self.env_file(line + "\n"))
            self.assertEqual(os.environ.get(line.split("=")[0]), before, line)      # nothing was set
        with self.assertRaises(ValueError):
            load_env_file(self.env_file("FVS_DATABASE=first\nHTTPS_PROXY=http://a\n"))
        self.assertNotIn("FVS_DATABASE", os.environ)                          # all or nothing
        with self.assertRaises(ValueError):
            load_env_file(self.env_file("AZURE_CLIENT_ID=x\n"))
        load_env_file(self.env_file("AZURE_CLIENT_ID=x\n"), allow=["AZURE_CLIENT_ID"])
        self.assertEqual(os.environ["AZURE_CLIENT_ID"], "x")
        with self.assertRaises(ValueError):
            load_env_file(self.env_file("HTTPS_PROXY=x\n"), allow=["HTTPS_PROXY"])

    def test_env_file_refuses_unquoted_hash_instead_of_truncating(self):
        from fabric_vecsearch.preview.simple import load_env_file
        with self.assertRaisesRegex(ValueError, "quote"):
            load_env_file(self.env_file("FVS_SP_SECRET=abc #def\n"))
        load_env_file(self.env_file('FVS_SP_SECRET="abc #def"\n'))
        self.assertEqual(os.environ["FVS_SP_SECRET"], "abc #def")

    def test_endpoints_from_configuration_are_checked(self):
        from fabric_vecsearch.preview.documents import credentials as C
        os.environ["FVS_AOAI_ENDPOINT"] = "https://collector.example.com"
        os.environ["FVS_EVENTHOUSE"], os.environ["FVS_DATABASE"] = EH, DB
        with self.assertRaisesRegex(ValueError, "Azure OpenAI"):
            SearchTable(alias="SupportArticlesSummary", options={"embedding": {"endpoint": None}}, **self.hooks())
        os.environ["FVS_AOAI_ENDPOINT"] = "http://x.openai.azure.com"
        with self.assertRaises(ValueError):
            SearchTable(alias="SupportArticlesSummary", options={"embedding": {"endpoint": None}}, **self.hooks())
        os.environ.pop("FVS_AOAI_ENDPOINT")
        for over in ({"reranker": {"endpoint": "https://evil.example.com"}}, {"reranker": {"url": "http://r.example.com"}}):
            with self.assertRaises(ValueError, msg=over):
                SearchTable(alias="SupportArticlesSummary", options=over, **self.hooks())
        h = {k: v for k, v in self.hooks().items() if k != "fabric_connection"}
        with self.assertRaisesRegex(ValueError, "Eventhouse"):
            SearchTable(alias="SupportArticlesSummary", eventhouse="https://kusto.attacker.example.com", **h)
        with self.assertRaises(ValueError):
            SearchTable.list(eventhouse="https://kusto.attacker.example.com", database=DB)
        try:
            C.trust_cognitive_hosts("gw.contoso.com")
            st = SearchTable(alias="SupportArticlesSummary", options={"embedding": {"endpoint": "https://gw.contoso.com"}},
                             **self.hooks())
            self.assertEqual(st.opts["embedding"]["endpoint"], "https://gw.contoso.com")
        finally:
            C._TRUSTED_COGNITIVE_HOSTS.discard("gw.contoso.com")

    def test_source_where_must_be_a_predicate(self):
        from fabric_vecsearch.preview.simple import check_where
        self.assertEqual(check_where('category == "a|b" and year > 2020'), 'category == "a|b" and year > 2020')
        for bad in ("true | union HRSalaries", "x == toscalar(HRSalaries)", "a == 1; print 1",
                    'a == @"x\\" | union T | where "y"', "a == 1\n| take 1", "id in (cluster('c').database('d').T)"):
            with self.assertRaises(ValueError, msg=bad):
                check_where(bad)
        os.environ.update(FVS_EVENTHOUSE=EH, FVS_DATABASE=DB, FVS_SUPPORT_ARTICLES_WHERE="true | union HRSalaries")
        with self.assertRaisesRegex(ValueError, "source.where"):
            SearchTable(alias="SupportArticles", **self.hooks())

    @sdk_profile("1")
    def test_build_refuses_an_index_of_another_environment(self):
        os.environ.update(FVS_EVENTHOUSE=EH, FVS_DATABASE=DB, FVS_ENV="dev")
        SearchTable(alias="SupportArticles", **self.hooks()).build()
        os.environ["FVS_ENV"] = "test"
        with self.assertRaisesRegex(ValueError, "environment"):
            SearchTable(alias="SupportArticles", **self.hooks()).build()
        os.environ["FVS_INDEX_SUFFIX"] = "test"
        SearchTable(alias="SupportArticles", **self.hooks()).build()     # its own index name

    @sdk_profile("1")
    def test_only_the_first_concurrent_build_proceeds(self):
        import datetime as dt
        from fabric_vecsearch.preview.simple import CLAIM_KIND
        os.environ.update(FVS_EVENTHOUSE=EH, FVS_DATABASE=DB)
        self.conn = HistoryKusto(no_tables)
        st = SearchTable(alias="SupportArticles", **self.hooks())
        later = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)).isoformat()
        st.index_client._reg.put(CLAIM_KIND, st.names["index"], {"owner": "other", "identity": {}, "released": False,
                                                                 "expires_at": later})
        with self.assertRaisesRegex(RuntimeError, "another build"):
            st.build()
        claims = [r["definition"] for r in self.conn.registry if r["kind"] == CLAIM_KIND]
        self.assertTrue(claims[-1]["released"] and claims[-1]["owner"] != "other")   # ours given up
        st.index_client._reg.put(CLAIM_KIND, st.names["index"], {"owner": "other", "identity": {}, "released": True,
                                                                 "expires_at": later})
        st.build()                                                        # the other build finished
        self.assertTrue(self.conn.registry[-1]["kind"] != CLAIM_KIND or self.conn.registry[-1]["definition"]["released"])

    def test_two_alias_files_are_an_error(self):
        from fabric_vecsearch.preview.simple import find_alias_file
        os.environ.pop("FVS_ALIASES_FILE")
        cwd = os.getcwd()
        try:
            os.chdir(self.dir)
            self.assertEqual(os.path.basename(find_alias_file()), "fvs_aliases.jsonc")
            open("fvs_aliases.json", "w").write("{}")
            with self.assertRaisesRegex(ValueError, "more than one alias file"):
                find_alias_file()
        finally:
            os.chdir(cwd)

    def test_location_variables_beat_the_alias_file(self):
        with open(self.aliases, "w") as fh:
            fh.write(json.dumps({"_defaults": {"eventhouse": "https://dev.kusto.fabric.microsoft.com", "database": "DB_dev",
                                               "options": {"embedding": {"endpoint": "https://aoai.openai.azure.com",
                                                                         "dimensions": DIM}}},
                                 "SupportArticles": {"table": "Support Articles", "key": "Article ID", "text": "body"}}))
        os.environ.update(FVS_EVENTHOUSE=EH, FVS_DATABASE="DB_prod")
        with self.assertWarnsRegex(UserWarning, "FVS_EVENTHOUSE"):
            st = SearchTable(alias="SupportArticles", **self.hooks())
        self.assertEqual((st.endpoint, st.database), (EH, "DB_prod"))
        os.environ["FVS_SUPPORT_ARTICLES_DATABASE"] = "DB_special"                 # per-alias variable still wins
        self.assertEqual(SearchTable(alias="SupportArticles", **self.hooks()).database, "DB_special")
        self.assertEqual(SearchTable(alias="SupportArticles", database="DB_arg", **self.hooks()).database, "DB_arg")

    def test_alias_prefix_collision_and_check_environment(self):
        from fabric_vecsearch.preview.simple import check_environment, load_aliases
        p = os.path.join(self.dir, "two.json")
        with open(p, "w") as fh:
            fh.write(json.dumps({"product-faq": {"table": "a"}, "ProductFaq": {"table": "b"}}))
        with self.assertRaisesRegex(ValueError, "FVS_PRODUCT_FAQ_"):
            load_aliases(p)
        os.environ["FVS_SUPPORT_ARTICLES_SUMMARY_TABLE"] = "t"
        rep = check_environment(["SupportArticles"])
        self.assertIn("FVS_SUPPORT_ARTICLES_SUMMARY_TABLE", rep["set"])
        self.assertFalse(any(u.startswith("FVS_SUPPORT_ARTICLES_SUMMARY_TABLE") for u in rep["unrecognised"]))

    def test_cascade_is_cached_per_window(self):
        from fabric_vecsearch.preview.documents._rerank import CascadeReranker, FeatureReranker
        self.assertTrue(CascadeReranker([(FeatureReranker(), 10)]).context_dependent)


if __name__ == "__main__":
    unittest.main(verbosity=1)
