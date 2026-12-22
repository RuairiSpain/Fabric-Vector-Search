"""Tests for the client SDK (fabric_vecsearch.preview.documents).

Run from experiments/search-preview:  python3 tests/test_sdk.py
Engines covered: LocalEngine (end to end), EventhouseEngine (generated KQL + parsing
through a fake Kusto connection), EndpointEngine (in-process WSGI transport).
"""
import asyncio
import io
import json
import math
import os
import random
import subprocess
import sys
import time
import unittest
import warnings
from contextlib import contextmanager
from unittest.mock import Mock, patch
from urllib.parse import unquote, urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if os.environ.get("FVS_TEST_INSTALLED") != "1":
    sys.path.insert(0, os.path.join(HERE, "..", "python"))
    sys.path.insert(0, os.path.join(ROOT, "src"))
warnings.filterwarnings("ignore", category=UserWarning)

from fabric_vecsearch.preview.documents import (IndexDocumentsBatch, PreviewFeatureNotAvailable, SearchClient,  # noqa: E402
                                                SearchIndexingBufferedSender, ResourceNotFoundError,
                                                ClientAuthenticationError, HttpResponseError, PREVIEW_FEATURE_TIERS)
from fabric_vecsearch.preview.documents._engine import EventhouseEngine, LocalEngine  # noqa: E402
from fabric_vecsearch.preview.documents._http import HttpPipeline, Response  # noqa: E402
from fabric_vecsearch.preview.documents._kql import q as kq  # noqa: E402
from fabric_vecsearch.preview.documents._kusto import vector_literal  # noqa: E402
from fabric_vecsearch.preview.documents.credentials import (AccessToken, AzureKeyCredential, OnBehalfOf,  # noqa: E402
                                                            StaticTokenCredential, TokenCache)
from fabric_vecsearch.preview.documents.indexes import SearchIndexClient  # noqa: E402
from fabric_vecsearch.preview.documents.indexes._index_client import create_commands, validate_index  # noqa: E402
from fabric_vecsearch.preview.documents.indexes.models import (  # noqa: E402
    AnalyzeTextOptions, ExhaustiveKnnAlgorithmConfiguration, FabricRerankerParameters, HnswAlgorithmConfiguration,
    HnswParameters, MagnitudeScoringFunction, MagnitudeScoringParameters, ScoringProfile, SearchableField, SearchField,
    SearchFieldDataType, SearchIndex, SemanticConfiguration,
    SemanticField, SemanticPrioritizedFields, SemanticSearch, SimpleField, SynonymMap, VectorSearch, VectorSearchProfile,
    AzureOpenAIVectorizer, AzureOpenAIVectorizerParameters, hnsw_to_effort)
from fabric_vecsearch.preview.documents.models import (  # noqa: E402
    HybridSearch, VectorFilterMode, VectorizableImageUrlQuery, VectorizableTextQuery, VectorizedQuery,
    VectorSimilarityThreshold)

DIM, N, CLUSTERS = 32, 3000, 24
WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"]
PREVIEW_ENV = "FABRIC_VECSEARCH_ENABLE_PREVIEW"


@contextmanager
def sdk_profile(value=None):
    with patch.dict(os.environ):
        if value is None:
            os.environ.pop(PREVIEW_ENV, None)
        else:
            os.environ[PREVIEW_ENV] = value
        yield


def make_index(name="docs", semantic=True):
    fields = [SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True),
              SearchableField(name="title"), SearchableField(name="content"),
              SimpleField(name="category", type=SearchFieldDataType.String, filterable=True, facetable=True),
              SimpleField(name="year", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
              SearchField(name="contentVector", type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                          searchable=True, vector_search_dimensions=DIM, vector_search_profile_name="p1")]
    vs = VectorSearch(profiles=[VectorSearchProfile(name="p1", algorithm_configuration_name="hnsw1", vectorizer_name="aoai")],
                      algorithms=[HnswAlgorithmConfiguration(name="hnsw1", parameters=HnswParameters(ef_search=500))],
                      vectorizers=[AzureOpenAIVectorizer(vectorizer_name="aoai", parameters=AzureOpenAIVectorizerParameters(
                          resource_url="https://x.openai.azure.com", deployment_name="emb", model_name="text-embedding-3-small"))])
    ss = SemanticSearch(configurations=[SemanticConfiguration(
        name="sem", prioritized_fields=SemanticPrioritizedFields(title_field=SemanticField(field_name="title"),
                                                                 content_fields=[SemanticField(field_name="content")]),
        fabric_reranker=FabricRerankerParameters(kind="webApi", url="https://rerank.example/score", window=20))]) if semantic else None
    return SearchIndex(name=name, fields=fields, vector_search=vs, semantic_search=ss)


def make_docs(seed=7):
    rnd = random.Random(seed)
    centers = [[rnd.gauss(0, 1) for _ in range(DIM)] for _ in range(CLUSTERS)]
    docs = []
    for i in range(N):
        c = i % CLUSTERS
        v = [x + rnd.gauss(0, 0.35) for x in centers[c]]
        words = [WORDS[c % len(WORDS)], WORDS[(c * 7 + 3) % len(WORDS)], rnd.choice(WORDS)]
        docs.append({"id": f"d{i}", "title": f"{words[0]} doc {i}", "content": " ".join(words) + " sample text",
                     "category": ["news", "blog", "docs", "faq"][c % 4], "year": 2020 + (i % 6), "contentVector": v})
    return docs, centers


def ordered_fixture():
    idx = make_index()
    idx.field("id").sortable = True
    idx.fields.append(SimpleField(name="priority", type="Edm.Int32", sortable=True))
    rows = [{"id": k, "priority": p, "category": category, "title": "apple", "content": "apple",
             "contentVector": ([0, 1] if k == "e" else [1, 0]) + [0] * (DIM - 2)}
            for k, p, category in (("c", 2, "visible"), ("a", 1, "visible"), ("b", 2, "visible"),
                                   ("d", None, "visible"), ("e", 7, "visible"), ("hidden", 99, "hidden"))]
    return idx, rows


def order_oracle(rows, *, descending=True):
    return [r["id"] for r in sorted(rows, key=lambda r: (
        r["priority"] is not None if descending else r["priority"] is None,
        -(r["priority"] or 0) if descending else (r["priority"] or 0), r["id"]))]


def hashing_vectorizer(text, _vectorizer=None):
    rnd = random.Random(hash(text) % (2 ** 31))
    return [rnd.gauss(0, 1) for _ in range(DIM)]


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def overlap_reranker(query, passages):
    qs = set(query.lower().split())
    return [min(4.0, len(qs & set(p.lower().split()))) for p in passages]


class FakeKusto:
    """Records KQL and returns scripted rows. handler(csl, params) -> list of tables or None."""

    def __init__(self, handler=None):
        self.queries, self.cmds, self.ingested, self.creds = [], [], [], []
        self.handler = handler or (lambda csl, p: None)
        self.registry = []
        self.http = HttpPipeline(transport=lambda *a: Response(200, {}, b"{}"))

    def _token(self, cred):
        self.creds.append(cred.token("https://kusto.kusto.windows.net/.default") if cred is not None else None)

    def query(self, csl, parameters=None, options=None, credential=None, request_id=None):
        self.queries.append((csl, parameters))
        self._token(credential)
        if "FvsRegistry" in csl:
            kind = csl.split('kind == "')[1].split('"')[0]
            name = csl.split('name == "')[1].split('"')[0] if 'name == "' in csl else None
            prefix = csl.split('name startswith_cs "')[1].split('"')[0] if 'name startswith_cs "' in csl else None
            latest = {}
            for r in self.registry:
                if r["kind"] == kind and (name is None or r["name"] == name):
                    if prefix and (not r["name"].startswith(prefix) or
                                   ("matches regex" in csl and "/" in r["name"][len(prefix):])):
                        continue
                    latest[r["name"]] = r
            return [[{"name": r["name"], "definition": r["definition"], "etag": r["etag"], "deleted": r["deleted"]}
                     for r in latest.values() if "where not(deleted)" not in csl or not r["deleted"]]]
        out = self.handler(csl, parameters)
        if out is None and "print _ambiguous" in csl:
            return [[], [{"_ambiguous": 0, **({"_total": 0} if "_total = fvs_total" in csl else {})}]]
        return out if out is not None else [[]]

    def mgmt(self, csl, credential=None):
        self.cmds.append(csl)
        if csl.startswith(".set-or-append FvsRegistry"):
            kind = csl.split('kind = "')[1].split('"')[0]
            name = csl.split('name = "')[1].split('"')[0]
            payload = csl.split("parse_json(@'")[1].rsplit("'), etag", 1)[0].replace("''", "'")
            etag = csl.split('etag = "')[1].split('"')[0] if 'etag = "' in csl else "e"
            self.registry.append({"kind": kind, "name": name, "definition": json.loads(payload), "etag": etag,
                                  "deleted": "deleted = true" in csl})
        return [[]]

    def ingest_stream(self, table, records, mapping_name, credential=None):
        self.ingested.append((table, records, mapping_name))


class TestImportAndModels(unittest.TestCase):
    def test_invalid_reranker_config_never_suggests_enabling_preview(self):
        params = FabricRerankerParameters
        configs = (
            (params(), "needs resource_url and deployment_name"),
            (params(kind="webApi"), "needs url"),
            (params(kind="webApi", url="/score"), "must use https"),
            (params(kind="cascade", stages=[params(window=5)]), "needs resource_url and deployment_name"),
            (params(kind="feature", cache_size=-1), "cache_size"),
            (params(kind="cascade", cache_size=10, stages=[
                params(kind="feature", window=5, cache_size=-1)]), "cache_size"),
        )
        for value in (None, "1"):
            for config, message in configs:
                with self.subTest(value=value, config=config), sdk_profile(value):
                    idx, rows = ordered_fixture()
                    idx.semantic_search.configurations[0].fabric_reranker = config
                    idx.field("title").synonym_map_names = ["fruit"]
                    engine = LocalEngine(idx, rows, synonym_maps=[SynonymMap(name="fruit", synonyms=["apple, pome"])])
                    send = Mock()
                    with (SearchClient("memory://", "docs", None, fabric_engine=engine, transport=send) as client,
                          patch.object(client._rt, "resolve_policy", wraps=client._rt.resolve_policy) as resolve,
                          patch.object(engine, "synonym_maps", wraps=engine.synonym_maps) as synonyms):
                        with self.assertRaisesRegex(ValueError, message) as denied:
                            list(client.search("apple", query_type="semantic"))
                        self.assertNotIn(PREVIEW_ENV, str(denied.exception))
                        resolve.assert_not_called()
                        synonyms.assert_not_called()
                    send.assert_not_called()
                    self.assertEqual(engine.counter.get("search", 0), 0)

    def test_reranker_cache_zero_overrides_cascade_default(self):
        params = FabricRerankerParameters
        for profile in (None, "1"):
            for size, sends in ((0, 2), (None, 1), (2, 1)):
                with self.subTest(profile=profile, size=size), sdk_profile(profile):
                    idx = make_index()
                    idx.semantic_search.configurations[0].fabric_reranker = params(kind="cascade", cache_size=5, stages=[
                        params(kind="webApi", url="https://rank.example/score", cache_size=size)])
                    engine = LocalEngine(idx, [{"id": "a", "title": "apple", "content": "apple"}])
                    send = Mock(return_value=Response(200, {}, b'{"scores":[3]}'))
                    with SearchClient("memory://", "docs", None, fabric_engine=engine, transport=send) as client:
                        if profile is None:
                            with self.assertRaisesRegex(PreviewFeatureNotAvailable, "semantic_reranking"):
                                client.search("apple", query_type="semantic")
                            send.assert_not_called()
                        else:
                            for _ in range(2):
                                rows = list(client.search("apple", query_type="semantic"))
                                self.assertEqual([r["@search.reranker_score"] for r in rows], [3])
                            self.assertEqual(send.call_count, sends)

    def test_selected_semantic_config_only_and_trusted_override(self):
        idx, docs = ordered_fixture()
        other = SemanticConfiguration(name="other", prioritized_fields=SemanticPrioritizedFields(
            content_fields=[SemanticField(field_name="title")]),
            fabric_reranker=FabricRerankerParameters(kind="feature", cache_size=0))
        idx.semantic_search.configurations.append(other)
        idx.semantic_search.configurations[0].fabric_reranker = FabricRerankerParameters(kind="webApi")
        engine = LocalEngine(idx, docs)
        send = Mock()
        with sdk_profile("1"):
            with SearchClient("memory://", "docs", None, fabric_engine=engine, transport=send) as client:
                self.assertTrue(list(client.search("apple", query_type="semantic", semantic_configuration_name="other")))
            override = Mock(side_effect=overlap_reranker)
            with SearchClient("memory://", "docs", None, fabric_engine=engine, reranker=override,
                              transport=send) as client:
                self.assertTrue(list(client.search("apple", query_type="semantic")))
            override.assert_called_once()
        send.assert_not_called()

    def test_supported_profile_without_opt_in(self):
        idx, rows = ordered_fixture()
        engine = LocalEngine(idx, rows)
        vector = [1, 0] + [0] * (DIM - 2)
        options = dict(vector_queries=[VectorizedQuery(vector=vector)], select=["id"],
                       include_total_count=True, facets=["category"], top=3, order_by="id")
        with sdk_profile(), SearchClient("memory://", "docs", None, fabric_engine=engine) as client:
            supported = client.search("apple", **options)
            expected = (list(supported), supported.get_count(), supported.get_facets())
            before = engine.counter.copy()
            with self.assertRaises(PreviewFeatureNotAvailable) as denied:
                client.search("apple", query_type="full")
            self.assertEqual(denied.exception.feature, "query_type=full")
            self.assertIn(PREVIEW_ENV + "=1", str(denied.exception))
            self.assertEqual(engine.counter, before)
        with sdk_profile("1"), SearchClient("memory://", "docs", None, fabric_engine=engine) as client:
            opted_in = client.search("apple", **options)
            self.assertEqual((list(opted_in), opted_in.get_count(), opted_in.get_facets()), expected)
            self.assertTrue(list(client.search("title:apple", query_type="full")))

    def test_preview_profile_requires_exact_value(self):
        idx, rows = ordered_fixture()
        for value in (None, "", "0", "false", "true", " 1", "1 ", "01", "1"):
            with self.subTest(value=value), sdk_profile(value):
                with SearchClient("memory://", "docs", None, fabric_engine=LocalEngine(idx, rows)) as client:
                    if value == "1":
                        self.assertTrue(list(client.search("title:apple", query_type="full")))
                    else:
                        with self.assertRaises(PreviewFeatureNotAvailable):
                            client.search("title:apple", query_type="full")

    def test_search_profile_classifies_execution_and_index_defaults(self):
        idx, rows = ordered_fixture()
        idx.scoring_profiles = [ScoringProfile(name="boost", functions=[
            MagnitudeScoringFunction(field_name="priority", boost=2,
                                     parameters=MagnitudeScoringParameters(boosting_range_start=0,
                                                                           boosting_range_end=10))])]
        engine = LocalEngine(idx, rows)
        vector = [1, 0] + [0] * (DIM - 2)
        embed = Mock(return_value=vector)
        image = Mock(return_value=vector)
        rerank = Mock(side_effect=overlap_reranker)
        llm = Mock(return_value='{"queries":["pear"],"answers":[]}')
        opts = dict(fabric_engine=engine, vectorizer=embed, image_vectorizer=image, reranker=rerank, fabric_llm=llm)
        cases = (
            ("scoring_profile", {"scoring_profile": "boost"}),
            ("query_type=full", {"query_type": "FULL"}),
            ("query_type=full", {"filter": "not search.ismatch('title:pear','title','full')"}),
            ("query_type=full", {"vector_queries": [VectorizedQuery(vector=vector,
                                  filter_override="search.ismatch('title:apple','title','full')")]}),
            ("semantic_reranking", {"query_type": "Semantic"}),
            ("semantic_captions", {"query_type": "semantic", "query_caption": "extractive"}),
            ("semantic_answers", {"query_type": "semantic", "query_answer": "extractive"}),
            ("query_speller", {"query_speller": "lexicon"}),
            ("query_rewrites", {"query_type": "semantic", "query_rewrites": "generative|count-1"}),
            ("query_rewrites", {"query_type": "semantic", "vector_queries": [
                VectorizableTextQuery(text="apple", query_rewrites="generative")]}),
            ("vectorizable_text_query", {"vector_queries": [VectorizableTextQuery(text="apple")]}),
            ("vectorizable_image_query", {"vector_queries": [VectorizableImageUrlQuery(url="https://images.example/a")]}),
        )
        with sdk_profile(), SearchClient("memory://", "docs", None, **opts) as off:
            before = engine.counter.copy()
            for name, request in cases:
                with self.subTest(feature=name), self.assertRaises(PreviewFeatureNotAvailable) as denied:
                    off.search("apple", top=2, **request)
                self.assertEqual(denied.exception.feature, name)
            self.assertEqual(engine.counter, before)
            for hook in (embed, image, rerank, llm):
                hook.assert_not_called()
            self.assertTrue(list(off.search("apple", query_speller="none", query_answer="none",
                                           query_caption="none", query_rewrites="none")))
            idx.default_scoring_profile = "boost"
            with self.assertRaisesRegex(PreviewFeatureNotAvailable, "scoring_profile"):
                off.search("apple")
            idx.default_scoring_profile = None

        with sdk_profile("1"), SearchClient("memory://", "docs", None, **opts) as on:
            for name, request in cases:
                with self.subTest(feature=name):
                    self.assertTrue(list(on.search("apple", top=2, **request)))
            idx.default_scoring_profile = "boost"
            self.assertTrue(list(on.search("apple")))
        for hook in (embed, image, rerank, llm):
            hook.assert_called()

    def test_import_is_light(self):
        code = ("import sys, warnings; warnings.simplefilter('ignore'); import fabric_vecsearch.preview.documents as d;"
                "from fabric_vecsearch.preview.documents import models, indexes, aio, knowledgebases;"
                "print('pandas' in sys.modules, 'numpy' in sys.modules)")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        self.assertEqual(out.stdout.split(), ["False", "False"])

    def test_tokenizer_matches_preview(self):
        from fabric_vecsearch.preview.documents._text import query_terms
        from fabric_vecsearch.preview.text import query_terms as qt2
        for t in ["The Quick-brown fox's 2nd jump, é accent", "a an the of", "Ünïcode wörds and_snake"]:
            self.assertEqual(query_terms(t), qt2(t))

    def test_index_round_trip_and_mapping(self):
        idx = make_index()
        back = SearchIndex.from_json(json.loads(json.dumps(idx.to_json())))
        self.assertEqual(back.to_json(), idx.to_json())
        self.assertTrue(back.field("contentVector").is_vector)
        self.assertEqual(hnsw_to_effort(50), "fast")
        self.assertEqual(hnsw_to_effort(500), "accurate")
        cmds = create_commands(idx, table_exists=False)
        self.assertIn("contentVector:dynamic", cmds[0])
        self.assertIn("year:int", cmds[0])
        self.assertTrue(any("Vector16" in c for c in cmds))
        self.assertTrue(any("ingestion json mapping" in c for c in cmds))
        self.assertFalse(any(".create-merge" in c for c in create_commands(idx, table_exists=True)))

    def test_validation_and_feature_registry(self):
        idx = make_index()
        idx.scoring_profiles = [ScoringProfile(name="boost")]
        validate_index(idx)                                  # tier 2: scoring profiles are valid now
        idx.fields[1].analyzer_name = "no.such.analyzer"
        with self.assertRaises(ValueError):
            validate_index(idx)
        for feat, (tier, hint) in PREVIEW_FEATURE_TIERS.items():
            self.assertIn(tier, (2, 3, 4))
            self.assertTrue(hint)

    def test_identifiers_and_vector_literal(self):
        self.assertEqual(kq("Docs"), "Docs")
        self.assertEqual(kq("my table"), "['my table']")
        for bad in ["x']; .drop table T", "a\nb", ""]:
            with self.assertRaises(ValueError):
                kq(bad)
        self.assertEqual(vector_literal([0.123456789, 1, -2.5e-9]), "dynamic([0.1234568,1,-2.5e-09])")


class TestLocalEngineEndToEnd(unittest.TestCase):
    def test_keyword_rewrite_count_and_facets_cover_distinct_full_matches(self):
        from dataclasses import replace
        from fabric_vecsearch.preview.documents._odata import Principals
        from fabric_vecsearch.preview.documents._plan_builder import build_plan, text_leg_for

        idx, _ = ordered_fixture()
        idx.fields.append(SearchField(name="owners", type="Collection(Edm.String)",
                                      filterable=True, permission_filter="userIds"))
        rows = [{"id": k, "title": title, "category": category, "owners": owners}
                for k, title, category, owners in (("a", "apple", "fruit", ["all"]),
                                                 ("b", "apple pear", "fruit", ["all"]),
                                                 ("c", "pear", "other", ["all"]),
                                                 ("d", "pear", "fruit", []),
                                                 ("e", "apple", "excluded", ["all"]))]
        engine = LocalEngine(idx, rows)
        base = build_plan(idx, "apple", max_window=1, top=1, order_by="id",
                          hybrid_search=HybridSearch(max_text_recall_size=1),
                          filter="category ne 'excluded'", facets=["category"], include_total_count=True)
        base.security = Principals(("owners",), ("test",))
        for word, keys in (("apple", {"a", "b"}), ("pear", {"a", "b", "c"})):
            with self.subTest(rewrite=word):
                leg = text_leg_for(idx, word, syntax="simple", mode="any", fields=base.search_fields, k=1,
                                   weight=1., synonym_maps=None, field_weights=None, name="kw1")
                plan = replace(base, extra_text=[leg])
                local = engine.search(plan)
                self.assertEqual(len(local.hits), 1)
                expected = [{"value": cat, "count": sum(r["id"] in keys and r["category"] == cat for r in rows)}
                            for cat in ("fruit", "other") if any(r["id"] in keys and r["category"] == cat for r in rows)]
                self.assertEqual((local.count, local.facets["category"]), (len(keys), expected))

                def respond(csl, params):
                    self.assertIn("let fvs_text_matches = union (fvs_kw_m | project id = tostring(id)), "
                                  "(fvs_kw1_m | project id = tostring(id)) | distinct id;", csl)
                    self.assertEqual(csl.count("where tostring(id) in (fvs_text_matches)"), 2)
                    for line in (l for l in csl.splitlines() if l.startswith(("let fvs_kw_m", "let fvs_kw1_m"))):
                        self.assertIn('category != "excluded"', line)
                        self.assertIn("set_intersect(todynamic(owners)", line)
                    return [[dict(rows[0], rank=1, score=1., _present=True)],
                            [{"value": item["value"], "Count": item["count"]} for item in expected],
                            [{"_ambiguous": 0, "_total": len(keys)}]]

                direct = EventhouseEngine(FakeKusto(respond)).search(plan)
                self.assertEqual((direct.count, direct.facets["category"]), (len(keys), expected))

    def test_recall_caps_preserve_independent_limits_and_reject_invalid_types(self):
        from fabric_vecsearch.preview.documents._plan_builder import build_plan
        from fabric_vecsearch.preview.documents.indexes.models import RescoringOptions, ScalarQuantizationCompression

        idx = make_index()
        local = SearchClient("memory://", "docs", None, fabric_engine=LocalEngine(idx))
        conn = FakeKusto()
        direct = SearchClient("memory://", "docs", None, index_definition=idx, fabric_engine=EventhouseEngine(conn))
        for client in (local, direct):
            for value in (0, -1, True, "5", 1.5, 1001):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "k_nearest_neighbors"):
                    client.search("apple", vector_queries=[VectorizedQuery(vector=[0.1] * DIM,
                                                                           k_nearest_neighbors=value)])
            for value in (0, False, "5", 5.0, 10001):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_text_recall_size"):
                    client.search("apple", hybrid_search=HybridSearch(max_text_recall_size=value))
        self.assertEqual(conn.queries, [])
        req = dict(order_by="year", top=1, filter="year ge 2020", vector_filter_mode="postFilter",
                   hybrid_search=HybridSearch(max_text_recall_size=10_000),
                   vector_queries=[VectorizedQuery(vector=[0.1] * DIM, k_nearest_neighbors=1000)])
        plan = build_plan(idx, "apple", max_window=4, **req)
        self.assertEqual((plan.rank_pool, plan.vectors[0].k, plan.text.k), (4, 1000, 10_000))
        self.assertEqual(plan.vectors[0].candidate_limit("postFilter", True), 5000)
        self.assertEqual(plan.vectors[0].candidate_limit("strictPostFilter", True), 1000)
        idx.vector_search.compressions = [ScalarQuantizationCompression(
            compression_name="scalar", rescoring_options=RescoringOptions(default_oversampling=51))]
        idx.vector_search.profiles[0].compression_name = "scalar"
        for client in (local, direct):
            for value in (None, 50.0001, True, "5", float("inf")):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    client.search(vector_queries=[VectorizedQuery(vector=[0.1] * DIM, k_nearest_neighbors=1000,
                                                                   oversampling=value)])
        self.assertFalse(conn.queries)
        leg = VectorizedQuery(vector=[0.1] * DIM, k_nearest_neighbors=1000, oversampling=50)
        self.assertEqual(build_plan(idx, vector_queries=[leg]).vectors[0].candidate_limit("preFilter", False), 50_000)

    def test_ordered_browse_pages_match_single_window(self):
        idx, rows = ordered_fixture()
        idx.fields.append(SearchField(name="owners", type="Collection(Edm.String)",
                                      filterable=True, permission_filter="userIds"))
        for row in rows:
            row["owners"] = ["all"] if row["id"] != "hidden" else []
        engine = LocalEngine(idx, rows)
        query = dict(order_by=["priority desc", "id asc"], filter="category eq 'visible'",
                     select=["id"], include_total_count=True, facets=["category"])
        with SearchClient("memory://", "docs", None, fabric_engine=engine) as client:
            oracle = order_oracle([r for r in rows if r["owners"]])
            self.assertEqual(oracle, ["d", "e", "b", "c", "a"])
            self.assertEqual([r["id"] for r in client.search("*", top=5, **query)], oracle)
            paged = client.search("*", skip=1, top=3, fabric_page_size=2, **query)
            pages = [list(p) for p in paged.by_page()]
            self.assertEqual([[r["id"] for r in p] for p in pages], [["e", "b"], ["c"]])
            self.assertEqual([r["id"] for r in paged], oracle[1:4])
            self.assertTrue(all("priority" not in r for p in pages for r in p))
            self.assertEqual(paged.get_count(), 5)
            self.assertEqual(paged.get_facets()["category"], [{"value": "visible", "count": 5}])
            self.assertIsNone(paged.continuation_token)
            self.assertEqual([r["id"] for r in client.search("*", top=2, select=["id"])], ["a", "b"])
            self.assertEqual([r["id"] for r in client.search("*", top=5, order_by="priority asc")],
                             order_oracle([r for r in rows if r["owners"]], descending=False))

    def test_ordered_relevance_pool_and_populations_do_not_depend_on_page(self):
        idx, rows = ordered_fixture()
        rows.append(dict(rows[0], id="nonmatch", title="pear", content="pear", contentVector=None))
        query = dict(order_by="priority desc", filter="category eq 'visible'", select=["id"],
                     include_total_count=True, facets=["category"])
        v = [1, 0] + [0] * (DIM - 2)
        with SearchClient("memory://", "docs", None, fabric_engine=LocalEngine(idx, rows), max_window=5) as client:
            for text, vectors in (("apple", []), (None, [VectorizedQuery(vector=v, exhaustive=True)]),
                                  (None, [VectorizedQuery(vector=v)]), ("apple", [VectorizedQuery(vector=v)])):
                for page_size in (1, 2, 5):
                    with self.subTest(text=text, vectors=vectors, page_size=page_size):
                        pager = client.search(text, vector_queries=vectors, top=3, skip=1,
                                              fabric_page_size=page_size, **query)
                        self.assertEqual([r["id"] for r in pager], ["e", "b", "c"])
                        self.assertEqual([h["rank"] for h in pager._res.hits], [1, 2, 3, 4])
                        self.assertEqual(pager.get_count(), 5)
                        self.assertEqual(pager.get_facets()["category"], [{"value": "visible", "count": 5}])
            for exhaustive in (False, True):
                vector = VectorizedQuery(vector=v, k_nearest_neighbors=2, exhaustive=exhaustive)
                p = client.search(vector_queries=[vector], top=2, **query)
                self.assertEqual([r["id"] for r in p], ["b", "a"], "vector ties cut at id, not insertion order")
                self.assertEqual(p.get_count(), 2)
            p = client.search("apple", top=2, hybrid_search=HybridSearch(max_text_recall_size=2), **query)
            self.assertEqual([r["id"] for r in p], ["b", "a"])
            self.assertEqual(p.get_count(), 5, "keyword totals count matches, not recalled hits")
            empty = client.search("apple", skip=4, top=1, hybrid_search=HybridSearch(max_text_recall_size=2), **query)
            self.assertEqual(list(empty), [])
            self.assertEqual(empty.get_count(), 5)

    @sdk_profile("1")
    def test_ordered_local_relevance_transforms_before_page_cut(self):
        idx, rows = ordered_fixture()
        rows[0]["title"] = "apple pear"
        rows[0]["year"] = 2025
        idx.scoring_profiles = [ScoringProfile(name="boost", functions=[
            MagnitudeScoringFunction(field_name="year", boost=10, parameters=MagnitudeScoringParameters(
                boosting_range_start=2020, boosting_range_end=2025))])]
        engine = LocalEngine(idx, rows)
        with SearchClient("memory://", "docs", None, fabric_engine=engine, reranker=overlap_reranker) as client:
            for options in ({"query_type": "semantic", "semantic_query": "pear"}, {"scoring_profile": "boost"}):
                with self.subTest(options=options):
                    p = client.search("apple", top=3, order_by="priority desc", select=["id"],
                                      filter="category eq 'visible'", fabric_page_size=1, **options)
                    self.assertEqual([r["id"] for r in p], ["d", "e", "c"])
                    self.assertTrue(p._res.order_applied)
            self.assertEqual(engine.counter["fetch"], 0)

    def test_vector_legs_use_their_own_field_and_metric(self):
        from fabric_vecsearch.preview.documents._plan_builder import build_plan
        from fabric_vecsearch.preview.documents._kql import build_search, Names
        idx = make_index(semantic=False)
        for field, metric in (("distance", "euclidean"), ("magnitude", "dotProduct")):
            idx.vector_search.algorithms.append(HnswAlgorithmConfiguration(
                name=field, parameters=HnswParameters(metric=metric)))
            idx.vector_search.profiles.append(VectorSearchProfile(name=field, algorithm_configuration_name=field))
            idx.fields.append(SearchField(name=field, type="Collection(Edm.Single)", searchable=True,
                                          vector_search_dimensions=2, vector_search_profile_name=field))
        eng = LocalEngine(idx, [{"id": "near", "distance": [1e8 + 1, 1e8], "magnitude": [1, 0]},
                                {"id": "far", "distance": [1e8 + 2, 1e8], "magnitude": [4, 0]}])
        with SearchClient("memory://", "docs", None, fabric_engine=eng) as c:
            for field, vector, expected in (("distance", [1e8, 1e8], ["near", "far"]),
                                            ("magnitude", [1, 0], ["far", "near"]),
                                            ("contentVector", [1] * DIM, [])):
                results = list(c.search(vector_queries=[VectorizedQuery(vector=vector, fields=field, exhaustive=True)]))
                self.assertEqual([r["id"] for r in results], expected)
            hits = list(c.search(vector_queries=[VectorizedQuery(vector=[1, 0], fields="magnitude")]))
            self.assertEqual([doc["@search.score"] for doc in hits], [4, 1])
        plan = build_plan(idx, None, vector_queries=[
            VectorizedQuery(vector=[1, 0], fields="distance,magnitude"),
            VectorizedQuery(vector=[0, 1], fields="magnitude")])
        names = {f: Names(idx.table, "id", f) for f in ("distance", "magnitude")}
        _, params = build_search(plan, names, {})
        self.assertEqual(list(params), ["fvs_q_v0", "fvs_q_v1", "fvs_q_v2"])

    @classmethod
    def setUpClass(cls):
        cls.docs, cls.centers = make_docs()
        cls.index = make_index()
        cls.engine = LocalEngine(cls.index, cls.docs, nprobe=8)
        cls.client = SearchClient("memory://local", "docs", None, fabric_engine=cls.engine,
                                  vectorizer=hashing_vectorizer, reranker=overlap_reranker, page_size=10)
        with sdk_profile("1"):
            cls.preview_client = SearchClient("memory://local", "docs", None, fabric_engine=cls.engine,
                                              vectorizer=hashing_vectorizer, reranker=overlap_reranker, page_size=10)

    def test_vector_search_items_and_recall(self):
        rnd = random.Random(1)
        recalls = []
        for t in range(10):
            qv = [x + rnd.gauss(0, 0.5) for x in self.centers[t]]
            res = list(self.client.search(None, vector_queries=[VectorizedQuery(vector=qv, k_nearest_neighbors=10,
                                                                                fields="contentVector")], top=10))
            self.assertEqual(len(res), 10)
            self.assertNotIn("contentVector", res[0])          # vectors only when selected
            self.assertIn("@search.score", res[0])
            self.assertIn("@search.reranker_score", res[0])
            exact = sorted(self.docs, key=lambda d: -cos(qv, d["contentVector"]))[:10]
            recalls.append(len({r["id"] for r in res} & {d["id"] for d in exact}) / 10)
        self.assertGreaterEqual(sum(recalls) / len(recalls), 0.9)

    def test_vectorizable_text_query_uses_vectorizer(self):
        res = list(self.preview_client.search(
            None, vector_queries=[VectorizableTextQuery(text="hello", k_nearest_neighbors=5)], top=5))
        self.assertEqual(len(res), 5)

    def test_prefilter_and_threshold(self):
        qv = self.centers[2]
        res = list(self.client.search(None, vector_queries=[VectorizedQuery(
            vector=qv, k_nearest_neighbors=20, threshold=VectorSimilarityThreshold(value=0.5))],
            filter="category eq 'docs' and year ge 2022", vector_filter_mode=VectorFilterMode.PRE_FILTER,
            select=["id", "category", "year"], top=20))
        self.assertTrue(res)
        for r in res:
            self.assertEqual(r["category"], "docs")
            self.assertGreaterEqual(r["year"], 2022)
            self.assertGreaterEqual(r["@search.score"], 0.5)
        with self.assertRaises(Exception):
            list(self.client.search(None, vector_queries=[VectorizedQuery(vector=qv)], filter="title eq 'x'"))

    def test_hybrid_rrf(self):
        res = list(self.client.search("alpha delta", vector_queries=[VectorizedQuery(vector=self.centers[0],
                                                                                    k_nearest_neighbors=50)], top=10))
        self.assertEqual(len(res), 10)
        self.assertLessEqual(res[0]["@search.score"], 2 / 61 + 1e-9)      # RRF scale, like AI Search hybrid
        text_only = list(self.client.search("alpha", top=5, search_mode="all"))
        self.assertTrue(all("alpha" in (r["title"] + " " + r["content"]) for r in text_only))

    def test_paging_one_search_then_lookups_and_continuation(self):
        self.engine.counter.update(search=0, fetch=0)
        paged = self.client.search(None, vector_queries=[VectorizedQuery(vector=self.centers[3], k_nearest_neighbors=30)],
                                   top=30, include_total_count=True)
        pages = paged.by_page()
        first = list(next(pages))
        token = paged.continuation_token
        self.assertEqual(len(first), 10)
        self.assertEqual(paged.get_count(), 30)
        self.assertEqual(self.engine.counter["search"], 1)
        # resume in a "new request" from the token: no new search, only a document lookup
        resumed = self.client.search(None, vector_queries=[VectorizedQuery(vector=self.centers[3])], top=30)
        rest = [list(p) for p in resumed.by_page(continuation_token=token)]
        self.assertEqual([len(p) for p in rest], [10, 10])
        self.assertEqual(self.engine.counter["search"], 1)
        all_ids = [r["id"] for r in first] + [r["id"] for p in rest for r in p]
        self.assertEqual(len(set(all_ids)), 30)
        direct = [r["id"] for r in self.client.search(None, vector_queries=[VectorizedQuery(
            vector=self.centers[3], k_nearest_neighbors=30)], top=30)]
        self.assertEqual(all_ids, direct)

    def test_semantic_rerank(self):
        res = list(self.preview_client.search(
            "alpha bravo", query_type="semantic", semantic_configuration_name="sem",
            vector_queries=[VectorizableTextQuery(text="alpha bravo", k_nearest_neighbors=30)], top=10))
        rr = [r["@search.reranker_score"] for r in res]
        self.assertTrue(all(x is not None for x in rr))
        self.assertEqual(rr, sorted(rr, reverse=True))

    def test_order_by(self):
        res = list(self.client.search(None, vector_queries=[VectorizedQuery(vector=self.centers[5], k_nearest_neighbors=20)],
                                      order_by=["year desc"], top=20, select="id,year"))
        years = [r["year"] for r in res]
        self.assertEqual(years, sorted(years, reverse=True))

    def test_former_stubs_now_work_and_bad_input_is_rejected(self):
        r = self.client.search("alpha", facets=["category"], highlight_fields="content", top=5)
        self.assertEqual(sum(f["count"] for f in r.get_facets()["category"]), r.get_count() or
                         sum(f["count"] for f in r.get_facets()["category"]))
        self.assertTrue(list(self.preview_client.search("title:alpha AND content:bravo~1", query_type="full", top=3)))
        with self.assertRaises(ValueError):                      # answers need semantic ranking, like AI Search
            list(self.client.search("alpha", query_answer="extractive"))
        with self.assertRaises(ValueError):                      # no suggester defined on this index
            self.client.suggest("al", "sg")
        with self.assertRaises(ValueError):                      # image queries need a multimodal vectorizer
            list(self.client.search(None, vector_queries=[VectorizableImageUrlQuery(url="https://x/y.png")]))
        with self.assertRaises(TypeError):
            self.client.search("alpha", not_a_real_kwarg=1)


class TestLocalWrites(unittest.TestCase):
    def setUp(self):
        docs, self.centers = make_docs()
        self.index = make_index(semantic=False)
        self.engine = LocalEngine(self.index, docs[:500])
        self.client = SearchClient("memory://", "docs", None, fabric_engine=self.engine)

    def test_upload_normalises_merge_delete(self):
        r = self.client.upload_documents([{"id": "n1", "title": "new", "contentVector": [3.0] + [0.0] * (DIM - 1)}])
        self.assertTrue(r[0].succeeded)
        stored = self.client.get_document("n1", selected_fields=["contentVector"])["contentVector"]
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in stored)), 1.0, places=6)
        self.assertEqual(self.client.merge_documents([{"id": "n1", "year": 2030}])[0].status_code, 200)
        self.assertEqual(self.client.get_document("n1")["title"], "new")
        self.assertEqual(self.client.merge_documents([{"id": "missing", "year": 1}])[0].status_code, 404)
        self.client.delete_documents([{"id": "n1"}])
        with self.assertRaises(ResourceNotFoundError):
            self.client.get_document("n1")
        with self.assertRaises(ValueError):
            self.client.upload_documents([{"id": "bad", "contentVector": [1.0, 2.0]}])

    def test_batch_and_buffered_sender(self):
        b = IndexDocumentsBatch()
        b.add_upload_actions([{"id": "b1", "title": "x", "contentVector": [1.0] * DIM}])
        b.add_delete_actions({"id": "d0"})
        res = self.client.index_documents(b)
        self.assertEqual(len(res), 2)
        seen = []
        sender = SearchIndexingBufferedSender("memory://", "docs", None, fabric_engine=self.engine, auto_flush_interval=0,
                                              initial_batch_action_count=3, on_progress=lambda a: seen.append(a["id"]))
        sender.upload_documents([{"id": f"s{i}", "title": "s", "contentVector": [1.0] * DIM} for i in range(2)])
        self.assertEqual(len(seen), 0)                     # below the batch size: buffered
        sender.upload_documents([{"id": f"s{i}", "title": "s", "contentVector": [1.0] * DIM} for i in range(2, 4)])
        self.assertEqual(len(seen), 4)                     # batch size reached: flushed
        sender.upload_documents([{"id": "s4", "title": "s", "contentVector": [1.0] * DIM}])
        sender.close()                                     # close flushes the rest
        self.assertEqual(len(seen), 5)
        self.assertEqual(self.client.get_document_count(), 500 - 1 + 1 + 5)

    def test_buffer_correlates_reorders_and_does_not_replay_unknown_results(self):
        sent, ok, failed, removed = [], [], [], []

        def transport(method, url, headers, body):
            ids = [a["docKey"] for a in json.loads(body)["value"]]
            sent.append(ids)
            results = {"a": {"status": True}, "b": {"status": len(sent) > 1, "statusCode": 429}}
            return Response(200, {}, json.dumps({"value": [{"key": k, **results[k]}
                                                            for k in reversed(ids) if k in results]}).encode())

        with SearchIndexingBufferedSender("https://search.example.com", "docs", None, transport=transport,
                                          auto_flush_interval=0, fabric_key_field="docKey",
                                          on_error=lambda a: failed.append(a["docKey"]),
                                          on_progress=lambda a: ok.append(a["docKey"]),
                                          on_remove=lambda a: removed.append(a["docKey"])) as sender:
            sender.upload_documents([{"docKey": k} for k in ("a", "b", "c", "a")])
            self.assertTrue(sender.flush())
        self.assertEqual(sent, [["a", "b", "c"], ["b"], ["a"]])
        self.assertEqual((ok, failed, sorted(removed)), (["a", "b", "a"], ["c"], ["a", "a", "b", "c"]))
        with self.assertRaises(RuntimeError):
            sender.upload_documents([{"docKey": "d"}])

    def test_buffer_reports_indeterminate_transport_failure_without_replay(self):
        sent = []

        def transport(*args):
            sent.append(args)
            return Response(503, {"X-MS-Request-ID": "upstream"}, b"{}")

        sender = SearchIndexingBufferedSender("https://search.example.com", "docs", None, transport=transport,
                                              auto_flush_interval=0)
        sender.upload_documents([{"id": "a"}])
        with self.assertRaises(HttpResponseError) as error:
            sender.close()
        self.assertEqual((len(sent), error.exception.status_code, error.exception.request_id), (1, 503, "upstream"))


def _state():
    return {"index_version": 3, "status": "active", "nlist": 256, "nprobe": 16, "dim": DIM,
            "metric": "cosine", "backend": "fixture", "built_at": "2026-12-20T05:00:00Z",
            "rows_at_build": 30_000, "baseline_mse": 0.1, "baseline_recall": 0.95,
            "watermark": "2026-12-20T05:00:00.0000007Z"}


def state_row(payload=None, stamp="2026-12-20T05:10:00.1234567", **row):
    return dict({"state": payload if payload is not None else _state(), "index_version": 3,
                 "status": "active", "updated_at": stamp}, **row)


class TestEventhouseEngine(unittest.TestCase):
    def test_frozen_core_wheel_supports_current_row_browse_but_not_indexed_search(self):
        from pathlib import Path
        from fabric_vecindex.kql import current_source_rows

        wheel = Path(ROOT, "dist", "fabric_vecindex-0.2.1-py3-none-any.whl")
        if not wheel.is_file():
            self.skipTest("checked-in core wheel is not present in this source distribution")
        code = """
import json
import os
from unittest.mock import Mock

from fabric_vecindex import kql
from fabric_vecsearch.preview._eventhouse import current_source_rows
from fabric_vecsearch.preview.backends.eventhouse import EventhouseSearchBackend
from fabric_vecsearch.preview.documents import HttpResponseError, PreviewFeatureNotAvailable, SearchClient
from fabric_vecsearch.preview.documents._engine import EventhouseEngine
from fabric_vecsearch.preview.documents._odata import Principals
from fabric_vecsearch.preview.documents._search_client import _ReadPolicy
from fabric_vecsearch.preview.documents.indexes.models import SearchSuggester, SimpleField
from fabric_vecsearch.preview.documents.models import VectorizedQuery
from test_sdk import DIM, FakeKusto, ordered_fixture

assert kql.__file__.startswith(os.environ["EXPECTED_CORE_WHEEL"] + "/"), kql.__file__
assert not hasattr(kql, "current_source_rows")
idx, _ = ordered_fixture()
idx.fields.append(SimpleField(name="fvs_rev_at", type="Edm.DateTimeOffset"))
idx.field("title").analyzer_name = "keyword"
idx.suggesters = [SearchSuggester(name="sg", source_fields=["title"])]
calls = []
def respond(csl, params):
    calls.append(csl)
    assert "VecState" not in csl and "VecCentroids" not in csl
    assert 'set_intersect(todynamic(owners)' in csl
    if "fvs_page_ids" in csl:
        assert "sort by fvs_sort_0 desc nulls first, score desc, id asc | take 2" in csl
        assert "fvs_rev_at_ = ingestion_time()" in csl
        return [[{"id": "d", "rank": 1, "score": 1., "_present": True},
                 {"id": "e", "rank": 2, "score": 1., "_present": False}],
                [{"_ambiguous": 0, "_total": 5}]]
    assert 'where tostring(id) in ("e")' in csl
    assert csl.splitlines()[0] == (
        'let fvs_source_rows = docs | where tostring(id) in ("e") | project '
        + ", ".join(kql._q(f.name) for f in idx.fields) + ", fvs_rev_at_ = ingestion_time();"
    )
    return [[{"id": "e"}], [{"_ambiguous": 0}]]

client = SearchClient("memory://", "docs", None, index_definition=idx, page_size=1,
                      fabric_engine=EventhouseEngine(FakeKusto(respond)))
client._rt.resolve_policy = lambda *_: _ReadPolicy(
    security=Principals(("owners",), ("reader",)), protected=True)
query = dict(order_by="priority desc", select=["id"], top=2, include_total_count=True)
p = client.search("*", **query)
assert [[r["id"] for r in page] for page in p.by_page()] == [["d"], ["e"]]
assert p.get_count() == 5 and p.continuation_token is None and len(calls) == 2
client._rt.engine.conn.handler = lambda *_: [[], [{"_ambiguous": 1, "_total": 0}]]
try:
    list(client.search("*", **query))
except HttpResponseError as err:
    assert "ambiguous current document" in str(err)
else:
    raise AssertionError("an ambiguous old-wheel browse succeeded")

client._rt.engine.conn.queries.clear()
try:
    list(client.search(vector_queries=[VectorizedQuery(vector=[0.1] * DIM)], top=1))
except PreviewFeatureNotAvailable as err:
    assert "confirmed state and source revision" in str(err)
else:
    raise AssertionError("indexed SDK search accepted the old core")
assert client._rt.engine.conn.queries == []
def exact(csl, params):
    assert "VecState" not in csl and "VecCentroids" not in csl and "VecIndex_v" not in csl
    assert "fvs_source" in csl and "series_cosine_similarity" in csl
    return [[], [{"_ambiguous": 0}]]

client._rt.engine.conn.handler = exact
assert list(client.search(vector_queries=[VectorizedQuery(vector=[0.1] * DIM, exhaustive=True)], top=1)) == []
assert len(client._rt.engine.conn.queries) == 1

def auxiliary(csl, params):
    matching = "has_prefix" in csl
    analyzer = ", fvs_t_title" if matching else ""
    assert csl.splitlines()[0] == (
        "let fvs_source_rows = docs | project "
        + ", ".join(kql._q(f.name) for f in idx.fields) + analyzer + ", fvs_rev_at_ = ingestion_time();"
    )
    assert "fvs_source | where (array_length(set_intersect(todynamic(owners)" in csl
    assert "print _ambiguous = toscalar(fvs_current" in csl
    if matching:
        assert 'fvs_t_title has_prefix "ap"' in csl
        assert csl.splitlines()[-2].endswith(" | project id = tostring(id), title;")
        return [[{"id": "a", "title": "apple"}], [{"_ambiguous": 0}]]
    return [[{"Count": 1}], [{"_ambiguous": 0}]]

client._rt.engine.conn.handler = auxiliary
assert client.suggest("ap", "sg") == [{"id": "a", "@search.text": "apple"}]
assert client.autocomplete("ap", "sg") == [{"text": "apple", "query_plus_text": "apple"}]
assert client.get_document_count() == 1

store = Mock(metric="cosine")
store.names = kql.KqlNames("docs", "id", "contentVector")
backend = EventhouseSearchBackend(store)
try:
    backend.vector_search([1., 0.], 1, 2, None, exact=False)
except PreviewFeatureNotAvailable:
    pass
else:
    raise AssertionError("indexed notebook search accepted the old core")
store.read_state.assert_not_called()
store.query.assert_not_called()

args = ("docs", "id", ("id", "fvs_rev_at", "fvs_rev_left"))
print(json.dumps([current_source_rows(*args), current_source_rows(*args, ids='"a"', project=True)]))
"""
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", FVS_TEST_INSTALLED="1",
                   EXPECTED_CORE_WHEEL=str(wheel),
                   PYTHONPATH=os.pathsep.join((str(wheel), os.path.join(HERE, "..", "python"), HERE)))
        run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        args = ("docs", "id", ("id", "fvs_rev_at", "fvs_rev_left"))
        expected = [current_source_rows(*args), current_source_rows(*args, ids='"a"', project=True)]
        self.assertEqual(json.loads(run.stdout), json.loads(json.dumps(expected)))

    def test_incompatible_generation_blocks_sidecars_for_regular_and_compressed_legs(self):
        from fabric_vecsearch.preview.documents.indexes.models import ScalarQuantizationCompression

        for compressed in (False, True):
            for mismatch in ({"dim": DIM + 1}, {"metric": "euclidean"}):
                with self.subTest(compressed=compressed, mismatch=mismatch):
                    idx = make_index()
                    if compressed:
                        idx.vector_search.compressions = [ScalarQuantizationCompression(compression_name="scalar")]
                        idx.vector_search.profiles[0].compression_name = "scalar"

                    def respond(csl, params):
                        if "VecState" in csl:
                            return [[state_row(dict(_state(), **mismatch))]]
                        self.assertNotIn("VecCentroids", csl)
                        self.assertNotIn("VecIndex_v", csl)
                        self.assertIn("series_cosine_similarity", csl)
                        return [[], [{"_ambiguous": 0}]]

                    conn = FakeKusto(respond)
                    client = SearchClient("memory://", "docs", None, index_definition=idx,
                                          fabric_engine=EventhouseEngine(conn))
                    with self.assertRaisesRegex(HttpResponseError, "generation dimension or metric"):
                        list(client.search(vector_queries=[VectorizedQuery(vector=[0.1] * DIM)], top=1))
                    self.assertEqual(len(conn.queries), 1)
                    self.assertIn("VecState", conn.queries[0][0])
                    list(client.search(vector_queries=[VectorizedQuery(vector=[0.1] * DIM, exhaustive=True)], top=1))
                    self.assertEqual(len(conn.queries), 2)

    @sdk_profile("1")
    def test_datetime_fallback_keeps_seventh_digit_in_both_directions_and_single_pages(self):
        idx = make_index()
        idx.fields.append(SimpleField(name="occurred", type="Edm.DateTimeOffset", sortable=True))
        idx.scoring_profiles = [ScoringProfile(name="boost", functions=[
            MagnitudeScoringFunction(field_name="year", boost=2, parameters=MagnitudeScoringParameters(
                boosting_range_start=2020, boosting_range_end=2025))])]
        rows = [{"id": i, "title": "apple", "content": "apple", "year": 2024, "occurred": ts}
                for i, ts in (("a", "2026-01-01T00:00:00.1234568+0000"),
                              ("b", "2026-01-01T01:30:00.1234567+0130"),
                              ("c", "2025-12-31T23:00:00.1234569-0100"), ("d", None),
                              ("e", "2026-01-01T00:00:01.0234567+00:00"), ("f", "2026-01-01T00:00:02Z"))]

        def respond(csl, params):
            self.assertIn("occurred = format_datetime(occurred, 'yyyy-MM-ddTHH:mm:ss.fffffffZ')", csl)
            inline = [dict(doc, rank=r, score=1., _present=True, occurred=doc["occurred"] or "")
                      for r, doc in enumerate(rows, 1)]
            return [inline, [{"_ambiguous": 0}]]

        for engine in (LocalEngine(idx, rows), EventhouseEngine(FakeKusto(respond))):
            c = SearchClient("memory://", "docs", None, fabric_engine=engine, index_definition=idx,
                             reranker=overlap_reranker)
            for options in ({"query_type": "semantic"}, {"scoring_profile": "boost"}):
                expected_asc = ["b", "a", "c", "e", "f", "d"]
                for direction, expected in (("asc", expected_asc), ("desc", expected_asc[::-1])):
                    with self.subTest(engine=type(engine).__name__, options=options, direction=direction):
                        p = c.search("apple", order_by=f"occurred {direction}", select=["id"],
                                     fabric_page_size=1, top=len(expected), **options)
                        self.assertEqual([[r["id"] for r in page] for page in p.by_page()], [[i] for i in expected])
                        first = list(c.search("apple", order_by=f"occurred {direction}", select=["id"],
                                              fabric_page_size=1, top=1, **options))
                        self.assertEqual([r["id"] for r in first], expected[:1])

    def test_ivf_cut_requires_current_vector_assignment_before_scoring(self):
        # Synthetic revision times are deliberately on both sides of the checkpoint.
        from fabric_vecsearch.preview.documents._plan_builder import build_plan
        before, wm, after = (f"2026-12-20T0{h}:00:00.0000007Z" for h in (4, 5, 6))
        for update in (before, after):
            for predicate, mode in ((None, "preFilter"), ("year ge 2020", "preFilter"),
                                    ("year ge 2020", "postFilter"), ("year ge 2020", "strictPostFilter")):
                with self.subTest(update=update, mode=mode, filtered=predicate):
                    rows = [("stale", "2026-12-20T03:00:00.0000007Z", [1, 0] + [0] * (DIM - 2), 2024),
                            ("stale", update, [], 2024), ("neighbor", before, [0, 1] + [0] * (DIM - 2), 2024)]
                    current = {r[0]: r for r in sorted(rows, key=lambda r: r[1])}
                    assignments = [("stale", rows[0][1], 1.0), ("neighbor", before, 0.0)]
                    oracle = sorted((x for x in assignments if current[x[0]][1] == x[1] <= wm
                                     and len(current[x[0]][2]) == DIM), key=lambda x: (-x[2], x[0]))[:1]

                    def respond(csl, params):
                        if "VecState" in csl:
                            return [[state_row()]]
                        ivf, tail = (next(l for l in csl.splitlines() if l.startswith(f"let fvs_v0_{n} "))
                                     for n in ("ivf", "tail"))
                        self.assertIn("join kind=leftsemi (fvs_source", ivf)
                        self.assertIn("revision = todatetime(source_at)", ivf)
                        self.assertIn("array_length(todynamic(contentVector)) == 32", ivf)
                        self.assertIn("on id, revision", ivf)
                        self.assertLess(ivf.index("on id, revision"), ivf.index("extend score"))
                        self.assertLess(ivf.index("extend score"), ivf.index("| take "))
                        self.assertIn("isnull(fvs_rev_at) or fvs_rev_at > datetime(" + wm, tail)
                        self.assertIn("array_length(todynamic(contentVector)) == 32", tail)
                        self.assertNotIn("coalesce(source_revision, indexed_at)", csl)
                        if predicate and mode == "preFilter":
                            self.assertLess(ivf.index("year >="), ivf.index("on id, revision"))
                        return [[{"id": i, "score": score, "_present": True, "rank": rank}
                                 for rank, (i, _, score) in enumerate(oracle, 1)], [{"_ambiguous": 0}]]

                    idx, _ = ordered_fixture()
                    engine = EventhouseEngine(FakeKusto(respond))
                    plan = build_plan(idx, filter=predicate, vector_filter_mode=mode, top=1, select=["id"],
                                      vector_queries=[VectorizedQuery(vector=[0.1] * DIM, k_nearest_neighbors=1)])
                    self.assertEqual(engine.search(plan).hits, [{"id": "neighbor", "score": 0.0, "rank": 1}])

    def test_confirmed_state_blocks_ties_or_generation_mismatch_without_using_cached_state(self):
        from fabric_vecindex.kql import state_query
        client, conn = self.make(rows=self.rows(1))
        engine = client._rt.engine
        search = lambda: list(client.search(vector_queries=[VectorizedQuery(vector=[0.1] * DIM)], top=1))
        self.assertEqual(len(search()), 1)
        csl = next(q for q, _ in conn.queries if "VecState" in q)
        self.assertEqual(csl, state_query(engine.names(client._index(), "contentVector")))
        old = conn.handler
        conn.handler = lambda csl, p: [[state_row(), state_row(stamp="2026-12-20T05:10:00.1234566")]] \
            if "VecState" in csl else old(csl, p)
        self.assertEqual(len(search()), 1, "different 100 ns publication times do not tie")
        for rows in ([state_row(), state_row()], [state_row(index_version=4)], [state_row(status="building")],
                     [state_row(dict(_state(), status="retired"))],
                     [state_row(dict(_state(), centroid_table="docs_VecCentroids_v9"))],
                     [state_row(dict(_state(), watermark="bad"))]):
            with self.subTest(rows=rows):
                conn.queries.clear()
                conn.handler = lambda csl, p: [rows] if "VecState" in csl else self.fail("unexpected ranked query")
                with self.assertRaises(HttpResponseError):
                    search()
                self.assertEqual(len([q for q, _ in conn.queries if "VecState" in q]), 1)

    def test_legacy_assignment_schema_fails_without_using_assignment_time_as_revision(self):
        c, conn = self.make()
        old = conn.handler
        err = HttpResponseError("Failed to resolve scalar expression named 'source_at'", status_code=400)

        def respond(csl, params):
            if "page_ids" in csl:
                self.assertIn("revision = todatetime(source_at)", csl)
                raise err
            return old(csl, params)

        conn.handler = respond
        q = VectorizedQuery(vector=[0.1] * DIM)
        with self.assertRaises(HttpResponseError) as raised:
            list(c.search(vector_queries=[q], top=1))
        self.assertIs(raised.exception, err)
        self.assertEqual(len([q for q, _ in conn.queries if "page_ids" in q]), 1)

    def test_ranked_kql_serializes_total_order_before_take(self):
        client, conn = self.make()
        idx, _ = ordered_fixture()
        idx.fields[-1].name = "task-priority"
        client._index_def = idx
        vector = VectorizedQuery(vector=[0.2] * DIM, k_nearest_neighbors=12)
        list(client.search("apple", vector_queries=[vector], order_by=["task-priority desc"],
                           select=["id"], top=3))
        csl, params = conn.queries[-1]
        self.assertNotRegex(csl, r"\|\s*top\s+\d+\s+by\s+[^;\n|]*,")
        self.assertIn("sort by score desc, id asc | take 12", csl)
        self.assertIn("sort by score desc, id asc | take 1000", csl)
        self.assertIn("fvs_sort_0 = ['task-priority']", csl)
        self.assertIn("fvs_q_v0", params)
        self.assertIn("union (fvs_v0 | sort by score desc, id asc | extend r = row_number()", csl)
        self.assertIn("summarize score = sum(c) by id;", csl)
        self.assertIn("join kind=inner (fvs_alive) on id | project-away id1 | sort by score desc, id asc", csl)
        self.assertIn("sort by fvs_sort_0 desc nulls first, score desc, id asc | take 3 | extend rank = row_number()", csl)
        self.assertIn("fvs_ranked | where rank > 0 and rank <= 3", csl)
        self.assertRegex(csl, r"join kind=leftouter \(fvs_docs\).*sort by rank asc")
        self.assertNotIn("task-priority", next(l for l in csl.splitlines() if l.startswith("let fvs_docs")))
        self.assertRegex(csl, r"sort by s desc, cluster_id asc \| take \d+ \| extend rn = row_number\(\)")
        self.assertIn("cluster_id in (fvs_v0_probes)", csl)
        self.assertNotIn("cluster_key", csl)
        self.assertNotIn("materialize(docs", csl)

    def test_ordered_direct_browse_and_keyword_paging_reauthorize_projection(self):
        from fabric_vecsearch.preview.documents._odata import Principals
        from fabric_vecsearch.preview.documents._search_client import _ReadPolicy

        idx, rows = ordered_fixture()
        idx.fields.append(SearchField(name="owners", type="Collection(Edm.String)",
                                      filterable=True, permission_filter="userIds"))
        visible = [r for r in rows if r["id"] != "hidden"]
        oracle = order_oracle(visible)
        policy = Principals(("owners",), ("reader",))

        def response(csl, params):
            if "page_ids" in csl:
                self.assertIn("category == \"visible\"", csl)
                self.assertIn('fvs_docs = fvs_source | where (array_length(set_intersect(todynamic(owners)', csl)
                self.assertIn("fvs_rev_rows == 1 and fvs_rev_unstamped == 0", csl)
                self.assertIn("fvs_rev_latest == 1 or fvs_rev_unstamped > 0 or fvs_rev_at == fvs_rev_stamp", csl)
                self.assertNotIn("take_any(*)", csl)
                return [[{"id": i, "score": 1.0, "rank": r, "_present": r in (2, 3)}
                         for r, i in enumerate(oracle[:4], 1)],
                        [{"value": "visible", "Count": 5}], [{"_ambiguous": 0, "_total": 5}]]
            self.assertIn('where tostring(id) in ("c")', csl)
            self.assertIn("fvs_source | where (array_length(set_intersect(todynamic(owners)", csl)
            return [[{"id": "c"}], [{"_ambiguous": 0}]]

        c = SearchClient("memory://", "docs", None, index_definition=idx,
                         fabric_engine=EventhouseEngine(FakeKusto(response)), page_size=2)
        # The fake returns oracle results; query-shape assertions independently check backend work.
        from unittest.mock import patch
        with patch.object(c._rt, "resolve_policy", return_value=_ReadPolicy(security=policy, protected=True)):
            for text in ("*", "apple"):
                with self.subTest(text=text):
                    p = c.search(text, order_by="priority desc, id asc", filter="category eq 'visible'",
                                 select=["id"], top=3, skip=1, include_total_count=True, facets=["category"])
                    self.assertEqual([[r["id"] for r in page] for page in p.by_page()], [["e", "b"], ["c"]])
                    self.assertEqual(p.get_count(), 5)
                    self.assertEqual(p.get_facets()["category"], [{"value": "visible", "count": 5}])
                    self.assertIsNone(p.continuation_token)
                    csl = c._rt.engine.conn.queries[-2][0]
                    if text == "*":
                        self.assertRegex(csl, r"fvs_ranked = materialize\(fvs_source \| where .*owners.*"
                                              r"sort by fvs_sort_0 desc nulls first, fvs_sort_1 asc nulls last \| take 4")
                        self.assertIn("fvs_total = toscalar(fvs_source | where ", csl)
                    else:
                        self.assertIn("fvs_kw_m = fvs_source | where ", csl)
                        self.assertIn("fvs_total = toscalar(fvs_kw_m | count)", csl)

    def test_eventhouse_ordered_rank_rejects_ambiguous_source_and_keeps_empty_count(self):
        from fabric_vecsearch.preview.documents._plan_builder import build_plan
        idx, _ = ordered_fixture()
        plan = build_plan(idx, "apple", order_by="priority", include_total_count=True, top=1)
        for meta, error in (([], "did not confirm current document"), ([{"_ambiguous": 1}], "ambiguous current document"),
                            ([{"_ambiguous": 0, "_total": 7}], None)):
            engine = EventhouseEngine(FakeKusto(lambda csl, params: [[], meta] if "page_ids" in csl else None))
            if error:
                with self.assertRaisesRegex(HttpResponseError, error):
                    engine.search(plan)
            else:
                result = engine.search(plan)
                self.assertEqual((result.hits, result.count, result.order_applied), ([], 7, True))

    @sdk_profile("1")
    def test_direct_semantic_order_uses_one_bounded_candidate_projection(self):
        idx, rows = ordered_fixture()
        rows[0]["title"] = "apple pear"

        def respond(csl, params):
            self.assertIn("sort by score desc, id asc | take 5 | extend rank = row_number()", csl)
            self.assertNotIn("nulls first", csl)
            self.assertIn("fvs_ranked | where rank > 0 and rank <= 5", csl)
            docs = {r["id"]: r for r in rows}
            return [[dict(docs[i], score=1.0, rank=n, _present=True) for n, i in enumerate("abcde", 1)],
                    [{"_ambiguous": 0}]]

        conn = FakeKusto(respond)
        c = SearchClient("memory://", "docs", None, index_definition=idx, fabric_engine=EventhouseEngine(conn),
                         max_window=5, reranker=overlap_reranker)
        p = c.search("apple", query_type="semantic", semantic_query="pear", order_by="priority desc",
                     select=["id"], top=3, fabric_page_size=1)
        self.assertEqual([r["id"] for r in p], ["d", "e", "c"])
        self.assertNotIn("priority", p._plan.select)
        self.assertEqual(len(conn.queries), 1)

    def make(self, state=True, rows=None, fail_first=False, obo=None):
        idx = make_index()
        calls = {"n": 0}

        def handler(csl, params):
            if "VecState" in csl:
                return [[state_row(json.dumps(_state()))]] if state else [[]]
            if "sample" in csl and "avg_len" in csl:
                return [[{"avg_len": 12.0}]]
            if csl.startswith("print t = now()"):
                return [[{"t": "2026-12-20T06:00:00.0000000Z"}]]
            if "page_ids" in csl:
                calls["n"] += 1
                if fail_first and calls["n"] == 1:
                    raise HttpResponseError("Failed to resolve table 'Docs_VecIndex_v3'", status_code=400)
                return [rows or [], [{"_ambiguous": 0, "_total": len(rows or [])}]]
            if "where tostring(id) in (" in csl:   # page fetch
                ids = [x.strip().strip('"') for x in csl.split(" in (")[1].split(")")[0].split(",")]
                return [[{"id": i, "title": "t" + i, "content": "c", "category": "news", "year": 2024} for i in ids],
                        [{"_ambiguous": 0}]]
            return None
        conn = FakeKusto(handler)
        conn.registry.append({"kind": "index", "name": "docs", "definition": idx.to_json(), "etag": "e1", "deleted": False})
        cred = StaticTokenCredential("app-token")
        client = SearchClient("https://x.kusto.fabric.microsoft.com", "docs", cred, database="db",
                              fabric_engine=EventhouseEngine(conn), on_behalf_of=obo, page_size=10)
        client._rt.engine.conn.cred = TokenCache(cred)
        return client, conn

    @staticmethod
    def rows(n=25):
        return [{"id": f"d{i}", "score": 1 - i / 100, "rank": i + 1, "title": f"t{i}" if i < 10 else None,
                 "content": "c" if i < 10 else None, "category": "news" if i < 10 else None,
                 "year": 2024 if i < 10 else None, "_present": i < 10} for i in range(n)]

    def test_ivf_query_shape_parameters_and_parsing(self):
        client, conn = self.make(rows=self.rows())
        paged = client.search(None, vector_queries=[VectorizedQuery(vector=[0.1] * DIM, k_nearest_neighbors=25)],
                              top=25, include_total_count=True)
        pages = [list(p) for p in paged.by_page()]
        self.assertEqual([len(p) for p in pages], [10, 10, 5])
        self.assertEqual(paged.get_count(), 25)
        csl, params = [q for q in conn.queries if "page_ids" in q[0]][0]
        self.assertTrue(csl.startswith("declare query_parameters(fvs_q_v0:dynamic);"))
        self.assertTrue(params["fvs_q_v0"].startswith("dynamic(["))
        self.assertNotIn("0.1,0.1", csl)                             # the vector is a parameter, not query text
        for frag in ("docs_VecCentroids_v3", "docs_VecIndex_v3", "fvs_rev_at > datetime(",
                     "let fvs_alive", "rank = row_number()", "_total"):
            self.assertIn(frag, csl)
        self.assertIn("let fvs_v0_np = 32;", csl)   # nprobe 16 x accurate (HNSW ef_search 500)
        candidate = next(line for line in csl.splitlines() if line.startswith("let fvs_v0_ivf"))
        self.assertNotIn("cluster_key", candidate)
        self.assertLess(candidate.index("where cluster_id in"), candidate.index("on id, revision"))
        self.assertLess(candidate.index("on id, revision"), candidate.rindex("where cluster_id in"))
        fetches = [q for q in conn.queries if "print _ambiguous" in q[0] and "page_ids" not in q[0]]
        self.assertEqual(len(fetches), 2)                            # pages 2 and 3: one small lookup each
        self.assertEqual(pages[1][0]["title"], "td10")

    def test_prefilter_hybrid_and_escaping(self):
        client, conn = self.make(rows=self.rows(5))
        list(client.search("alpha bravo", vector_queries=[VectorizedQuery(vector=[0.2] * DIM, k_nearest_neighbors=50)],
                           filter="category eq 'it''s' and year ge 2024", top=5))
        csl = [q for q in conn.queries if "page_ids" in q[0]][0][0]
        for frag in ("fvs_v0_allowed = fvs_source | where", "fvs_v0_exact = fvs_v0_n <= 20000", "fvs_kw_idf", "fvs_kw_m",
                     'title has "alpha"', "lookup kind=leftouter fvs_kw_idf",
                     "summarize score = sum(c) by id", "60.0 + r"):
            self.assertIn(frag, csl)
        self.assertIn('"it\'s"', csl)                              # escaped literal, not injected text

    def test_restricted_bm25_aggregate_budget_precedes_render(self):
        from dataclasses import replace
        from unittest.mock import patch
        from fabric_vecsearch.preview.documents._analysis import Synonyms
        from fabric_vecsearch.preview.documents._kql import build_search
        from fabric_vecsearch.preview.documents._odata import parse
        from fabric_vecsearch.preview.documents._plan_builder import build_plan

        idx = make_index()
        idx.field("title").synonym_map_names = ["expansion"]
        security = parse("category eq 'visible'")
        small = build_plan(idx, "laptop", search_fields=["title"], synonym_maps={
            "expansion": Synonyms.parse("laptop => notebook, portable")})
        csl, _ = build_search(replace(small, security=security), {}, {})
        self.assertIn('fvs_kw_stats = fvs_source | where (category == "visible")', csl)
        self.assertIn('title has "portable"', csl)
        expanded = build_plan(idx, "laptop", search_fields=["title"], synonym_maps={
            "expansion": Synonyms.parse("laptop => " + ", ".join(f"term{i}" for i in range(33)))})
        expanded.extra_text = [replace(expanded.text, name="rewrite")]
        repeated = build_plan(idx, " ".join(["laptop"] * 300), search_fields=["title"])
        with patch.object(type(small.text.query), "kql", side_effect=AssertionError("premature render")):
            for plan in (expanded, repeated):
                with self.subTest(plan=plan.text.source_text[:10]), self.assertRaisesRegex(ValueError, "expanded"):
                    build_search(replace(plan, security=security), {}, {})

    def test_restricted_filter_only_budget_and_acl(self):
        from unittest.mock import patch
        from fabric_vecsearch.preview.documents._odata import Principals
        from fabric_vecsearch.preview.documents._plan_builder import build_plan
        from fabric_vecsearch.preview.documents._query import TextQuery

        idx, conn = make_index(), FakeKusto()
        engine = EventhouseEngine(conn)
        good = build_plan(idx, filter="search.ismatch('laptop','title')")
        good.security = Principals(("userIds",), ("fixture-reader",))
        engine.search(good)
        csl = conn.queries.pop()[0]
        self.assertIn('title has "laptop"', csl)
        self.assertIn("set_intersect(todynamic(userIds)", csl)
        self.assertIn('let fvs_docs = fvs_source | where (array_length(set_intersect', csl)
        self.assertNotIn("_idf", csl)

        for words in ([f"term{i}" for i in range(65)], [f"-term{i}" for i in range(65)], ["laptop"] * 300):
            plan = build_plan(idx, filter=f"search.ismatchscoring('{' '.join(words)}','title')")
            plan.security = good.security
            with self.subTest(terms=len(set(words))), \
                    patch.object(TextQuery, "kql", side_effect=AssertionError("premature render")), \
                    self.assertRaisesRegex(ValueError, "expanded text"):
                engine.search(plan)
            self.assertFalse(conn.queries)

    def test_restricted_text_budget_is_shared_by_filters_and_scoring_legs(self):
        from dataclasses import replace
        from unittest.mock import patch
        from fabric_vecsearch.preview.documents._analysis import Synonyms
        from fabric_vecsearch.preview.documents._kql import build_search
        from fabric_vecsearch.preview.documents._plan_builder import build_plan
        from fabric_vecsearch.preview.documents._odata import Principals
        from fabric_vecsearch.preview.documents._query import TextQuery

        idx, conn = make_index(), FakeKusto()
        idx.field("title").synonym_map_names = ["expansion"]
        synonyms = {"expansion": Synonyms.parse("portable => " + ", ".join(f"alt{i}" for i in range(20)))}
        main = "search.ismatch('portable','title')"
        own = "not search.ismatchscoring('portable','title')"
        vector = VectorizedQuery(vector=[0.1] * DIM, filter_override=own)
        scoring = " ".join(f"term{i}" for i in range(13))
        plan = build_plan(idx, scoring, search_fields=["title"], filter=main, vector_queries=[vector])
        plan.security = Principals(("userIds",), ("fixture-reader",))
        plan.extra_text = [replace(plan.text, name="rewrite")]
        engine = EventhouseEngine(conn)
        with patch.object(TextQuery, "kql", side_effect=AssertionError("premature render")):
            with self.assertRaisesRegex(ValueError, "expanded text"):
                engine.search(plan, synonym_maps=synonyms)
            with self.assertRaisesRegex(ValueError, "expanded text"):
                build_search(plan, {}, {}, synonym_maps=synonyms)
        self.assertFalse(conn.queries, "no state, statistics or search reads after budget refusal")

        plan.extra_text.clear()  # now under the aggregate limit
        engine.search(plan, synonym_maps=synonyms)
        csl = conn.queries[-1][0]
        self.assertIn('title has "alt19"', csl)
        for prefix in ("let fvs_v0", "let fvs_kw_stats", "let fvs_alive"):
            self.assertTrue(any("set_intersect" in line for line in csl.splitlines() if line.startswith(prefix)))
        self.assertFalse(any("summarize avg_len" in query for query, _ in conn.queries))

    def test_restricted_budget_precedes_vectorization_and_checks_generated_legs(self):
        from dataclasses import replace
        from unittest.mock import Mock, patch
        from fabric_vecsearch.preview.documents._odata import Principals
        from fabric_vecsearch.preview.documents._plan_builder import build_plan
        from fabric_vecsearch.preview.documents._search_client import _ReadPolicy

        client, conn = self.make()
        idx, runtime = make_index(), client._rt
        policy = _ReadPolicy(security=Principals(("userIds",), ("fixture-reader",)), protected=True)
        req = VectorizableTextQuery(text="laptop")
        too_many = " ".join(f"term{i}" for i in range(65))
        oversized = build_plan(idx, filter=f"search.ismatch('{too_many}','title')", vector_queries=[req])
        oversized.rewrites = 1
        initial = build_plan(idx, " ".join(f"term{i}" for i in range(33)), search_fields=["title"],
                             vector_queries=[req])
        initial.rewrites = 1

        def rewrite(plan, *args):
            plan.extra_text.append(replace(plan.text, name="rewrite"))

        with patch.object(runtime, "_rewrite", side_effect=rewrite) as rewritten, \
                patch.object(runtime.vectorizer, "embed", new_callable=Mock) as embed:
            with self.assertRaisesRegex(ValueError, "expanded text"):
                runtime.run(oversized, policy, None)
            rewritten.assert_not_called()
            with self.assertRaisesRegex(ValueError, "expanded text"):
                runtime.run(initial, policy, None)
            rewritten.assert_called_once()
            embed.assert_not_called()
        self.assertFalse(conn.queries)

    def test_no_index_yet_uses_exact(self):
        client, conn = self.make(state=False, rows=self.rows(3))
        list(client.search(None, vector_queries=[VectorizedQuery(vector=[0.3] * DIM, k_nearest_neighbors=3)], top=3))
        csl = [q for q in conn.queries if "page_ids" in q[0]][0][0]
        self.assertNotIn("Centroids", csl)
        self.assertIn("series_cosine_similarity(fvs_q_v0, todynamic(contentVector))", csl)

    def test_missing_state_is_not_cached_and_nonabsence_propagates(self):
        client, conn = self.make(state=False, rows=self.rows(3))
        search = lambda: list(client.search(vector_queries=[VectorizedQuery(vector=[0.3] * DIM)]))
        search()
        old = conn.handler
        conn.handler = lambda csl, params: [[state_row()]] if "VecState" in csl else old(csl, params)
        search()
        self.assertIn("docs_VecIndex_v3", conn.queries[-1][0])
        engine = client._rt.engine
        conn.handler = lambda *a: (_ for _ in ()).throw(HttpResponseError(
            "temporarily unavailable", status_code=503, request_id="upstream"))
        with self.assertRaises(HttpResponseError) as error:
            engine.state(client._index(), "contentVector", refresh=True)
        self.assertEqual((error.exception.status_code, error.exception.request_id), (503, "upstream"))

    def test_stale_version_retries_once(self):
        client, conn = self.make(rows=self.rows(3), fail_first=True)
        res = list(client.search(None, vector_queries=[VectorizedQuery(vector=[0.3] * DIM)], top=3))
        self.assertEqual(len(res), 3)
        self.assertEqual(len([q for q in conn.queries if "page_ids" in q[0]]), 2)

    def test_replacements_fail_before_write_and_explicit_append_normalises(self):
        client, conn = self.make()
        doc = {"id": "a", "title": "x", "contentVector": [2.0] + [0.0] * (DIM - 1)}
        for method in (client.upload_documents, client.merge_documents, client.merge_or_upload_documents):
            with self.assertRaises(NotImplementedError):
                method([doc])
        self.assertEqual((conn.ingested, conn.cmds), ([], []))
        client.upload_documents([doc], fabric_assume_new=True)
        table, recs, mapping = conn.ingested[0]
        self.assertEqual((table, mapping), ("docs", "FvsJsonMapping"))
        self.assertEqual(recs[0]["contentVector"][0], 1.0)
        client.delete_documents([{"id": "a"}])
        self.assertTrue(any(c.startswith(".delete table docs records") for c in conn.cmds))
        self.assertFalse(any("docs_VecIndex_v3 records" in c for c in conn.cmds))

    def test_obo_runs_query_as_user(self):
        obo = OnBehalfOf("tenant", "api-app", credential_factory=lambda assertion: StaticTokenCredential("obo:" + assertion))
        client, conn = self.make(rows=self.rows(3), obo=obo)
        list(client.search(None, vector_queries=[VectorizedQuery(vector=[0.3] * DIM)], top=3,
                           query_source_authorization="Bearer user-1"))
        self.assertIn("obo:user-1", conn.creds)
        before = len(conn.creds)
        with self.assertRaises(ClientAuthenticationError):
            client.search(None, vector_queries=[VectorizedQuery(vector=[0.3] * DIM)], top=3)
        self.assertEqual(len(conn.creds), before)


class TestHttpAndCredentials(unittest.TestCase):
    def test_retries_and_error_mapping(self):
        seq = [Response(429, {"retry-after": "0"}, b""), Response(200, {}, b'{"ok":1}')]
        p = HttpPipeline(transport=lambda *a: seq.pop(0), backoff=0)
        self.assertEqual(p.send("GET", "https://x/y").json(), {"ok": 1})
        self.assertEqual(p.stats["retries"], 1)
        p = HttpPipeline(transport=lambda *a: Response(404, {}, b'{"error":{"code":"NotFound","message":"nope"}}'))
        with self.assertRaises(ResourceNotFoundError):
            p.send("GET", "https://x/y")
        p = HttpPipeline(transport=lambda *a: Response(401, {}, b""))
        with self.assertRaises(ClientAuthenticationError):
            p.send("GET", "https://x/y")

    def test_token_cache_refresh_and_obo_lru(self):
        calls = []

        class Cred:
            def get_token(self, *scopes, **kw):
                calls.append(scopes[0])
                return AccessToken(f"t{len(calls)}", int(time.time()) + (100 if len(calls) == 1 else 3600))
        tc = TokenCache(Cred())
        self.assertEqual(tc.token("s"), "t1")
        self.assertEqual(tc.token("s"), "t2")      # first token expires within the 5-minute margin: refreshed
        self.assertEqual(tc.token("s"), "t2")
        made = []
        obo = OnBehalfOf("t", "c", max_users=2, credential_factory=lambda a: made.append(a) or StaticTokenCredential(a))
        a1 = obo.credential_for("Bearer u1")
        self.assertIs(obo.credential_for("u1"), a1)
        obo.credential_for("u2"); obo.credential_for("u3")
        obo.credential_for("u1")
        self.assertEqual(made, ["u1", "u2", "u3", "u1"])


def wsgi_transport(app):
    def send(method, url, headers, body):
        u = urlsplit(url)
        env = {"REQUEST_METHOD": method, "PATH_INFO": unquote(u.path), "QUERY_STRING": u.query,
               "CONTENT_LENGTH": str(len(body or b"")), "wsgi.input": io.BytesIO(body or b"")}
        env.update({"HTTP_" + k.upper().replace("-", "_"): v for k, v in headers.items()})
        response = {}

        def start(status, hdrs):
            response.update(status=int(status.split()[0]), headers={k.lower(): v for k, v in hdrs})

        data = b"".join(app(env, start))
        return Response(response["status"], response["headers"], data)
    return send


class TestEndpointMode(unittest.TestCase):
    def test_client_and_app_profiles_are_independent(self):
        from fabric_vecsearch.preview.documents.server import SearchApp

        idx, rows = ordered_fixture()
        engine = LocalEngine(idx, rows)
        opts = dict(isolated_trusted=True, allow_anonymous=True)
        with sdk_profile("1"):
            enabled = SearchApp({"docs": engine}, **opts)
        with sdk_profile():
            disabled = SearchApp({"docs": engine}, **opts)
            send = Mock(side_effect=wsgi_transport(enabled))
            with SearchClient("https://search.example.com", "docs", None, transport=send) as client:
                with self.assertRaises(PreviewFeatureNotAvailable):
                    client.search("title:apple", query_type="full")
                send.assert_not_called()
        with sdk_profile("1"):
            with SearchClient("https://search.example.com", "docs", None,
                              transport=wsgi_transport(disabled)) as client:
                with self.assertRaises(HttpResponseError) as denied:
                    list(client.search("title:apple", query_type="full"))
                self.assertEqual((denied.exception.status_code, denied.exception.error_code),
                                 (501, "FeatureNotAvailable"))
            client = SearchClient("https://search.example.com", "docs", None, transport=wsgi_transport(enabled))
        with sdk_profile(), client:
            self.assertTrue(list(client.search("title:apple", query_type="full")))

    def test_server_no_request_override_and_authorization_precedes_denial(self):
        from fabric_vecsearch.preview.documents.server import SearchApp, VerifiedPrincipal

        idx, rows = ordered_fixture()
        engine = LocalEngine(idx, rows)
        kb = Mock()
        authz = Mock(return_value=False)
        with sdk_profile():
            app = SearchApp({"docs": engine}, knowledge_bases={"kb": kb}, index_tables={"docs": idx.table},
                            resolve_principal=lambda _: VerifiedPrincipal("tenant", "reader"), authorize_resource=authz)
        send = wsgi_transport(app)
        searches = {"search": "title:apple", "queryType": "full", PREVIEW_ENV: "1"}
        base = "https://search.example.com"
        routes = [("/indexes/docs/docs/search", searches), ("/knowledgebases/kb/retrieve", {}),
                  ("/knowledgebases/kb/mcp", {"jsonrpc": "2.0", "method": "tools/list", "id": 1})]
        before = engine.counter.copy()
        with sdk_profile("1"):
            for route, args in routes:
                body = json.dumps(args).encode()
                authz.return_value = False
                self.assertEqual(send("POST", base + route, {}, body).status, 403)
                authz.return_value = True
                denied = send("POST", base + route, {"x-fabric-vecsearch-enable-preview": "1"}, body)
                self.assertEqual(denied.status, 501)
            bad_sort = send("POST", base + routes[0][0], {},
                            json.dumps(dict(searches, orderby="missing desc")).encode())
            self.assertEqual(bad_sort.json()["error"]["message"], "invalid order_by")
        self.assertEqual(engine.counter, before)
        kb.retrieve.assert_not_called()

    def test_profile_checks_both_forms_of_hosted_continuation(self):
        for tail in ({"@search.nextPageParameters": {"queryType": "full"}},
                     {"@odata.nextLink": "?cursor=next&queryType=full"}):
            with self.subTest(tail=tail), sdk_profile():
                send = Mock(return_value=Response(200, {}, json.dumps({"value": [{"id": "a"}], **tail}).encode()))
                with SearchClient("https://search.example.com", "docs", None, transport=send, page_size=1) as client:
                    pages = client.search("apple", top=2).by_page()
                    self.assertEqual(list(next(pages)), [{"id": "a"}])
                    with self.assertRaisesRegex(PreviewFeatureNotAvailable, "query_type=full"):
                        next(pages)
                send.assert_called_once()

    def test_hosted_filter_preserves_service_syntax_and_classifies_full_text_calls(self):
        from urllib.parse import urlencode

        opaque = "startswith(title, 'search.ismatch(''apple'',''title'',''full'')')"
        simple = "startswith(title, 'ap') and SEARCH.ISMATCH(concat('ap','ple'),'title','simple')"
        full = "startswith(title, 'ap') and not SEARCH.ISMATCHSCORING (concat('a, b','c'), 'title', 'FULL')"
        inconclusive = "search.ismatch('apple','title',@mode)"
        ok = Response(200, {}, b'{"value":[{"id":"a"}]}')
        for expr in (opaque, simple):
            with self.subTest(expr=expr), sdk_profile():
                send = Mock(return_value=ok)
                idx = make_index()  # Pinned metadata must not apply direct grammar to hosted suggestions.
                with SearchClient("https://search.example.com", "docs", None, transport=send, index_definition=idx) as client:
                    self.assertTrue(list(client.search("*", filter=expr)))
                    self.assertTrue(client.suggest("ap", "sg", filter=expr))
                    # Autocomplete response shape is independent of its filter.
                    send.return_value = Response(200, {}, b'{"value":[]}')
                    self.assertEqual(client.autocomplete("ap", "sg", filter=expr), [])
                    self.assertEqual(list(client.search("*", vector_queries=[
                        VectorizedQuery(vector=[1.0] * DIM, filter_override=expr)])), [])
                bodies = [json.loads(c.args[3]) for c in send.call_args_list]
                self.assertEqual([b["filter"] for b in bodies[:3]], [expr] * 3)
                self.assertEqual(bodies[-1]["vectorQueries"][0]["filterOverride"], expr)
        with sdk_profile():
            send = Mock(return_value=ok)
            with SearchClient("https://search.example.com", "docs", None, transport=send) as client:
                for f in (lambda: client.search("*", filter=full), lambda: client.suggest("ap", "sg", filter=full),
                          lambda: client.autocomplete("ap", "sg", filter=full),
                          lambda: client.search("*", vector_queries=[
                              VectorizedQuery(vector=[1.0] * DIM, filter_override=full)])):
                    with self.assertRaisesRegex(PreviewFeatureNotAvailable, "query_type=full"):
                        f()
                with self.assertRaisesRegex(ValueError, "literal"):
                    client.search("*", filter=inconclusive)
            send.assert_not_called()

        for expr, expected in ((opaque, ["a", "b"]), (full, ["a"])):
            for tail in ({"@search.nextPageParameters": {"filter": expr}},
                         {"@odata.nextLink": "?" + urlencode({"cursor": "next", "$filter": expr})}):
                with self.subTest(tail=tail), sdk_profile():
                    first = Response(200, {}, json.dumps({"value": [{"id": "a"}], **tail}).encode())
                    send = Mock(side_effect=[first, Response(200, {}, b'{"value":[{"id":"b"}]}')])
                    with SearchClient("https://search.example.com", "docs", None, transport=send, page_size=1) as client:
                        pages = client.search("*", top=2).by_page()
                        self.assertEqual([r["id"] for r in next(pages)], expected[:1])
                        if len(expected) == 2:
                            self.assertEqual([r["id"] for r in next(pages)], expected[1:])
                        else:
                            with self.assertRaisesRegex(PreviewFeatureNotAvailable, "query_type=full"):
                                next(pages)
                    self.assertEqual(send.call_count, len(expected))

        from fabric_vecsearch.preview.documents.server import SearchApp
        engine = LocalEngine(make_index(), [])
        with sdk_profile():
            app = SearchApp({"docs": engine}, isolated_trusted=True, allow_anonymous=True)
        endpoint = "https://search.example.com/indexes/docs/docs/search"
        call = wsgi_transport(app)
        for expr, expected_status in ((opaque, 400), ("search.ismatch('apple','title','full')", 501)):
            self.assertEqual(call("POST", endpoint, {}, json.dumps({"filter": expr}).encode()).status,
                             expected_status)

    def test_same_ordered_query_has_consistent_endpoint_pages(self):
        from fabric_vecsearch.preview.documents.server import SearchApp

        idx, rows = ordered_fixture()
        send = wsgi_transport(SearchApp({"docs": LocalEngine(idx, rows)}, isolated_trusted=True,
                                        allow_anonymous=True, max_window=5))
        calls = []

        def record(method, url, headers, body):
            calls.append(json.loads(body))
            return send(method, url, headers, body)

        v = [1, 0] + [0] * (DIM - 2)
        opts = dict(filter="category eq 'visible'", order_by="priority desc, id asc", select=["id"],
                    include_total_count=True, facets=["category"], top=3, skip=1)
        with SearchClient("https://search.example.com", "docs", None, transport=record, page_size=2) as client:
            for text, vectors in (("*", []), ("apple", []), ("apple", [VectorizedQuery(vector=v)])):
                calls.clear()
                p = client.search(text, vector_queries=vectors, **opts)
                self.assertEqual([[r["id"] for r in page] for page in p.by_page()], [["e", "b"], ["c"]])
                self.assertEqual(p.get_count(), 5)
                self.assertEqual(p.get_facets()["category"], [{"value": "visible", "count": 5}])
                self.assertEqual([(c["skip"], c["top"]) for c in calls], [(1, 2), (3, 1)])
                self.assertEqual({c["orderby"] for c in calls}, {"priority desc, id asc"})

    @classmethod
    def setUpClass(cls):
        from fabric_vecsearch.preview.documents.server import SearchApp

        docs, cls.centers = make_docs()
        cls.engine = LocalEngine(make_index(), docs[:1500])
        app = SearchApp({"docs": cls.engine}, vectorizer=hashing_vectorizer, reranker=overlap_reranker,
                        isolated_trusted=True,
                        authorize=lambda env: env.get("HTTP_API_KEY") == "secret",
                        authorize_write=lambda env: env.get("HTTP_API_KEY") == "secret")
        cls.transport = staticmethod(wsgi_transport(app))
        cls.client = SearchClient("https://search.example.com", "docs", AzureKeyCredential("secret"), page_size=10,
                                  transport=cls.transport)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_search_paging_reruns_each_request(self):
        self.engine.counter.update(search=0)
        paged = self.client.search("alpha", vector_queries=[VectorizedQuery(vector=hashing_vectorizer("alpha"),
                                                                           k_nearest_neighbors=50)],
                                   top=25, include_total_count=True, select=["id", "title"])
        pages = [list(p) for p in paged.by_page()]
        self.assertEqual([len(p) for p in pages], [10, 10, 5])
        self.assertEqual(self.engine.counter["search"], 3)
        self.assertEqual(set(pages[0][0]), {"id", "title", "@search.score"})
        self.assertIsNotNone(paged.get_count())

    def test_short_service_page_and_cursor_resumption_preserve_auth_and_remaining_top(self):
        calls = []

        def transport(method, url, headers, body):
            req = json.loads(body) if body else None
            calls.append((method, url, headers.get("x-ms-query-source-authorization"), req))
            if "cursor=2" in url:
                response = {"value": [{"id": "c"}, {"id": "d"}, {"id": "over-returned"}]}
            elif "cursor=1" in url:
                response = {"value": [{"id": "b"}], "@odata.nextLink": "?cursor=2"}
            else:
                response = {"value": [{"id": "a"}],
                            "@odata.nextLink": "?cursor=1", "@search.nextPageParameters": {"top": 100, "skip": 16}}
            return Response(200, {}, json.dumps(response).encode())

        with SearchClient("https://search.example.com", "docs", None, transport=transport, page_size=4) as client:
            query = dict(top=4, skip=15, query_source_authorization="caller")
            pager = client.search("alpha", **query)
            self.assertEqual(list(next(pager.by_page())), [{"id": "a"}])
            token = pager.continuation_token
            resumed = client.search("alpha", **query)
            self.assertEqual([r["id"] for p in resumed.by_page(token) for r in p], ["b", "c", "d"])
            with self.assertRaises(ValueError):
                list(client.search("different", **query).by_page(token))
        self.assertEqual([c[2] for c in calls], ["caller"] * 3)
        self.assertEqual((calls[1][0], calls[1][3]["top"], calls[1][3]["skip"]), ("POST", 3, 16))
        self.assertEqual(calls[2][0], "GET")

    def test_documents_and_auth(self):
        self.assertEqual(self.client.get_document("d1", selected_fields=["title"])["title"], self.engine.docs["d1"]["title"])
        n = self.client.get_document_count()
        self.client.upload_documents([{"id": "e1", "title": "endpoint doc", "contentVector": [1.0] * DIM}])
        self.assertEqual(self.client.get_document_count(), n + 1)
        bad = SearchClient("https://search.example.com", "docs", AzureKeyCredential("wrong"), transport=self.transport)
        with self.assertRaises(ClientAuthenticationError):
            bad.get_document_count()
        paged = self.client.search("alpha", facets=["category,count:2"], top=3)
        list(paged)
        self.assertLessEqual(len(paged.get_facets()["category"]), 2)
        with self.assertRaises(HttpResponseError) as cm:
            list(self.client.search("alpha", facets=["content"]))     # not facetable
        self.assertEqual(cm.exception.status_code, 400)


class TestKnowledgeBase(unittest.TestCase):
    def test_default_retrieval_and_streaming_reject_before_registry_reads(self):
        from fabric_vecsearch.preview.documents.knowledgebases import (
            KnowledgeBaseRetrievalClient, KnowledgeBaseRetrievalRequest)

        conn = FakeKusto()
        llm = Mock()
        with sdk_profile():
            kb = KnowledgeBaseRetrievalClient("memory://", "kb", None, fabric_connection=conn, fabric_llm=llm)
        req = KnowledgeBaseRetrievalRequest()
        with sdk_profile("1"), kb:
            for call, name in ((kb.retrieve, "knowledge_base_retrieval"), (kb.retrieve_stream,
                                                                           "knowledge_base_streaming")):
                with self.assertRaisesRegex(PreviewFeatureNotAvailable, name):
                    call(req)
        self.assertEqual(conn.queries, [])
        llm.assert_not_called()

    @sdk_profile("1")
    def test_minimal_retrieve_and_tier3_stubs(self):
        from fabric_vecsearch.preview.documents.knowledgebases import (KnowledgeBaseRetrievalClient, KnowledgeBase,
                                                                       KnowledgeBaseMessage, KnowledgeBaseMessageTextContent,
                                                                       KnowledgeBaseRetrievalRequest, KnowledgeSourceReference,
                                                                       SearchIndexKnowledgeSource,
                                                                       SearchIndexKnowledgeSourceParameters,
                                                                       SearchIndexFieldReference)
        docs, _ = make_docs()
        engine = LocalEngine(make_index(), docs[:1000])
        conn = FakeKusto()
        conn.registry.append({"kind": "index", "name": "docs", "definition": make_index().to_json(), "etag": "e", "deleted": False})
        ic = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=conn)
        ic.create_or_update_knowledge_source(SearchIndexKnowledgeSource(
            name="ks1", search_index_parameters=SearchIndexKnowledgeSourceParameters(
                search_index_name="docs", source_data_fields=[SearchIndexFieldReference(name="id"),
                                                              SearchIndexFieldReference(name="title")])))
        ic.create_or_update_knowledge_base(KnowledgeBase(name="kb", knowledge_sources=[KnowledgeSourceReference(name="ks1")]))
        factory = lambda name: SearchClient("memory://", name, None, fabric_engine=engine, vectorizer=hashing_vectorizer,
                                            reranker=overlap_reranker)
        kb = KnowledgeBaseRetrievalClient("https://x.kusto.fabric.microsoft.com", "kb", None, fabric_connection=conn,
                                          fabric_search_client_factory=factory)
        req = KnowledgeBaseRetrievalRequest(messages=[KnowledgeBaseMessage(
            role="user", content=[KnowledgeBaseMessageTextContent(text="alpha bravo")])])
        out = kb.retrieve(req)
        self.assertTrue(out.references)
        self.assertIsNotNone(out.references[0].reranker_score)
        payload = json.loads(out.response[0].content[0].text)
        self.assertEqual(set(payload[0]), {"ref_id", "id", "title"})
        with self.assertRaises(ValueError):                      # medium effort needs a chat model
            kb.retrieve(KnowledgeBaseRetrievalRequest(messages=req.messages, retrieval_reasoning_effort="medium"))
        kb.close()


class TestIndexClient(unittest.TestCase):
    def test_unsafe_remains_unsupported_in_both_profiles(self):
        from fabric_vecsearch.preview.documents.knowledgebases import KnowledgeBase

        for value in (None, "1"):
            with self.subTest(value=value), sdk_profile(value):
                conn = FakeKusto()
                with SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=conn) as ic:
                    for call in (
                        lambda: ic.create_or_update_knowledge_base(KnowledgeBase(name="kb", knowledge_sources=[]),
                                                                  match_condition="IfNotModified"),
                        lambda: ic.fabric_rotate_data_key("docs"),
                        lambda: ic.fabric_rotate_data_key("docs", reencrypt=False, retire_old_keys=True),
                        lambda: ic.delete_index("docs", fabric_drop_table=True),
                    ):
                        with self.assertRaises(PreviewFeatureNotAvailable) as denied:
                            call()
                        self.assertNotIn(PREVIEW_ENV, str(denied.exception))
                self.assertEqual((conn.cmds, conn.queries), ([], []))
                eng = EventhouseEngine(conn)
                with SearchClient("memory://", "docs", None, fabric_engine=eng) as direct:
                    for write in (direct.upload_documents, direct.merge_documents, direct.merge_or_upload_documents):
                        with self.assertRaises(PreviewFeatureNotAvailable) as denied:
                            write([{"id": "example"}])
                        self.assertNotIn(PREVIEW_ENV, str(denied.exception))
                self.assertEqual((conn.cmds, conn.queries, conn.ingested), ([], [], []))

    def test_fabric_job_workflow_stays_supported_by_default(self):
        from fabric_vecsearch.preview.documents.indexes import SearchIndexerClient
        from fabric_vecsearch.preview.documents.indexes.models import SearchIndexer

        conn = FakeKusto()
        send = Mock(side_effect=[Response(202, {"location": "/instances/job"}, b""),
                                 Response(200, {}, b'{"id":"job","status":"Completed"}'),
                                 Response(202, {"location": "/instances/full"}, b"")])
        conn.http = HttpPipeline(transport=send)
        with sdk_profile(), SearchIndexerClient("memory://", StaticTokenCredential("fixture"),
                                               fabric_connection=conn) as client:
            client.create_or_update_indexer(SearchIndexer(
                name="job", target_index_name="docs", fabric_workspace_id="workspace", fabric_item_id="item"))
            self.assertEqual(client.run_indexer("job"), "job")
            self.assertEqual(client.get_indexer_status("job").last_result.status, "success")
            self.assertEqual(client.reset_indexer("job"), "full")
        self.assertEqual([c.args[0] for c in send.call_args_list], ["POST", "GET", "POST"])
        self.assertEqual(json.loads(send.call_args.args[3])["executionData"]["parameters"]["mode"]["value"], "full")

    def test_admin_conditions_and_registry_failure_are_not_ignored(self):
        conn = FakeKusto()
        ic = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=conn)
        with self.assertRaises(NotImplementedError):
            ic.create_or_update_index(make_index(), match_condition="IfNotModified")
        self.assertEqual((conn.cmds, conn.queries), ([], []))
        error = ClientAuthenticationError("denied", status_code=403, request_id="upstream")
        from unittest.mock import Mock
        conn.query = Mock(side_effect=error)
        with self.assertRaises(ClientAuthenticationError) as caught:
            list(ic.list_indexes())
        self.assertIs(caught.exception, error)

    def test_create_get_list_delete(self):
        conn = FakeKusto(lambda csl, p: (_ for _ in ()).throw(HttpResponseError("Failed to resolve table 'docs'", status_code=400))
                         if "getschema" in csl else None)
        ic = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=conn)
        idx = ic.create_index(make_index())
        self.assertTrue(idx.e_tag)
        self.assertTrue(any(c.startswith(".create-merge table docs (") for c in conn.cmds))
        self.assertEqual(ic.get_index("docs").to_json()["fields"], make_index().to_json()["fields"])
        self.assertEqual(list(ic.list_index_names()), ["docs"])
        from fabric_vecsearch.preview.documents import ResourceExistsError
        with self.assertRaises(ResourceExistsError):
            ic.create_index(make_index())
        toks = ic.analyze_text("docs", AnalyzeTextOptions(text="The Quick fox", analyzer_name="standard.lucene")).tokens
        self.assertEqual([t.token for t in toks], ["the", "quick", "fox"])     # standard.lucene keeps stop words
        toks = ic.analyze_text("docs", AnalyzeTextOptions(text="The runners were running", analyzer_name="en.lucene")).tokens
        self.assertEqual([t.token for t in toks], ["runner", "run"])
        ic.delete_index("docs")
        self.assertEqual(list(ic.list_index_names()), [])
        self.assertFalse(any(c.startswith(".drop table") for c in conn.cmds))
        from fabric_vecsearch.preview.documents.indexes.models import SynonymMap
        ic.create_synonym_map(SynonymMap(name="syn", synonyms=["usa, united states", "colour => color"]))
        self.assertEqual(ic.get_synonym_map_names(), ["syn"])


class TestAsync(unittest.TestCase):
    def test_profile_is_snapshotted_for_async_children_and_paging(self):
        from fabric_vecsearch.preview.documents.aio import SearchIndexClient as AsyncSearchIndexClient

        async def main():
            idx, rows = ordered_fixture()
            engine = LocalEngine(idx, rows)
            with sdk_profile():
                off = AsyncSearchIndexClient("memory://", None, fabric_connection=FakeKusto(), fabric_engine=engine)
            with sdk_profile("1"):
                async with off, off.get_search_client("docs") as child:
                    with self.assertRaises(PreviewFeatureNotAvailable):
                        await child.search("title:apple", query_type="full")
                on = AsyncSearchIndexClient("memory://", None, fabric_connection=FakeKusto(), fabric_engine=engine)
                async with on:
                    with sdk_profile():
                        async with on.get_search_client("docs") as child:
                            pager = await child.search("title:apple", query_type="full", top=3, fabric_page_size=1)
                            self.assertEqual(len([row async for row in pager]), 3)
        asyncio.run(main())

    def test_async_endpoint_facets_answers_and_close(self):
        from fabric_vecsearch.preview.documents.aio import SearchClient as AsyncSearchClient

        def transport(*args):
            return Response(200, {}, b'{"value":[{"id":"a","@search.rerankerScore":2.0}],'
                                     b'"@search.facets":{"category":[{"count":1,"value":"news"}]},'
                                     b'"@search.answers":[{"key":"a","text":"answer","score":1}]}')

        async def main():
            with sdk_profile("1"):
                client = AsyncSearchClient("https://search.example.com", "docs", None, transport=transport)
            async with client:
                pager = await client.search("question", query_type="semantic", query_answer="extractive")
                self.assertEqual((await pager.get_facets())["category"][0]["value"], "news")
                self.assertEqual((await pager.get_answers())[0].key, "a")
                self.assertEqual([row["@search.reranker_score"] async for row in pager], [2.0])
            self.assertTrue(client._sync._rt.http._closed)

        asyncio.run(main())

    def test_async_search(self):
        from fabric_vecsearch.preview.documents.aio import SearchClient as AsyncSearchClient
        docs, centers = make_docs()
        eng = LocalEngine(make_index(), docs[:800])

        async def main():
            async with AsyncSearchClient("memory://", "docs", None, fabric_engine=eng, page_size=5) as c:
                r = await c.search(None, vector_queries=[VectorizedQuery(vector=centers[1], k_nearest_neighbors=12)],
                                   top=12, include_total_count=True)
                items = [x async for x in r]
                return items, await r.get_count(), await c.get_document_count()
        items, count, n = asyncio.run(main())
        self.assertEqual((len(items), count, n), (12, 12, 800))


class TestFeatureMatrixDocs(unittest.TestCase):
    def test_sdk_ingestion_is_unavailable_on_non_local_backends(self):
        from fabric_vecsearch.preview.documents import SDK_FEATURE_AVAILABILITY_BY_BACKEND

        for backend, status in (("local", "opt-in"), ("eventhouse", "unavailable"), ("hosted", "unavailable")):
            for feature in ("sdk_indexer_pipeline", "data_sources", "skillsets"):
                self.assertEqual(SDK_FEATURE_AVAILABILITY_BY_BACKEND[backend][feature], status)

    def test_every_feature_is_documented(self):
        from fabric_vecsearch.preview.documents._stubs import NOT_SUPPORTED

        path = os.path.join(HERE, "..", "docs", "12-sdk-feature-matrix.md")
        with open(path, encoding="utf-8") as doc:
            text = doc.read()
        for feat in (*PREVIEW_FEATURE_TIERS, *NOT_SUPPORTED):
            self.assertIn(f"`{feat}`", text, feat)


if __name__ == "__main__":
    unittest.main(verbosity=1)
