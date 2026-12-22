"""Tests for the tier 2, 3 and 4 features of the client SDK.

Run from experiments/search-preview:  python3 tests/test_sdk_tiers.py
Network is never used: Azure OpenAI, Graph, AI Vision, OneLake and Key Vault calls go through
fake transports or the fabric_* override hooks.
"""
import base64
import io
import json
import math
import os
import random
import sys
import unittest
import warnings
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if os.environ.get("FVS_TEST_INSTALLED") != "1":
    sys.path.insert(0, os.path.join(HERE, "..", "python"))
    sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore", category=UserWarning)

from test_sdk import DIM, FakeKusto, cos, hashing_vectorizer, make_docs, make_index, overlap_reranker, sdk_profile  # noqa: E402
from fabric_vecsearch.preview.documents import (ClientAuthenticationError, HttpResponseError, ResourceNotFoundError,  # noqa: E402
                                                SearchClient)
from fabric_vecsearch.preview.documents._engine import EventhouseEngine, LocalEngine, prepare_document  # noqa: E402
from fabric_vecsearch.preview.documents._http import Response  # noqa: E402
from fabric_vecsearch.preview.documents.credentials import OnBehalfOf, StaticTokenCredential  # noqa: E402
from fabric_vecsearch.preview.documents.indexes import SearchIndexClient, SearchIndexerClient  # noqa: E402
from fabric_vecsearch.preview.documents.indexes._index_client import create_commands, validate_index  # noqa: E402
from fabric_vecsearch.preview.documents.indexes._indexer import Reader, run_indexer  # noqa: E402
from fabric_vecsearch.preview.documents.indexes.models import *  # noqa: E402,F401,F403
from fabric_vecsearch.preview.documents.models import (  # noqa: E402
    HybridSearch, IndexingResult, VectorizableImageBinaryQuery, VectorizableImageUrlQuery,
    VectorizableTextQuery, VectorizedQuery)

GUID = "00000000-0000-0000-0000-0000000000{:02d}"
WORDS_TEXT = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"


def hotel_index(**kw):
    fields = [
        SimpleField(name="id", type="Edm.String", key=True, filterable=True),
        SearchableField(name="name", analyzer_name="en.lucene"),
        SearchableField(name="description", analyzer_name="en.lucene", synonym_map_names=kw.pop("syn", None)),
        SimpleField(name="category", type="Edm.String", filterable=True, facetable=True),
        SimpleField(name="tags", type="Collection(Edm.String)", filterable=True, facetable=True),
        SimpleField(name="rating", type="Edm.Double", filterable=True, sortable=True, facetable=True),
        SimpleField(name="renovated", type="Edm.DateTimeOffset", filterable=True, facetable=True, sortable=True),
        SimpleField(name="location", type="Edm.GeographyPoint", filterable=True),
        ComplexField(name="address", fields=[SearchableField(name="city", filterable=True, facetable=True),
                                             SimpleField(name="country", type="Edm.String", filterable=True)]),
        ComplexField(name="rooms", collection=True, fields=[
            SimpleField(name="type", type="Edm.String", filterable=True, facetable=True),
            SimpleField(name="rate", type="Edm.Double", filterable=True),
            SimpleField(name="smoking", type="Edm.Boolean", filterable=True),
            SearchableField(name="notes")]),
        SearchField(name="vec", type="Collection(Edm.Single)", vector_search_dimensions=DIM,
                    vector_search_profile_name=kw.pop("profile", "p1"), searchable=True),
    ] + kw.pop("extra_fields", [])
    vs = VectorSearch(
        profiles=[VectorSearchProfile(name="p1", algorithm_configuration_name="h"),
                  VectorSearchProfile(name="psq", algorithm_configuration_name="h", compression_name="sq"),
                  VectorSearchProfile(name="pbq", algorithm_configuration_name="h", compression_name="bq"),
                  VectorSearchProfile(name="pbqt", algorithm_configuration_name="h", compression_name="bqt"),
                  VectorSearchProfile(name="pdisc", algorithm_configuration_name="h", compression_name="disc"),
                  VectorSearchProfile(name="pimg", algorithm_configuration_name="h", vectorizer_name="vision")],
        algorithms=[HnswAlgorithmConfiguration(name="h")],
        compressions=[ScalarQuantizationCompression(compression_name="sq", rescoring_options=RescoringOptions(default_oversampling=4)),
                      BinaryQuantizationCompression(compression_name="bq", rescoring_options=RescoringOptions(default_oversampling=10)),
                      BinaryQuantizationCompression(compression_name="bqt", truncation_dimension=16,
                                                    rescoring_options=RescoringOptions(default_oversampling=10)),
                      ScalarQuantizationCompression(compression_name="disc", rescoring_options=RescoringOptions(
                          enable_rescoring=False, rescore_storage_method="discardOriginals"))],
        vectorizers=[AIServicesVisionVectorizer(vectorizer_name="vision", ai_services_vision_parameters=AIServicesVisionParameters(
            resource_uri="https://vision.cognitiveservices.azure.com"))])
    sem = SemanticSearch(configurations=[SemanticConfiguration(
        name="sem", prioritized_fields=SemanticPrioritizedFields(title_field=SemanticField(field_name="name"),
                                                                 content_fields=[SemanticField(field_name="description")]))])
    return SearchIndex(name=kw.pop("name", "hotels"), fields=fields, vector_search=vs, semantic_search=sem, **kw)


CITIES = [("Madrid", "Spain", (-3.70, 40.42)), ("Paris", "France", (2.35, 48.86)), ("Seattle", "USA", (-122.33, 47.61))]


def hotel_docs(n=120, seed=3):
    rnd = random.Random(seed)
    docs = []
    for i in range(n):
        city, country, (lon, lat) = CITIES[i % 3]
        desc = [
            "Quiet boutique hotel with free wifi and a rooftop pool.",
            "Family resort near the beach. Kids club and running track on site.",
            "Business hotel in the united states downtown with a gym; guests run every morning.",
            "Historic inn with colour murals and a spa. Breakfast included.",
        ][i % 4]
        docs.append({
            "id": f"h{i}", "name": f"{['Grand', 'Budget', 'Royal', 'Cozy'][i % 4]} {city} Hotel {i}",
            "description": desc, "category": ["Luxury", "Budget", "Resort", "Boutique"][i % 4],
            "tags": [["wifi", "pool"], ["beach", "kids"], ["gym", "wifi"], ["spa"]][i % 4],
            "rating": 1 + (i % 5), "renovated": f"20{10 + i % 15:02d}-0{1 + i % 9}-15T00:00:00Z",
            "location": {"type": "Point", "coordinates": [lon + rnd.uniform(-0.05, 0.05), lat + rnd.uniform(-0.05, 0.05)]},
            "address": {"city": city, "country": country},
            "rooms": [{"type": "Suite" if i % 2 else "Standard", "rate": 80 + (i % 7) * 30, "smoking": i % 5 == 0,
                       "notes": "sea view balcony" if i % 6 == 0 else "garden view"},
                      {"type": "Double", "rate": 60 + (i % 3) * 10, "smoking": False, "notes": "quiet courtyard"}],
            "vec": [rnd.gauss(0, 1) for _ in range(DIM)],
        })
    return docs


def local(index=None, docs=None, **kw):
    index = index or hotel_index()
    eng = LocalEngine(index, docs if docs is not None else hotel_docs(), **{k: kw.pop(k) for k in list(kw)
                                                                          if k in ("synonym_maps", "labels", "key_wrapper")})
    return SearchClient("memory://", index.name, None, fabric_engine=eng, vectorizer=hashing_vectorizer,
                        reranker=overlap_reranker, page_size=10, **kw), eng


# ============================================================================ tier 2
class TestFacetsHighlightsScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client, cls.eng = local()

    def test_value_interval_range_and_collection_facets(self):
        r = self.client.search("hotel", facets=["category,count:2,sort:-count", "rating,interval:2",
                                                "tags", "renovated,interval:year", "address/city"],
                               include_total_count=True, top=5)
        list(r)
        f = r.get_facets()
        self.assertEqual(len(f["category"]), 2)
        self.assertEqual(sum(x["count"] for x in f["rating"]), r.get_count())
        self.assertEqual([x["value"] for x in f["rating"]], [0.0, 2.0, 4.0])
        rng = [x for x in r.get_facets()["rating"]]
        self.assertTrue(rng)
        self.assertEqual({x["value"] for x in f["tags"]}, {"wifi", "pool", "beach", "kids", "gym", "spa"})
        self.assertEqual({x["value"] for x in f["address/city"]}, {"Madrid", "Paris", "Seattle"})
        self.assertTrue(all(x["value"].endswith("-01-01T00:00:00Z") for x in f["renovated"]))
        # range buckets: <2, 2..4, >=4
        r2 = self.client.search(None, facets=["rating,values:2|4"], top=1)
        list(r2)
        b = r2.get_facets()["rating"]
        self.assertEqual([("from" in x, "to" in x) for x in b], [(False, True), (True, True), (True, False)])
        self.assertEqual(sum(x["count"] for x in b), len(self.eng.docs))

    def test_facets_on_vector_search_count_the_window(self):
        r = self.client.search(None, vector_queries=[VectorizedQuery(vector=[0.1] * DIM, k_nearest_neighbors=20)],
                               facets=["category"], top=20)
        list(r)
        self.assertEqual(sum(x["count"] for x in r.get_facets()["category"]), 20)

    def test_highlights(self):
        res = list(self.client.search("wifi pool", highlight_fields="description", highlight_pre_tag="<b>",
                                      highlight_post_tag="</b>", top=3))
        hl = res[0]["@search.highlights"]["description"][0]
        self.assertIn("<b>wifi</b>", hl)
        stem = list(self.client.search("runs", search_fields=["description"], highlight_fields="description", top=1))
        self.assertIn("<em>running</em>", stem[0]["@search.highlights"]["description"][0])   # en.lucene stemming

    @sdk_profile("1")
    def test_scoring_profile_functions_and_text_weights(self):
        idx = hotel_index(scoring_profiles=[
            ScoringProfile(name="fresh", functions=[FreshnessScoringFunction(
                field_name="renovated", boost=10, parameters=FreshnessScoringParameters(boosting_duration="P3650D"))]),
            ScoringProfile(name="rated", functions=[MagnitudeScoringFunction(
                field_name="rating", boost=20, parameters=MagnitudeScoringParameters(boosting_range_start=1,
                                                                                   boosting_range_end=5))]),
            ScoringProfile(name="tagged", functions=[TagScoringFunction(field_name="tags", boost=50,
                                                                        parameters=TagScoringParameters(tags_parameter="mytags"))]),
            ScoringProfile(name="near", functions=[DistanceScoringFunction(
                field_name="location", boost=50, parameters=DistanceScoringParameters(
                    reference_point_parameter="here", boosting_distance=50))]),
            ScoringProfile(name="nameweight", text_weights=TextWeights(weights={"name": 5.0}))])
        validate_index(idx)
        c, _ = local(idx)
        base = list(c.search("hotel", top=10, select="id,rating"))
        top = list(c.search("hotel", scoring_profile="rated", top=10, select="id,rating"))
        self.assertGreater(sum(r["rating"] for r in top), sum(r["rating"] for r in base))
        top = list(c.search("hotel", scoring_profile="tagged", scoring_parameters=["mytags-spa"], top=5, select="id,tags"))
        self.assertTrue(all("spa" in r["tags"] for r in top))
        top = list(c.search("hotel", scoring_profile="near", scoring_parameters=["here--3.7,40.42"], top=5,
                            select="id,address"))
        self.assertTrue(all(r["address"]["city"] == "Madrid" for r in top))
        top = list(c.search("hotel", scoring_profile="fresh", top=3, select="id,renovated"))
        self.assertTrue(top[0]["renovated"] >= "2020")
        with self.assertRaises(ValueError):
            list(c.search("hotel", scoring_profile="missing"))
        with self.assertRaises(ValueError):
            MagnitudeScoringFunction(field_name="rating", boost=1.0, parameters=MagnitudeScoringParameters(
                boosting_range_start=0, boosting_range_end=1))


class TestQuerySyntaxAnalyzersSynonyms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = hotel_index(syn=["s1"])
        synonyms = [SynonymMap(name="s1", synonyms=["usa, united states, america", "color => colour", "jacuzzi => spa"])]
        cls.client, cls.eng = local(cls.index, synonym_maps=synonyms)
        with sdk_profile("1"):
            cls.preview_client, _ = local(cls.index, synonym_maps=synonyms)

    def ids(self, q, **kw):
        c = self.preview_client if kw.get("query_type") == "full" else self.client
        return {r["id"] for r in c.search(q, top=200, select="id", **kw)}

    def test_full_lucene_syntax(self):
        boutique = {d["id"] for d in self.eng.docs.values() if "boutique" in d["description"].lower()}
        self.assertEqual(self.ids("description:boutique", query_type="full"), boutique)
        self.assertEqual(self.ids("description:boutiqe~1", query_type="full"), boutique)       # fuzzy
        self.assertEqual(self.ids("description:bout*", query_type="full"), boutique)           # prefix
        # regex and wildcard terms are not analyzed (as in AI Search): use them on standard-analyzed fields
        madrid = {d["id"] for d in self.eng.docs.values() if d["address"]["city"] == "Madrid"}
        self.assertEqual(self.ids("address/city:/mad.id/", query_type="full"), madrid)         # regex
        self.assertEqual(self.ids("address/city:m?dr*", query_type="full"), madrid)            # wildcard
        self.assertEqual(self.ids('description:"rooftop pool"', query_type="full"), boutique)  # phrase
        self.assertEqual(self.ids('description:"boutique pool"~6', query_type="full"), boutique)
        both = self.ids("description:hotel AND NOT description:pool", query_type="full")
        self.assertTrue(both and all("pool" not in self.eng.docs[i]["description"] for i in both))
        self.assertEqual(self.ids("address/city:madrid", query_type="full"), madrid)
        boosted = list(self.preview_client.search("spa^5 OR wifi", query_type="full", top=5, select="id,description"))
        self.assertIn("spa", boosted[0]["description"])

    def test_simple_syntax_operators(self):
        self.assertTrue(self.ids("wifi +pool"))
        self.assertTrue(all("pool" in self.eng.docs[i]["description"] for i in self.ids("wifi +pool")))
        self.assertTrue(all("pool" not in self.eng.docs[i]["description"] for i in self.ids("wifi -pool")))
        self.assertTrue(self.ids("bou*"))

    def test_stemming_and_synonyms(self):
        self.assertEqual(self.ids("runs", search_fields=["description"]), self.ids("running", search_fields=["description"]))
        us = self.ids("usa", search_fields=["description"])
        self.assertTrue(us and all("united states" in self.eng.docs[i]["description"] for i in us))
        self.assertEqual(self.ids("color", search_fields=["description"]), self.ids("colour", search_fields=["description"]))
        self.assertTrue(self.ids("jacuzzi", search_fields=["description"]))

    def test_complex_fields_filters_search_and_select(self):
        r = list(self.client.search(None, filter="address/city eq 'Paris' and rooms/any(r: r/type eq 'Suite' and r/rate lt 200)",
                                    select="id,address/city,rooms/type", top=200))
        self.assertTrue(r)
        for x in r:
            d = self.eng.docs[x["id"]]
            self.assertEqual(d["address"]["city"], "Paris")
            self.assertTrue(any(rm["type"] == "Suite" and rm["rate"] < 200 for rm in d["rooms"]))
            self.assertEqual(set(x["address"]), {"city"})
            self.assertEqual(set(x["rooms"][0]), {"type"})
        none_smoking = self.ids(None, filter="rooms/all(r: not r/smoking)")
        self.assertTrue(all(not any(rm["smoking"] for rm in self.eng.docs[i]["rooms"]) for i in none_smoking))
        self.assertTrue(self.ids(None, filter="tags/any(t: t eq 'spa')"))
        near = self.ids(None, filter="geo.distance(location, geography'POINT(-3.70 40.42)') le 20")
        self.assertTrue(near and all(self.eng.docs[i]["address"]["city"] == "Madrid" for i in near))
        poly = "geography'POLYGON((-4 40, -3 40, -3 41, -4 41, -4 40))'"
        self.assertEqual(self.ids(None, filter=f"geo.intersects(location, {poly})"), near | self.ids(
            None, filter=f"geo.intersects(location, {poly})"))
        sea = self.ids("sea view", search_fields=["rooms/notes"], search_mode="all")
        self.assertTrue(sea and all(any("sea" in rm["notes"] for rm in self.eng.docs[i]["rooms"]) for i in sea))
        self.assertTrue(self.ids(None, filter="search.ismatch('boutique', 'description')"))

    def test_hidden_columns_and_commands(self):
        doc = prepare_document(self.index, hotel_docs(1)[0])
        self.assertIn("fvs_t_description", doc)
        self.assertIn("fvs_t_address__city", doc)
        self.assertIn("fvs_t_rooms__notes", doc)
        cmds = create_commands(self.index, table_exists=False)
        self.assertIn("address:dynamic", cmds[0])
        self.assertIn("fvs_t_description:string", cmds[0])
        self.assertIn("fvs_t_description", [c for c in cmds if "ingestion json mapping" in c][0])
        with self.assertRaises(ValueError):
            prepare_document(self.index, dict(hotel_docs(1)[0], address={"town": "x"}))

    def test_suggest_and_autocomplete(self):
        idx = hotel_index(suggesters=[SearchSuggester(name="sg", source_fields=["name", "description"])])
        c, _ = local(idx)
        s = c.suggest("bouti", "sg", select=["id", "category"], top=3, highlight_pre_tag="<b>", highlight_post_tag="</b>")
        self.assertTrue(s and all("<b>" in x["@search.text"] for x in s))
        self.assertTrue(all(set(x) == {"@search.text", "id", "category"} for x in s))
        self.assertTrue(c.suggest("boutqi", "sg", use_fuzzy_matching=True))
        a = c.autocomplete("bou", "sg")
        self.assertEqual(a[0]["text"], "boutique")
        two = c.autocomplete("rooftop p", "sg", mode="twoTerms")
        self.assertTrue(any(x["text"] == "pool" or x["text"].startswith("pool") for x in two))
        ctx = c.autocomplete("rooftop p", "sg", mode="oneTermWithContext")
        self.assertEqual(ctx[0]["text"], "rooftop pool")


class TestCompressionAndPerQueryFilters(unittest.TestCase):
    def test_compressed_exhaustive_scores_originals_and_discard_rejects(self):
        q = [1., 0.] + [0.] * (DIM - 2)
        docs = [{"id": "near", "vec": [1., .1] + q[2:], "category": "allowed"},
                {"id": "far", "vec": [1., .9] + q[2:], "category": "blocked"}]
        c, _ = local(hotel_index(profile="pbq"), docs)
        exact = VectorizedQuery(vector=q, exhaustive=True, k_nearest_neighbors=2)
        hits = list(c.search(vector_queries=[exact], filter="category eq 'allowed'"))
        self.assertEqual([r["id"] for r in hits], ["near"])
        self.assertAlmostEqual(hits[0]["@search.score"], 1 / math.sqrt(1.01))
        with self.assertRaisesRegex(ValueError, "requires preFilter"):
            c.search(vector_queries=[VectorizedQuery(vector=q)], filter="category eq 'allowed'",
                     vector_filter_mode="strictPostFilter")
        c, _ = local(hotel_index(profile="pdisc"), docs)
        with self.assertRaisesRegex(ValueError, "retained original"):
            c.search(vector_queries=[exact])

    def recall(self, profile, **vq):
        docs = hotel_docs(400)
        c, eng = local(hotel_index(profile=profile), docs)
        rnd = random.Random(5)
        rec = []
        for _ in range(8):
            q = [rnd.gauss(0, 1) for _ in range(DIM)]
            got = {r["id"] for r in c.search(None, vector_queries=[VectorizedQuery(vector=q, k_nearest_neighbors=10, **vq)],
                                             top=10, select="id")}
            exact = {d["id"] for d in sorted(docs, key=lambda d: -cos(q, d["vec"]))[:10]}
            rec.append(len(got & exact) / 10)
        return sum(rec) / len(rec), eng

    def test_scalar_binary_truncation_rescoring(self):
        sq, eng = self.recall("psq")
        self.assertGreaterEqual(sq, 0.95)
        d = next(iter(eng.docs.values()))
        self.assertTrue(all(isinstance(x, int) and -127 <= x <= 127 for x in d["fvs_q_vec"]))
        bq, eng = self.recall("pbq", oversampling=30)     # 1 bit x 32 dims is coarse: oversample more
        self.assertGreaterEqual(bq, 0.9)
        self.assertEqual(len(next(iter(eng.docs.values()))["fvs_q_vec"]), math.ceil(DIM / 64))
        bqt, _ = self.recall("pbqt", oversampling=20)
        self.assertGreaterEqual(bqt, 0.8)
        disc, eng = self.recall("pdisc")
        self.assertIsNone(next(iter(eng.docs.values()))["vec"])         # originals discarded
        self.assertGreaterEqual(disc, 0.6)
        with self.assertRaises(ValueError):                              # oversampling needs compression
            self.recall("p1", oversampling=2)

    def test_compressed_kql(self):
        idx = hotel_index(profile="pbq")
        conn = FakeKusto(lambda csl, p: [[{"avg_len": 5.0}]] if "avg_len" in csl else None)
        conn.registry.append({"kind": "index", "name": "hotels", "definition": idx.to_json(), "etag": "e", "deleted": False})
        c = SearchClient("https://x.kusto.fabric.microsoft.com", "hotels", None, database="db", fabric_engine=EventhouseEngine(conn))
        list(c.search(None, vector_queries=[VectorizedQuery(vector=[0.5] * DIM, k_nearest_neighbors=5)], top=5))
        csl = [q for q in conn.queries if "fvs_ranked" in q[0]][-1][0]
        self.assertIn("bitset_count_ones(binary_xor(tolong(fvs_q_vec[0])", csl)
        self.assertIn("sort by score desc, id asc | take 50", csl)       # k=5 x oversampling 10
        self.assertIn("series_cosine_similarity(fvs_q_v0, todynamic(vec))", csl)   # rescoring

    def test_filter_override_per_vector_query(self):
        c, eng = local()
        q = [0.2] * DIM
        res = list(c.search(None, vector_queries=[
            VectorizedQuery(vector=q, k_nearest_neighbors=10, filter_override="category eq 'Luxury'")],
            filter="category eq 'Budget'", top=10, select="id,category"))
        self.assertTrue(res and all(r["category"] == "Luxury" for r in res))


# ============================================================================ indexer
def _docx(text):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("word/document.xml", '<w:document xmlns:w="x"><w:body><w:p><w:r><w:t>' + text +
                   "</w:t></w:r></w:p></w:body></w:document>")
    return b.getvalue()


class TestIndexerPipeline(unittest.TestCase):
    def setUp(self):
        profile = sdk_profile("1")
        profile.__enter__()
        self.addCleanup(profile.__exit__, None, None, None)
        self.conn = FakeKusto()
        chunk_index = SearchIndex(name="chunks", fields=[
            SimpleField(name="cid", type="Edm.String", key=True, filterable=True),
            SimpleField(name="parent", type="Edm.String", filterable=True),
            SearchableField(name="text"), SimpleField(name="title", type="Edm.String"),
            SearchField(name="v", type="Collection(Edm.Single)", vector_search_dimensions=DIM,
                        vector_search_profile_name="p")],
            vector_search=VectorSearch(profiles=[VectorSearchProfile(name="p", algorithm_configuration_name="h")],
                                       algorithms=[HnswAlgorithmConfiguration(name="h")]))
        self.engine = LocalEngine(chunk_index, [])
        self.client = SearchClient("memory://", "chunks", None, fabric_engine=self.engine)
        self.embeds = []

        def embedder(texts, skill):
            self.embeds += texts
            return [hashing_vectorizer(t) for t in texts]
        self.ixc = SearchIndexerClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=self.conn,
                                       fabric_search_client_factory=lambda name: self.client, fabric_embedder=embedder)
        self.skillset = SearchIndexerSkillset(name="ss", skills=[
            SplitSkill(inputs=[InputFieldMappingEntry(name="text", source="/document/body")],
                       outputs=[OutputFieldMappingEntry(name="textItems", target_name="pages")],
                       maximum_page_length=60, page_overlap_length=10),
            AzureOpenAIEmbeddingSkill(context="/document/pages/*", resource_url="https://x.openai.azure.com",
                                      deployment_name="emb", inputs=[InputFieldMappingEntry(name="text", source="/document/pages/*")],
                                      outputs=[OutputFieldMappingEntry(name="embedding", target_name="vec")])],
            index_projection=SearchIndexerIndexProjection(selectors=[SearchIndexerIndexProjectionSelector(
                target_index_name="chunks", parent_key_field_name="parent", source_context="/document/pages/*",
                mappings=[InputFieldMappingEntry(name="text", source="/document/pages/*"),
                          InputFieldMappingEntry(name="v", source="/document/pages/*/vec"),
                          InputFieldMappingEntry(name="title", source="/document/title")])]))

    def _run_inline(self, rows, state, *, skillset=None, batch_size=100, max_failed=0, **options):
        ds = SearchIndexerDataSourceConnection(
            name="ds", type="fabricInline", fabric_records=rows,
            data_change_detection_policy=HighWaterMarkChangeDetectionPolicy(high_water_mark_column_name="seq"))
        ix = SearchIndexer(name="ix", target_index_name="chunks", data_source_name="ds",
                           parameters={"max_failed_items": max_failed})
        embedder = options.pop("embedder", lambda texts, skill: [hashing_vectorizer(t) for t in texts])
        return run_indexer(ix, ds, skillset, lambda _: self.engine.index, lambda _: self.client,
                           state, options.pop("http", None), options.pop("cred", None), embedder=embedder,
                           batch_size=batch_size, **options)

    def test_projection_cleanup_cannot_delete_later_parent_write_reusing_child_key(self):
        from copy import deepcopy

        sk = deepcopy(self.skillset)
        sk.index_projection.parameters.projection_mode = "includeIndexingParentDocuments"
        later_key = "p_pages_1"
        rows = [{"cid": "p", "seq": 10, "body": "short replacement"},
                {"cid": later_key, "seq": 11, "text": "later parent"}]
        for read_batch, write_batch in ((10, 100), (1, 100), (1, 2)):
            with self.subTest(read_batch=read_batch, write_batch=write_batch):
                self.client.upload_documents([{"cid": later_key, "parent": "p", "text": "old child"}])
                state = {"tracking": 9}
                result = self._run_inline(rows, state, skillset=sk, rows_per_batch=read_batch, batch_size=write_batch)
                self.assertEqual((result["status"], state["tracking"]), ("success", 11))
                self.assertEqual(self.engine.docs.get(later_key, {}).get("text"), "later parent")

    def test_unconfirmed_projection_cleanup_stops_later_conflicting_parent_until_replay(self):
        from copy import deepcopy
        sk = deepcopy(self.skillset)
        sk.index_projection.parameters.projection_mode = "includeIndexingParentDocuments"
        self.client.upload_documents([{"cid": "p_pages_1", "parent": "p", "text": "old child"}])
        rows = [{"cid": "p", "seq": 10, "body": "short replacement"},
                {"cid": "p_pages_1", "seq": 11, "text": "later parent"}]
        delete = self.client.delete_documents
        self.client.delete_documents = lambda _: []  # no acknowledgement and no effect
        state = {"tracking": 9}
        result = self._run_inline(rows, state, skillset=sk, rows_per_batch=1)
        self.assertEqual((result["status"], state["tracking"], self.engine.docs["p_pages_1"]["text"]),
                         ("transientFailure", 9, "old child"))
        self.client.delete_documents = delete
        result = self._run_inline(rows, state, skillset=sk, rows_per_batch=1)
        self.assertEqual((result["status"], state["tracking"], self.engine.docs["p_pages_1"]["text"]),
                         ("success", 11, "later parent"))

    def test_invalid_cached_or_fresh_cosine_embedding_can_recover_without_reset(self):
        from fabric_vecsearch.preview.documents.indexes._embed_cache import MemoryEmbeddingCache, fingerprint

        rows = [{"cid": "p", "seq": 10, "body": "replacement"}]
        old = {"cid": "old-child", "parent": "p", "text": "keep"}
        self.client.upload_documents([old])
        cache = MemoryEmbeddingCache()
        fp = fingerprint(self.skillset.skills[1], "replacement")
        state = {"tracking": 9}
        result = self._run_inline(rows, state, skillset=self.skillset, cache=cache, embedder=lambda *_: [[0.] * DIM])
        self.assertEqual((result["status"], state["tracking"], set(self.engine.docs), cache.get_many([fp])),
                         ("transientFailure", 9, {"old-child"}, {}))

        # Simulate an entry written by an older runner before it knew the destination metric.
        cache.put_many({fp: [0.] * DIM})
        calls = []

        def recovered(texts, _):
            calls.extend(texts)
            return [[1.] * DIM for _ in texts]

        write = self.client.index_documents
        self.client.index_documents = lambda _: []
        result = self._run_inline(rows, state, skillset=self.skillset, cache=cache, embedder=recovered)
        self.assertEqual((result["status"], state["tracking"], set(self.engine.docs), cache.get_many([fp])),
                         ("transientFailure", 9, {"old-child"}, {fp: [0.] * DIM}))
        self.client.index_documents = write
        result = self._run_inline(rows, state, skillset=self.skillset, cache=cache, embedder=recovered)
        self.assertEqual((result["status"], state["tracking"], calls, cache.get_many([fp])),
                         ("success", 10, ["replacement", "replacement"], {fp: [1.] * DIM}))
        self.assertNotIn("old-child", self.engine.docs)

    def test_stale_width_cache_hit_does_not_fail_fresh_chunk_with_unset_dimensions(self):
        from fabric_vecsearch.preview.documents.indexes._embed_cache import MemoryEmbeddingCache
        self.assertIsNone(self.skillset.skills[1].dimensions)
        body = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima " * 2
        cache = MemoryEmbeddingCache()
        state = {"tracking": 9}
        result = self._run_inline([{"cid": "p", "seq": 10, "body": body}], state, skillset=self.skillset, cache=cache)
        self.assertEqual(result["status"], "success")
        fps = sorted(cache.data)
        self.assertGreaterEqual(len(fps), 2)
        # One page keeps an entry from an older, narrower deployment; the next page has no entry.
        cache.data = {fps[0]: [1.] * (DIM - 1)}
        calls = []

        def embedder(texts, _):
            calls.append(len(texts))
            return [hashing_vectorizer(t) for t in texts]

        rows = [{"cid": "q", "seq": 11, "body": "unrelated"}, {"cid": "p", "seq": 12, "body": body}]
        result = self._run_inline(rows, state, skillset=self.skillset, cache=cache, embedder=embedder)
        self.assertEqual((result["status"], state["tracking"]), ("success", 12))
        self.assertTrue(all(len(v) == DIM for v in cache.data.values()))
        self.assertTrue(all(len(d["v"]) == DIM for k, d in self.engine.docs.items() if k.startswith("p_")))
        self.assertLessEqual(len(calls), 4)

        # A provider that keeps returning mixed widths is a real failure: bounded calls, no checkpoint,
        # no document mutation and no cache publication.
        cache.data = {fps[0]: [1.] * (DIM - 1)}
        saved, calls = dict(self.engine.docs), []

        def broken(texts, _):
            calls.append(len(texts))
            return [[1.] * (DIM + i) for i in range(len(texts))]

        result = self._run_inline([{"cid": "p", "seq": 13, "body": body}], state, skillset=self.skillset,
                                  cache=cache, embedder=broken)
        self.assertEqual((result["status"], state["tracking"], self.engine.docs, cache.data),
                         ("transientFailure", 12, saved, {fps[0]: [1.] * (DIM - 1)}))
        self.assertLessEqual(len(calls), 3)

    def _custom_vector_skillset(self):
        from copy import deepcopy
        sk = deepcopy(self.skillset)
        self.assertIsNone(sk.skills[1].dimensions)
        sk.skills.append(WebApiSkill(uri="https://skills.example.com/check", context="/document/pages/*",
                                     inputs=[InputFieldMappingEntry(name="vector", source="/document/pages/*/vec")],
                                     outputs=[OutputFieldMappingEntry(name="vector", target_name="checked")]))
        sk.index_projection.selectors[0].mappings[1].source = "/document/pages/*/checked"
        return sk

    def test_stale_cache_entry_never_reaches_custom_skill_input(self):
        from fabric_vecsearch.preview.documents._http import HttpPipeline
        from fabric_vecsearch.preview.documents.indexes._embed_cache import MemoryEmbeddingCache, fingerprint

        sk = self._custom_vector_skillset()
        self.client.upload_documents([{"cid": "old-child", "parent": "p", "text": "old"}])
        cache = MemoryEmbeddingCache()
        fp = fingerprint(sk.skills[1], "replacement")
        cache.put_many({fp: [1.] * (DIM - 1)})  # an entry from an older, narrower deployment
        reads, sent, embedded = [], [], []
        get_many = cache.get_many
        cache.get_many = lambda hashes: reads.append(list(hashes)) or get_many(hashes)

        def custom(method, url, headers, body):
            values = json.loads(body)["values"]
            sent.append([len(v["data"]["vector"]) for v in values])
            # The custom skill accepts only the provider's current width; rejection is per record.
            return Response(200, {}, json.dumps({"values": [
                {"recordId": v["recordId"], "data": {"vector": v["data"]["vector"]}} if len(v["data"]["vector"]) == DIM
                else {"recordId": v["recordId"], "errors": [{"message": "wrong width"}]} for v in values]}).encode())

        def embedder(texts, _):
            embedded.extend(texts)
            return [hashing_vectorizer(t) for t in texts]

        state = {"tracking": 9}
        result = self._run_inline([{"cid": "p", "seq": 10, "body": "replacement"}], state, skillset=sk, cache=cache,
                                  embedder=embedder, http=HttpPipeline(transport=custom, retries=0),
                                  allowed_skill_destinations={"https://skills.example.com": None})
        self.assertEqual((result["status"], state["tracking"], result["fabric_embeddings_reused"]), ("success", 10, 0))
        self.assertEqual((reads, sent, embedded), ([], [[DIM]], ["replacement"]))
        self.assertEqual(set(self.engine.docs), {"p_pages_0"})
        self.assertEqual(len(self.engine.docs["p_pages_0"]["v"]), DIM)

    def test_custom_skill_anywhere_disables_cache_reads_and_cache_triggered_row_retries(self):
        from fabric_vecsearch.preview.documents._http import HttpPipeline
        from fabric_vecsearch.preview.documents.indexes._embed_cache import MemoryEmbeddingCache, fingerprint

        # The Web API skill runs before the embedding skill, so a cache-triggered no-cache retry would
        # restart the row and call it again.
        sk = self._custom_vector_skillset()
        sk.skills = [sk.skills[2], sk.skills[0], sk.skills[1]]
        sk.skills[0].inputs[0].source, sk.skills[0].context = "/document/body", "/document"
        sk.skills[0].outputs[0].target_name = "unused"
        sk.index_projection.selectors[0].mappings[1].source = "/document/pages/*/vec"
        self.client.upload_documents([{"cid": "old-child", "parent": "p", "text": "old"}])
        cache = MemoryEmbeddingCache()
        fp = fingerprint(sk.skills[2], "replacement")
        cache.put_many({fp: [1.] * (DIM - 1)})  # shape-valid, but fails destination validation
        reads, calls, embedded = [], [], []
        get_many = cache.get_many
        cache.get_many = lambda hashes: reads.append(list(hashes)) or get_many(hashes)

        def custom(*_):
            calls.append(1)
            return Response(200, {}, b'{"values":[{"recordId":"0","data":{"vector":[]}}]}')

        def embedder(texts, _):
            embedded.extend(texts)
            return [hashing_vectorizer(t) for t in texts]

        state = {"tracking": 9}
        result = self._run_inline([{"cid": "p", "seq": 10, "body": "replacement"}], state, skillset=sk, cache=cache,
                                  embedder=embedder, http=HttpPipeline(transport=custom, retries=0),
                                  allowed_skill_destinations={"https://skills.example.com": None})
        self.assertEqual((len(calls), len(reads), embedded), (1, 0, ["replacement"]))
        self.assertEqual((result["status"], state["tracking"], result["fabric_embeddings_reused"]), ("success", 10, 0))
        self.assertEqual(len(self.engine.docs["p_pages_0"]["v"]), DIM)
        self.assertEqual(len(cache.data[fp]), DIM)  # validated fresh vectors are still published

        # A built-in-only skillset keeps reading and reusing the cache.
        embedded.clear()
        result = self._run_inline([{"cid": "p", "seq": 11, "body": "replacement"}], state, skillset=self.skillset,
                                  cache=cache, embedder=embedder)
        self.assertEqual((result["status"], result["fabric_embeddings_reused"], embedded), ("success", 1, []))
        self.assertEqual(len(reads), 1)

    def test_custom_skill_rejection_and_transport_errors_are_not_retried_without_cache(self):
        from fabric_vecsearch.preview.documents._http import HttpPipeline
        from fabric_vecsearch.preview.documents.indexes._embed_cache import MemoryEmbeddingCache, fingerprint

        sk = self._custom_vector_skillset()
        self.client.upload_documents([{"cid": "old-child", "parent": "p", "text": "old"}])
        saved = dict(self.engine.docs)
        record_error = json.dumps({"values": [{"recordId": "0", "errors": [{"message": "rejected"}]}]}).encode()
        cases = [("record", lambda: Response(200, {}, record_error), "HttpResponseError: web API skill returned"),
                 ("auth", lambda: Response(401, {}, b'{"error":{"code":"Denied","message":"no"}}'), "HTTP 401"),
                 ("throttle", lambda: Response(429, {}, b'{"error":{"code":"Busy","message":"slow"}}'), "HTTP 429"),
                 ("server", lambda: Response(503, {}, b'{"error":{"code":"Down","message":"down"}}'), "HTTP 503")]
        for name, response, diagnostic in cases:
            with self.subTest(name):
                cache = MemoryEmbeddingCache()
                fp = fingerprint(sk.skills[1], "replacement")
                cache.put_many({fp: [1.] * DIM})
                calls, embedded = [], []

                def transport(*_):
                    calls.append(1)
                    return response()

                state = {"tracking": 9}
                result = self._run_inline(
                    [{"cid": "p", "seq": 10, "body": "replacement"}], state, skillset=sk, cache=cache,
                    embedder=lambda texts, _: embedded.extend(texts) or [hashing_vectorizer(t) for t in texts],
                    http=HttpPipeline(transport=transport, retries=0),
                    allowed_skill_destinations={"https://skills.example.com": None})
                self.assertEqual((result["status"], state["tracking"], self.engine.docs, cache.data),
                                 ("transientFailure", 9, saved, {fp: [1.] * DIM}))
                # One batch call plus the existing one-row isolation call; no extra cache-bypass replay.
                self.assertEqual((len(calls), embedded), (2, ["replacement"] * 2))
                self.assertIn(diagnostic, " ".join(e["message"] for e in result["errors"]))

    def test_clean_run_cache_publication_is_byte_bounded_and_best_effort(self):
        import gzip
        from types import SimpleNamespace
        from unittest.mock import patch
        from fabric_vecsearch.preview.documents import _engine
        from fabric_vecsearch.preview.documents._kusto import KustoConnection
        from fabric_vecsearch.preview.documents.indexes._embed_cache import KustoEmbeddingCache
        from fabric_vecsearch.preview.documents.indexes import _indexer

        limit = 3000
        sent, fail_next = [], []

        def send(method, url, headers, body=None, **_):
            if fail_next:
                fail_next.pop()
                raise HttpResponseError("ingest rejected", status_code=503)
            raw = gzip.decompress(body)
            sent.append((len(body), len(raw), [json.loads(line) for line in raw.decode().split("\n")]))

        transport = SimpleNamespace(uri="https://x.kusto.fabric.microsoft.com", db="db",
                                    http=SimpleNamespace(send=send), _headers=lambda cred, extra=None: dict(extra or {}))
        conn = FakeKusto()
        conn.ingest_stream = lambda *a, **k: KustoConnection.ingest_stream(transport, *a, **k)
        cache = KustoEmbeddingCache(conn, "ix_embcache")
        cache.get_many = lambda hashes: {}
        rows = [{"cid": f"p{i}", "seq": 10 + i, "body": f"document number {i} " + WORDS_TEXT} for i in range(6)]
        with patch.object(_engine, "INGEST_MAX_BYTES", limit):
            state = {"tracking": 9}
            result = self._run_inline(rows, state, skillset=self.skillset, cache=cache)
            self.assertEqual((result["status"], state["tracking"]), ("success", 15))
            self.assertGreater(len(sent), 1)
            self.assertTrue(all(compressed <= limit and raw <= limit for compressed, raw, _ in sent))
            published = {r["h"] for _, _, recs in sent for r in recs}
            self.assertEqual(len(published), sum(len(recs) for _, _, recs in sent))
            self.assertGreaterEqual(len(published), 6)

            # One failed batch and one entry that cannot fit any request: the rest still publish.
            sent.clear()
            fail_next.append(True)
            entries = {f"{i:064x}": [0.123456789] * DIM for i in range(12)}
            entries["f" * 64] = [0.123456789] * 400
            warnings = []
            _indexer._publish_embeddings(cache, entries, warnings)
            published = {r["h"] for _, _, recs in sent for r in recs}
            self.assertNotIn("f" * 64, published)
            self.assertTrue(published and published < set(entries) - {"f" * 64})
            self.assertTrue(all(compressed <= limit and raw <= limit for compressed, raw, _ in sent))
            self.assertEqual(len(warnings), 1)

    def test_failed_run_publishes_no_cache_entries_even_for_written_rows(self):
        from fabric_vecsearch.preview.documents.indexes._embed_cache import MemoryEmbeddingCache
        puts = []
        cache = MemoryEmbeddingCache()
        cache.put_many = lambda items: puts.append(dict(items))
        rows = [{"cid": "a", "seq": 10, "body": "written first"}, {"cid": "b", "seq": 11, "body": "fails"}]

        def embedder(texts, _):
            return [[0.] * DIM if t == "fails" else hashing_vectorizer(t) for t in texts]

        for read_batch in (1, 10):
            with self.subTest(read_batch=read_batch):
                state = {"tracking": 9}
                result = self._run_inline(rows, state, skillset=self.skillset, cache=cache, embedder=embedder,
                                          rows_per_batch=read_batch, max_failed=5)
                self.assertEqual((result["status"], state["tracking"], puts), ("transientFailure", 9, []))
                self.assertIn("a_pages_0", self.engine.docs)

    def test_empty_object_survives_enrichment_including_nested_null(self):
        from fabric_vecsearch.preview.documents.indexes._indexer import SkillRunner, _get, _wrap

        sk = SearchIndexerSkillset(name="objects", skills=[ShaperSkill(
            inputs=[InputFieldMappingEntry(name="payload", source="/document/original")],
            outputs=[OutputFieldMappingEntry(name="output", target_name="shaped")])])
        root = {"original": _wrap({"empty": {}, "optional": None, "$": "literal object field"})}
        SkillRunner(None, None).run(sk, root)
        self.assertEqual(_get(root, root, [], "/document/shaped/payload"),
                         {"empty": {}, "optional": None, "$": "literal object field"})

    def test_incomplete_skill_responses_leave_projection_and_checkpoint_intact(self):
        from copy import deepcopy
        from fabric_vecsearch.preview.documents._http import HttpPipeline
        state = {"tracking": 9}
        self.client.upload_documents([{"cid": "old-chunk", "parent": "p", "text": "old"}])
        docs = [{"cid": "p", "seq": 10, "body": "updated"}]
        for vectors in ([], [[float("nan")] * DIM], [[1e100] * DIM], [[1.0]], [[1.0] * DIM] * 2):
            with self.subTest(response=len(vectors)):
                sk = deepcopy(self.skillset)
                sk.skills[1].dimensions = DIM
                r = self._run_inline(docs, state, skillset=sk, embedder=lambda *_: vectors)
                self.assertEqual((r["status"], state["tracking"]), ("transientFailure", 9))
                self.assertEqual(set(self.engine.docs), {"old-chunk"})

        sk = deepcopy(self.skillset)
        sk.skills = [WebApiSkill(uri="https://skills.example.com/chunks",
                                 inputs=[InputFieldMappingEntry(name="text", source="/document/body")],
                                 outputs=[OutputFieldMappingEntry(name="output", target_name="pages")])]
        for values in ([], [{"recordId": "0", "data": {}}],
                       [{"recordId": "0", "data": {"output": "not a collection"}}],
                       [{"recordId": "1", "data": {"output": ["new"]}}],
                       [{"recordId": "0", "data": {"output": []}}] * 2):
            with self.subTest(response=values):
                http = HttpPipeline(transport=lambda *_: Response(200, {}, json.dumps({"values": values}).encode()))
                r = self._run_inline(docs, state, skillset=sk, http=http,
                                     allowed_skill_destinations={"https://skills.example.com": None})
                self.assertEqual((r["status"], state["tracking"]), ("transientFailure", 9))
                self.assertEqual(set(self.engine.docs), {"old-chunk"})

        sk = deepcopy(self.skillset)
        sk.skills[1].dimensions = None
        r = self._run_inline(docs, state, skillset=sk, embedder=lambda *_: [[1.0]])
        self.assertEqual((r["status"], state["tracking"]), ("transientFailure", 9))
        self.assertEqual(set(self.engine.docs), {"old-chunk"})

    def test_azure_embedding_response_associates_only_complete_unique_input_indices(self):
        from fabric_vecsearch.preview.documents._http import HttpPipeline
        from fabric_vecsearch.preview.documents.credentials import wrap
        from fabric_vecsearch.preview.documents.indexes._indexer import SkillRunner
        sk = self.skillset.skills[1]
        sk.dimensions = 2
        records = [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]
        body = {"data": records}
        http = HttpPipeline(transport=lambda *_: Response(200, {}, json.dumps(body).encode()))
        runner = SkillRunner(http, wrap(StaticTokenCredential("fixture")))
        inputs = [{"text": "first"}, {"text": "second"}]
        self.assertEqual(runner._AzureOpenAIEmbeddingSkill(sk, inputs),
                         [{"embedding": [1, 0]}, {"embedding": [0, 1]}])
        for indices in ([0, 0], [0, 2], [0, True]):
            for record, idx in zip(records, indices):
                record["index"] = idx
            with self.assertRaises(ValueError):
                runner._AzureOpenAIEmbeddingSkill(sk, inputs)

    def test_invalid_projected_vectors_preserve_existing_children(self):
        from copy import deepcopy
        from fabric_vecsearch.preview.documents._http import HttpPipeline

        sk = deepcopy(self.skillset)
        sk.skills = [WebApiSkill(uri="https://skills.example.com/chunks", inputs=[],
                                 outputs=[OutputFieldMappingEntry(name="chunks", target_name="pages")])]
        sk.index_projection.selectors[0].mappings[1].source = "/document/pages/*/vector"
        self.client.upload_documents([{"cid": "old-child", "parent": "p", "text": "old", "v": [1.] * DIM}])
        saved = self.engine.docs
        for chunk in ({}, {"vector": {}}, {"vector": [0.] * DIM}, {"vector": [1e-100] * DIM},
                      {"vector": [1.]}, {"vector": [float("inf")] * DIM}, {"vector": [1e100] * DIM}):
            with self.subTest(chunk=chunk):
                state = {"tracking": 9}
                r = {"values": [{"recordId": "0", "data": {"chunks": [{"vector": [1.] * DIM}, chunk]}}]}
                http = HttpPipeline(transport=lambda *_: Response(200, {}, json.dumps(r).encode()))
                result = self._run_inline([{"cid": "p", "seq": 10}], state, skillset=sk, http=http,
                                          allowed_skill_destinations={"https://skills.example.com": None})
                self.assertEqual((result["status"], state["tracking"], self.engine.docs),
                                 ("transientFailure", 9, saved))

    def test_projected_replacement_must_be_acknowledged_before_stale_delete(self):
        self.client.upload_documents([{"cid": "old-child", "parent": "p", "text": "old"}])
        state = {"tracking": 9}
        write = self.client.index_documents
        self.client.index_documents = lambda _: []  # missing upload acknowledgement
        rows = [{"cid": "p", "seq": 10, "body": "new"}]
        result = self._run_inline(rows, state, skillset=self.skillset)
        self.assertEqual((result["status"], state["tracking"], set(self.engine.docs)),
                         ("transientFailure", 9, {"old-child"}))
        self.client.index_documents = write
        result = self._run_inline(rows, state, skillset=self.skillset)
        self.assertEqual((result["status"], state["tracking"], set(self.engine.docs)), ("success", 10, {"p_pages_0"}))

    def test_euclidean_projection_accepts_zero_embedding_and_explicit_optional_null(self):
        from copy import deepcopy
        from fabric_vecsearch.preview.documents._http import HttpPipeline
        from fabric_vecsearch.preview.documents.indexes._embed_cache import MemoryEmbeddingCache, fingerprint
        self.engine.index.vector_search.algorithms[0].parameters.metric = "euclidean"
        rows = [{"cid": "p", "seq": 10, "body": "new"}]
        state = {"tracking": 9}
        cache = MemoryEmbeddingCache()
        result = self._run_inline(rows, state, skillset=self.skillset, cache=cache,
                                  embedder=lambda *_: [[0.] * DIM])
        self.assertEqual((result["status"], state["tracking"], self.engine.docs.get("p_pages_0", {}).get("v")),
                         ("success", 10, [0.] * DIM))
        fp = fingerprint(self.skillset.skills[1], "new")
        self.assertEqual(cache.get_many([fp]), {fp: [0.] * DIM})

        def unused_embedder(*_):
            self.fail("a valid Euclidean zero should be reused")

        result = self._run_inline([dict(rows[0], seq=11)], state, skillset=self.skillset, cache=cache,
                                  embedder=unused_embedder)
        self.assertEqual((result["status"], result["fabric_embeddings_reused"]), ("success", 1))

        sk = deepcopy(self.skillset)
        sk.skills = [WebApiSkill(uri="https://skills.example.com/chunks", inputs=[],
                                 outputs=[OutputFieldMappingEntry(name="chunks", target_name="pages")])]
        r = {"values": [{"recordId": "0", "data": {"chunks": [{"vec": None}]}}]}
        http = HttpPipeline(transport=lambda *_: Response(200, {}, json.dumps(r).encode()))
        result = self._run_inline([{"cid": "p", "seq": 12}], state, skillset=sk, http=http,
                                  allowed_skill_destinations={"https://skills.example.com": None})
        self.assertEqual((result["status"], state["tracking"], self.engine.docs["p_pages_0"]["v"]),
                         ("success", 12, None))

    def _run_delta_revisions(self, rows, state, **indexer_options):
        ds = SearchIndexerDataSourceConnection(
            name="ds", type="fabricLakehouseTable", connection_string="workspace=w;item=i",
            container=SearchIndexerDataContainer(name="docs"),
            data_change_detection_policy=HighWaterMarkChangeDetectionPolicy(high_water_mark_column_name="seq"),
            data_deletion_detection_policy=SoftDeleteColumnDeletionDetectionPolicy(
                soft_delete_column_name="deleted", soft_delete_marker_value="yes"))
        ix = SearchIndexer(name="ix", target_index_name="chunks", data_source_name="ds",
                           field_mappings=[FieldMapping(source_field_name="logical", target_field_name="cid")],
                           **indexer_options)
        return run_indexer(ix, ds, None, lambda _: self.engine.index, lambda _: self.client,
                           state, None, None, delta_reader=lambda *_: iter(rows), rows_per_batch=1)

    def test_delta_orders_revisions_and_refuses_same_mapped_key_ties(self):
        run = self._run_delta_revisions
        state = {"tracking": 9}
        r = run([{"logical": "p", "seq": 11, "deleted": "yes"},
                 {"logical": "p", "seq": 10, "text": "old"},
                 {"logical": "q", "seq": 11, "text": "other key"}], state)
        self.assertEqual((r["status"], state["tracking"], set(self.engine.docs)), ("success", 11, {"q"}))
        r = run([{"logical": "q", "seq": 12, "text": "updated"},
                 {"logical": "q", "seq": 12, "deleted": "yes"}], state)
        self.assertEqual((r["status"], state["tracking"], self.engine.docs["q"]["text"]),
                         ("transientFailure", 11, "other key"))

    def test_tracked_delta_missing_mark_refuses_all_writes(self):
        for unmarked in ({"logical": "missing"}, {"logical": "null", "seq": None, "deleted": "yes"},
                         {"logical": "blank", "seq": ""}):
            with self.subTest(unmarked=unmarked):
                state = {"tracking": 9}
                result = self._run_delta_revisions([{"logical": "valid", "seq": 10}, unmarked], state)
                self.assertEqual((result["status"], state["tracking"], self.engine.docs), ("transientFailure", 9, {}))
                self.assertEqual(result["errors"][0]["kind"], "reader_failed")

    def test_output_mapping_cannot_collapse_distinct_tied_source_keys(self):
        state = {"tracking": 9}
        with self.assertRaisesRegex(ValueError, "output.*document key"):
            self._run_delta_revisions(
                [{"logical": "p", "final": "same", "seq": 10}, {"logical": "q", "final": "same", "seq": 10}],
                state, output_field_mappings=[FieldMapping(source_field_name="/document/final", target_field_name="cid")])
        self.assertEqual((state["tracking"], self.engine.docs), (9, {}))

    def test_missing_and_failed_actions_replay_even_when_failures_are_tolerated(self):
        rows = [{"cid": key, "seq": 2} for key in ("written", "failed", "missing")]
        write = self.client.index_documents
        for batch_size in (3, 100):  # threshold flush and final flush
            with self.subTest(batch_size=batch_size):
                self.client.delete_documents([{"cid": key} for key in self.engine.docs])
                state = {"tracking": 1}

                def incomplete(batch):
                    good = write(type(batch)([batch.actions[0]]))
                    return [IndexingResult(key="failed", succeeded=False, status_code=503,
                                           error_message="write unavailable"), *good]

                self.client.index_documents = incomplete
                r = self._run_inline(rows, state, batch_size=batch_size, max_failed=-1)
                self.assertEqual((r["status"], r["failed_item_count"]), ("transientFailure", 2))
                self.assertEqual({e["key"]: e["kind"] for e in r["errors"]},
                                 {"failed": "write_failed", "missing": "write_unconfirmed"})
                self.assertEqual((state["tracking"], set(self.engine.docs)), (1, {"written"}))

                self.client.index_documents = write
                r = self._run_inline(rows, state)
                self.assertEqual((r["status"], r["failed_item_count"], state["tracking"]), ("success", 0, 2))
                self.assertEqual(set(self.engine.docs), {"written", "failed", "missing"})

    def test_tolerated_item_failure_does_not_commit_tracking(self):
        state = {"tracking": 9}
        r = self._run_inline([{"seq": 10}, {"cid": "healthy", "seq": 11}], state, max_failed=2)
        self.assertEqual((r["status"], r["failed_item_count"], state["tracking"]), ("transientFailure", 1, 9))
        self.assertEqual(set(self.engine.docs), {"healthy"})

    def test_reader_exception_never_commits_tracking(self):
        from unittest.mock import patch

        def interrupted(*_):
            yield {"cid": "healthy", "seq": 10}, False
            raise OSError("source page unavailable")

        state = {"tracking": 9}
        with patch.object(Reader, "read", interrupted):
            r = self._run_inline([], state)
        self.assertEqual((r["status"], state["tracking"]), ("transientFailure", 9))
        self.assertEqual(r["errors"][0]["kind"], "reader_failed")

    def _checkpoint_source(self, seq):
        self.ixc.create_or_update_data_source_connection(SearchIndexerDataSourceConnection(
            name="ds", type="fabricInline", fabric_records=[{"cid": str(seq), "seq": seq}],
            data_change_detection_policy=HighWaterMarkChangeDetectionPolicy(high_water_mark_column_name="seq")))

    def _checkpoint_indexer(self):
        self._checkpoint_source(9)
        self.ixc.create_indexer(SearchIndexer(name="ix", target_index_name="chunks", data_source_name="ds"))
        self.ixc.run_indexer("ix")

    def test_checkpoint_commit_requires_exact_visible_etag(self):
        self._checkpoint_indexer()
        self._checkpoint_source(11)
        mgmt, query = self.conn.mgmt, self.conn.query
        writes = []

        def hidden(csl, *args, **kwargs):
            if 'kind = "indexerState"' in csl:
                writes.append(csl)
                return [[]]  # acknowledgement without visibility
            return mgmt(csl, *args, **kwargs)

        self.conn.mgmt = hidden
        with self.assertRaisesRegex(RuntimeError, "checkpoint.*indeterminate"):
            self.ixc.run_indexer("ix")
        self.assertIn("11", self.engine.docs)
        fresh = SearchIndexerClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=self.conn)
        self.assertEqual(fresh._state("ix")["tracking"], 9)
        with self.assertRaisesRegex(RuntimeError, "checkpoint.*indeterminate"):
            self.ixc.reset_indexer("ix")

        def wrong_etag(csl, *args, **kwargs):
            rows = query(csl, *args, **kwargs)
            if 'kind == "indexerState"' in csl:
                for row in rows[0]:
                    row["etag"] = '"another-commit"'
            return rows

        self.conn.query, self.conn.mgmt = wrong_etag, mgmt
        fresh._client_factory = lambda _: self.client
        with self.assertRaisesRegex(RuntimeError, "checkpoint.*indeterminate"):
            fresh.reset_indexer("ix")
        self.assertEqual(len(writes), 1)

    def test_checkpoint_recovers_exact_write_after_lost_reply(self):
        self._checkpoint_indexer()
        self._checkpoint_source(11)
        mgmt = self.conn.mgmt

        def lost_reply(csl, *args, **kwargs):
            result = mgmt(csl, *args, **kwargs)
            if 'kind = "indexerState"' in csl:
                raise OSError("reply lost")
            return result

        self.conn.mgmt = lost_reply
        self.ixc.run_indexer("ix")
        self.assertEqual(self.ixc._state("ix")["tracking"], 11)

    def test_legacy_checkpoint_is_reread_and_source_change_requires_reset(self):
        self._checkpoint_indexer()
        self.ixc._reg.put("indexerState", "ix", {"tracking": 99})
        self._checkpoint_source(11)
        self.ixc.run_indexer("ix")
        self.assertIn("11", self.engine.docs)
        self.ixc.create_or_update_data_source_connection(SearchIndexerDataSourceConnection(
            name="ds", type="fabricInline", fabric_records=[{"cid": "other", "rev": 1}],
            data_change_detection_policy=HighWaterMarkChangeDetectionPolicy(high_water_mark_column_name="rev")))
        with self.assertRaisesRegex(RuntimeError, "binding changed"):
            self.ixc.run_indexer("ix")
        self.ixc.reset_indexer("ix")
        self.ixc.run_indexer("ix")
        self.assertIn("other", self.engine.docs)

    def test_high_water_mark_uses_exact_numeric_order(self):
        state = {"tracking": -2}
        r = self._run_inline([{"cid": "older", "seq": -3}, {"cid": "newer", "seq": -1}], state)
        self.assertEqual((r["status"], state["tracking"], set(self.engine.docs)), ("success", -1, {"newer"}))

    def test_checkpoint_binding_and_run_reset_fence(self):
        self._checkpoint_indexer()
        write = self.client.index_documents
        self._checkpoint_source(11)

        def during_run(batch):
            with self.assertRaisesRegex(RuntimeError, "already running"):
                self.ixc.reset_indexer("ix")
            return write(batch)

        self.client.index_documents = during_run
        self.ixc.run_indexer("ix")
        self.assertEqual(self.ixc._state("ix")["tracking"], 11)
        self.client._rt.engine = LocalEngine(self.engine.index)
        with self.assertRaisesRegex(RuntimeError, "binding changed"):
            self.ixc.run_indexer("ix")
        self.ixc.reset_indexer("ix")
        self.ixc.run_indexer("ix")
        self.assertIn("11", self.client._rt.engine.docs)

    def test_unsupported_pipeline_target_cannot_run_or_reset(self):
        self._checkpoint_indexer()
        self.client._rt.engine = object()
        n = len(self.conn.cmds)
        from test_sdk import PREVIEW_ENV
        for profile in (None, "1"):
            with sdk_profile(profile), SearchIndexerClient("memory://", None, fabric_connection=self.conn,
                                                           fabric_search_client_factory=lambda _: self.client) as c:
                for op in (c.run_indexer, c.reset_indexer):
                    with self.assertRaises(NotImplementedError) as denied:
                        op("ix")
                    self.assertNotIn(PREVIEW_ENV, str(denied.exception))
        self.assertEqual(len(self.conn.cmds), n)

    def test_default_indexer_can_read_pipeline_metadata_but_not_run_or_reset(self):
        from unittest.mock import patch
        from fabric_vecsearch.preview.documents import PreviewFeatureNotAvailable
        from fabric_vecsearch.preview.documents.indexes._indexer import Reader
        self._checkpoint_source(9)
        self.ixc.create_indexer(SearchIndexer(name="ix", target_index_name="chunks", data_source_name="ds"))
        with sdk_profile():
            client = SearchIndexerClient("memory://", None, fabric_connection=self.conn,
                                         fabric_search_client_factory=lambda _: self.client)
        with client, patch.object(Reader, "read") as read:
            self.assertEqual(client.get_indexer("ix").data_source_name, "ds")
            writes = self.conn.cmds.copy()
            with sdk_profile("1"):
                for args, call in (({}, client.run_indexer), ({"fabric_clear_cache": True}, client.reset_indexer)):
                    with self.assertRaisesRegex(PreviewFeatureNotAvailable, "sdk_indexer_pipeline"):
                        call("ix", **args)
            read.assert_not_called()
            self.assertEqual(self.conn.cmds, writes)
        self.assertIsNone(self.ixc.run_indexer("ix"))
        self.assertIn("9", self.engine.docs)

    def test_direct_eventhouse_projection_is_rejected_before_parent_writes(self):
        from fabric_vecsearch.preview.documents._engine import EventhouseEngine
        self._checkpoint_indexer()
        other = SearchClient("memory://", "other", None, fabric_engine=EventhouseEngine(self.conn))
        self.ixc._client_factory = lambda name: other if name == "other" else self.client
        self.skillset.index_projection.selectors[0].target_index_name = "other"
        self.ixc.create_or_update_skillset(self.skillset)
        self.ixc.create_or_update_indexer(SearchIndexer(
            name="ix", target_index_name="chunks", data_source_name="ds", skillset_name="ss"))
        self._checkpoint_source(11)
        for op in (self.ixc.run_indexer, self.ixc.reset_indexer):
            with self.assertRaises(NotImplementedError):
                op("ix")
        self.assertNotIn("11", self.engine.docs)
        self.assertEqual(self.ixc._state("ix")["tracking"], 9)

    def test_final_flush_exception_counts_source_rows_not_chunks(self):
        state = {"tracking": 1}
        rows = [{"cid": "p", "body": "Chunk text with enough words. " * 6, "seq": 2}]
        write = self.client.index_documents

        def interrupted(batch):
            self.assertGreater(len(batch.actions), 1)
            write(type(batch)(batch.actions[:1]))
            raise RuntimeError("batch response lost")

        self.client.index_documents = interrupted
        r = self._run_inline(rows, state, skillset=self.skillset)
        self.assertEqual((r["status"], r["item_count"], r["failed_item_count"]), ("transientFailure", 1, 1))
        self.assertEqual({e["kind"] for e in r["errors"]}, {"write_unconfirmed"})
        self.assertEqual(state["tracking"], 1)

    def test_unconfirmed_projection_delete_keeps_checkpoint_for_replay(self):
        state = {"tracking": 1}
        self.client.upload_documents([{"cid": "obsolete", "parent": "p"}])
        delete = self.client.delete_documents
        self.client.delete_documents = lambda _: []
        rows = [{"cid": "p", "body": "Short now.", "seq": 2}]
        r = self._run_inline(rows, state, skillset=self.skillset)
        self.assertEqual((r["status"], r["failed_item_count"], state["tracking"]), ("transientFailure", 1, 1))
        self.assertEqual(r["errors"][0]["key"], "obsolete")

        self.client.delete_documents = delete
        r = self._run_inline(rows, state, skillset=self.skillset)
        self.assertEqual((r["status"], state["tracking"]), ("success", 2))
        self.assertNotIn("obsolete", self.engine.docs)

    def test_inline_source_incremental_projection_and_soft_delete(self):
        rows = [{"key": f"k{i}", "title": f"Doc {i}", "body": "First sentence here. " * 6 + f"Number {i}.",
                 "updated": f"2026-01-0{i + 1}T00:00:00Z", "deleted": "false"} for i in range(3)]
        ds = SearchIndexerDataSourceConnection(
            name="ds", type="fabricInline", fabric_records=rows,
            data_change_detection_policy=HighWaterMarkChangeDetectionPolicy(high_water_mark_column_name="updated"),
            data_deletion_detection_policy=SoftDeleteColumnDeletionDetectionPolicy(
                soft_delete_column_name="deleted", soft_delete_marker_value="true"))
        self.ixc.create_data_source_connection(ds)
        self.ixc.create_skillset(self.skillset)
        self.ixc.create_indexer(SearchIndexer(name="ix", target_index_name="chunks", data_source_name="ds",
                                              skillset_name="ss", field_mappings=[FieldMapping(
                                                  source_field_name="key", target_field_name="cid")]))
        self.assertIsNone(self.ixc.run_indexer("ix"))
        st = self.ixc.get_indexer_status("ix").last_result
        self.assertEqual((st.status, st.item_count, st.failed_item_count), ("success", 3, 0))
        n1 = len(self.engine.docs)
        self.assertGreater(n1, 3)                                         # several chunks per parent
        self.assertTrue(all(d["parent"] in ("k0", "k1", "k2") for d in self.engine.docs.values()))
        self.assertEqual(st.final_tracking_state, "2026-01-03T00:00:00Z")
        # incremental: nothing changed -> nothing re-embedded
        before = len(self.embeds)
        self.ixc.run_indexer("ix")
        self.assertEqual(len(self.embeds), before)
        # k1 shrinks (stale chunks removed) and k2 is soft-deleted
        rows[1].update(body="Short now.", updated="2026-02-01T00:00:00Z")
        rows[2].update(deleted="true", updated="2026-02-02T00:00:00Z")
        ds.fabric_records = rows
        self.ixc.create_or_update_data_source_connection(ds)
        self.ixc.run_indexer("ix")
        parents = [d["parent"] for d in self.engine.docs.values()]
        self.assertEqual(parents.count("k1"), 1)
        self.assertNotIn("k2", parents)
        self.assertEqual(len(self.ixc.get_indexer_status("ix").execution_history), 3)
        self.ixc.reset_indexer("ix")
        self.ixc.run_indexer("ix")
        self.assertGreater(len(self.embeds), before)                      # reset: everything re-read

    def test_onelake_files_reader(self):
        files = {"lh/Files/docs/a.html": b"<html><body><h1>Title</h1><p>Hello <b>world</b>. More text.</p></body></html>",
                 "lh/Files/docs/b.docx": _docx("Word document text."),
                 "lh/Files/docs/c.bin": b"\x00\x01"}

        def transport(method, url, headers, body):
            assert headers.get("Authorization", "").startswith("Bearer ")
            if "resource=filesystem" in url:
                paths = [{"name": n, "lastModified": "Sat, 19 Dec 2026 10:00:00 GMT", "contentLength": len(b)}
                         for n, b in files.items()]
                return Response(200, {}, json.dumps({"paths": paths}).encode())
            name = url.split("/ws/", 1)[1]
            return Response(200, {}, files[name])
        ixc = SearchIndexerClient("https://x.kusto.fabric.microsoft.com", StaticTokenCredential("t"), fabric_connection=self.conn,
                                  fabric_search_client_factory=lambda n: self.client, transport=transport)
        ixc._http = __import__("fabric_vecsearch.preview.documents._http", fromlist=["HttpPipeline"]).HttpPipeline(transport=transport)
        ixc.create_data_source_connection(SearchIndexerDataSourceConnection(
            name="files", type="onelake", connection_string="workspace=ws;item=lh",
            container=SearchIndexerDataContainer(name="docs")))
        ixc.create_indexer(SearchIndexer(name="fx", target_index_name="chunks", data_source_name="files",
                                         parameters={"configuration": {"fabric_file_last_modified_tracking": True}},
                                         field_mappings=[FieldMapping(source_field_name="content", target_field_name="text"),
                                                         FieldMapping(source_field_name="metadata_storage_name",
                                                                      target_field_name="title")]))
        ixc.run_indexer("fx")
        st = ixc.get_indexer_status("fx").last_result
        self.assertEqual(st.item_count, 2)
        self.assertTrue(any("unsupported file type" in w for w in st.warnings))
        texts = sorted(d["text"] for d in self.engine.docs.values())
        self.assertTrue(any("Hello world" in t for t in texts))
        self.assertTrue(any("Word document text." in t for t in texts))
        ixc.run_indexer("fx")                                             # unchanged files are skipped
        self.assertEqual(ixc.get_indexer_status("fx").last_result.item_count, 0)


# ============================================================================ tier 3
def fake_llm(messages, json_mode=False, stream=False):
    text = messages[-1]["content"]
    if "Rewrite the search query" in text:
        out = json.dumps({"rewrites": ["hotel with spa", "spa resort"]})
    elif "plan searches" in text:
        out = json.dumps({"queries": ["boutique hotel wifi", "hotel spa breakfast"]})
    elif "If important parts" in text:
        out = json.dumps({"queries": ["family beach resort"]})
    elif "extract answers" in text:
        line = text.split("Passages (key: text):\n", 1)[1].splitlines()[0]
        key, body = line.split(": ", 1)
        out = json.dumps({"answers": [{"key": key, "text": " ".join(body.split()[:4]), "score": 0.9}]})
    elif "using only the sources" in text:
        out = "Boutique hotels offer free wifi [ref_id:0]."
        if stream:
            return iter(["Boutique hotels ", "offer free wifi ", "[ref_id:0]."])
    else:
        out = "{}"
    return out


class TestSemanticAnswersRewritesSpellerImages(unittest.TestCase):
    @classmethod
    @sdk_profile("1")
    def setUpClass(cls):
        cls.client, cls.eng = local(fabric_llm=None)

    def setUp(self):
        profile = sdk_profile("1")
        profile.__enter__()
        self.addCleanup(profile.__exit__, None, None, None)

    def test_captions_and_extractive_answers(self):
        r = self.client.search("rooftop pool wifi", query_type="semantic", semantic_configuration_name="sem",
                               query_caption="extractive|highlight-true", query_answer="extractive|count-2", top=5)
        items = list(r)
        cap = items[0]["@search.captions"][0]
        self.assertIn("<em>", cap.highlights)
        ans = r.get_answers()
        self.assertTrue(ans and ans[0].key in self.eng.docs and "pool" in ans[0].text)

    def test_llm_answers_and_rewrites(self):
        c, _ = local(fabric_llm=fake_llm)
        r = c.search("hotel spa", query_type="semantic", query_answer="extractive", query_rewrites="generative|count-2",
                     vector_queries=[VectorizableTextQuery(text="hotel spa", k_nearest_neighbors=20)], top=5)
        list(r)
        a = r.get_answers()[0]
        self.assertIn(a.text, " ".join([self.eng.docs[a.key]["name"], self.eng.docs[a.key]["description"]]) +
                      self.eng.docs[a.key]["description"])
        dbg = r.get_debug_info()
        self.assertEqual(dbg["query_rewrites"]["text"]["rewrites"], ["hotel with spa", "spa resort"])
        self.assertEqual(len(r._plan.extra_text), 2)
        self.assertEqual(len(r._plan.vectors), 3)                        # original + one per rewrite

    def test_speller(self):
        r = self.client.search("botique hotle", query_speller="lexicon", top=3)
        list(r)
        self.assertEqual(r.get_debug_info()["speller"], {"botique": "boutique", "hotle": "hotel"})
        self.assertTrue(list(self.client.search("botique", query_speller="lexicon", top=3)))

    def test_image_queries_through_ai_vision(self):
        calls = []

        def transport(method, url, headers, body):
            calls.append((url, headers.get("Content-Type")))
            return Response(200, {}, json.dumps({"vector": [0.1] * DIM}).encode())
        c, _ = local(hotel_index(profile="pimg"), transport=transport)
        from fabric_vecsearch.preview.documents.credentials import wrap
        c._rt.vectorizer.cred = wrap(StaticTokenCredential("t"))
        self.assertEqual(len(list(c.search(None, vector_queries=[VectorizableImageUrlQuery(url="https://x/a.png", k_nearest_neighbors=3)], top=3))), 3)
        list(c.search(None, vector_queries=[VectorizableImageBinaryQuery(base64_image=base64.b64encode(b"img").decode(),
                                                                         k_nearest_neighbors=3)], top=3))
        self.assertIn("retrieval:vectorizeImage", calls[0][0])
        self.assertEqual(calls[1][1], "application/octet-stream")


class TestKnowledgeBasesAndMcp(unittest.TestCase):
    def setUp(self):
        profile = sdk_profile("1")
        profile.__enter__()
        self.addCleanup(profile.__exit__, None, None, None)
        from fabric_vecsearch.preview.documents.knowledgebases import (KnowledgeBase, KnowledgeSourceReference,
                                                                       SearchIndexKnowledgeSource,
                                                                       SearchIndexKnowledgeSourceParameters,
                                                                       WebKnowledgeSource, WebKnowledgeSourceParameters,
                                                                       RemoteSharePointKnowledgeSource)
        self.conn = FakeKusto()
        self.client, self.eng = local()
        self.conn.registry.append({"kind": "index", "name": "hotels", "definition": hotel_index().to_json(), "etag": "e",
                                   "deleted": False})
        ic = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=self.conn)
        ic.create_or_update_knowledge_source(SearchIndexKnowledgeSource(
            name="hotels-ks", description="hotel catalogue",
            search_index_parameters=SearchIndexKnowledgeSourceParameters(search_index_name="hotels",
                                                                         semantic_configuration_name="sem")))
        ic.create_or_update_knowledge_source(WebKnowledgeSource(name="web", web_parameters=WebKnowledgeSourceParameters(
            allowed_domains=["learn.microsoft.com"])))
        ic.create_or_update_knowledge_source(RemoteSharePointKnowledgeSource(name="sp"))
        ic.create_or_update_knowledge_base(KnowledgeBase(name="kb", knowledge_sources=[
            KnowledgeSourceReference(name="hotels-ks"), KnowledgeSourceReference(name="web")],
            answer_instructions="Be brief."))
        ic.create_or_update_knowledge_base(KnowledgeBase(name="kbsp", knowledge_sources=[KnowledgeSourceReference(name="sp")]))
        self.ic = ic

    def kb(self, name="kb", **kw):
        from fabric_vecsearch.preview.documents.knowledgebases import KnowledgeBaseRetrievalClient
        web = lambda q, top: [{"url": "https://learn.microsoft.com/fabric", "title": "Fabric", "content": "docs"},
                              {"url": "https://evil.example.com", "title": "x", "content": "y"}]
        return KnowledgeBaseRetrievalClient("https://x.kusto.fabric.microsoft.com", name, None, fabric_connection=self.conn,
                                            fabric_search_client_factory=lambda n: self.client, fabric_llm=fake_llm,
                                            fabric_web_search=web, **kw)

    def req(self, **kw):
        from fabric_vecsearch.preview.documents.knowledgebases import (KnowledgeBaseMessage, KnowledgeBaseMessageTextContent,
                                                                       KnowledgeBaseRetrievalRequest)
        return KnowledgeBaseRetrievalRequest(messages=[KnowledgeBaseMessage(role="user", content=[
            KnowledgeBaseMessageTextContent(text="Which hotels have wifi?")])], **kw)

    def test_planning_synthesis_and_web_filtering(self):
        kb = self.kb()
        out = kb.retrieve(self.req(retrieval_reasoning_effort="medium", output_mode="answerSynthesis"))
        types = [a.type for a in out.activity]
        self.assertEqual(types[0], "modelQueryPlanning")
        self.assertIn("modelQueryPlanning", types[1:])                   # medium: follow-up round
        self.assertEqual(types[-1], "modelAnswerSynthesis")
        self.assertIn("[ref_id:0]", out.response[0].content[0].text)
        webrefs = [r for r in out.references if r.type == "web"]
        self.assertTrue(webrefs and all("learn.microsoft.com" in r.url for r in webrefs))
        searched = {a.search for a in out.activity if a.type == "searchIndex"}
        self.assertTrue({"boutique hotel wifi", "hotel spa breakfast", "family beach resort"} <= searched)

    def test_streaming(self):
        events = list(self.kb().retrieve_stream(self.req(retrieval_reasoning_effort="low", output_mode="answerSynthesis")))
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds[:2], ["activity", "references"])
        self.assertEqual(kinds[-1], "done")
        self.assertEqual("".join(e["delta"] for e in events if e["type"] == "answer_delta"),
                         "Boutique hotels offer free wifi [ref_id:0].")

    def test_remote_sharepoint_as_user(self):
        seen = []

        def transport(method, url, headers, body):
            seen.append((url, headers["Authorization"]))
            return Response(200, {}, json.dumps({"value": [{"hitsContainers": [{"hits": [
                {"hitId": "1", "rank": 1, "summary": "<c0>wifi</c0> policy", "resource": {"name": "Policy.docx",
                                                                                          "webUrl": "https://contoso.sharepoint.com/p"}}]}]}]}).encode())
        obo = OnBehalfOf("t", "app", credential_factory=lambda a: StaticTokenCredential("obo:" + a))
        kb = self.kb("kbsp", on_behalf_of=obo, transport=transport)
        kb._http = __import__("fabric_vecsearch.preview.documents._http", fromlist=["HttpPipeline"]).HttpPipeline(transport=transport)
        out = kb.retrieve(self.req(), query_source_authorization="user-token")
        self.assertEqual(seen[0][0], "https://graph.microsoft.com/v1.0/search/query")
        self.assertEqual(seen[0][1], "Bearer obo:user-token")
        self.assertEqual(out.references[0].web_url, "https://contoso.sharepoint.com/p")
        with self.assertRaises(ValueError):
            kb.retrieve(self.req())                                       # no user token: refused

    def test_indexed_onelake_source_generates_pipeline(self):
        from fabric_vecsearch.preview.documents.knowledgebases import (IndexedOneLakeKnowledgeSource,
                                                                       IndexedOneLakeKnowledgeSourceParameters,
                                                                       KnowledgeSourceIngestionParameters)
        conn = FakeKusto(lambda csl, p: (_ for _ in ()).throw(
            HttpResponseError("Failed to resolve table 'lake-index'", status_code=400))
                         if "getschema" in csl else None)
        ic = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=conn)
        ks = ic.create_or_update_knowledge_source(IndexedOneLakeKnowledgeSource(
            name="lake", indexed_one_lake_parameters=IndexedOneLakeKnowledgeSourceParameters(
                fabric_workspace_id="ws", lakehouse_id="lh", target_path="policies",
                ingestion_parameters=KnowledgeSourceIngestionParameters(embedding_model=AzureOpenAIVectorizerParameters(
                    resource_url="https://x.openai.azure.com", deployment_name="emb", dimensions=DIM)))))
        self.assertEqual(ks.fabric_generated["indexer"], "lake-indexer")
        kinds = {(r["kind"], r["name"]) for r in conn.registry}
        for k in [("index", "lake-index"), ("dataSource", "lake-datasource"), ("skillset", "lake-skillset"),
                  ("indexer", "lake-indexer")]:
            self.assertIn(k, kinds)

    def test_mcp_endpoint(self):
        from fabric_vecsearch.preview.documents._http import HttpPipeline
        from fabric_vecsearch.preview.documents.server import SearchApp
        from test_sdk import wsgi_transport
        app = SearchApp({"hotels": self.eng}, vectorizer=hashing_vectorizer, knowledge_bases={"kb": self.kb()},
                        isolated_trusted=True, allow_anonymous=True)
        http = HttpPipeline(transport=wsgi_transport(app))
        url = "https://search.example.com/knowledgebases/kb/mcp"
        try:
            init = http.send("POST", url, json_body={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                                     "params": {"protocolVersion": "2025-06-18"}}).json()
            self.assertIn("tools", init["result"]["capabilities"])
            tools = http.send("POST", url, json_body={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).json()
            self.assertEqual(tools["result"]["tools"][0]["name"], "knowledge_base_retrieve")
            res = http.send("POST", url, json_body={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "knowledge_base_retrieve", "arguments": {"queries": ["wifi hotel"]}}}).json()
            payload = json.loads(res["result"]["content"][0]["text"])
            self.assertTrue(payload and "ref_id" in payload[0])
            sug = http.send("POST", "https://search.example.com/indexes/hotels/docs/search",
                            json_body={"search": "wifi", "facets": ["category"], "highlight": "description",
                                       "top": 2}).json()
            self.assertIn("@search.facets", sug)
            self.assertIn("<em>wifi</em>", sug["value"][0]["@search.highlights"]["description"][0])
        finally:
            http.close()


# ============================================================================ tier 4
USERS = {"tok-alice": (GUID.format(1), (GUID.format(10),)), "tok-bob": (GUID.format(2), ())}


class TestPermissionsLabelsEncryption(unittest.TestCase):
    def secured(self, **kw):
        idx = hotel_index(name="sec", permission_filter_option="enabled", fabric_sensitivity_label_field="label",
                          extra_fields=[SimpleField(name="userIds", type="Collection(Edm.String)", filterable=True,
                                                    permission_filter="userIds"),
                                        SimpleField(name="groupIds", type="Collection(Edm.String)", filterable=True,
                                                    permission_filter="groupIds"),
                                        SimpleField(name="label", type="Edm.String", filterable=True)])
        validate_index(idx)
        docs = hotel_docs(40)
        for i, d in enumerate(docs):
            d["userIds"] = [[GUID.format(1)], [GUID.format(2)], ["all"], []][i % 4]
            d["groupIds"] = [[], [], [], [GUID.format(10)]][i % 4]
            d["label"] = "secret" if i % 8 == 0 else None
        labels = [FabricSensitivityLabel(label_id="secret", allowed_principals=[GUID.format(1)])]
        return local(idx, docs, labels=labels, fabric_identity_resolver=lambda t: USERS[t], **kw)

    def visible(self, c, tok=None, **kw):
        return {r["id"] for r in c.search(None, top=100, select="id", query_source_authorization=tok, **kw)}

    def test_trimming_by_user_group_all_and_labels(self):
        c, eng = self.secured()
        alice, bob, anon = self.visible(c, "tok-alice"), self.visible(c, "tok-bob"), self.visible(c)
        for i in range(40):
            k = f"h{i}"
            owner = i % 4
            can_alice = owner in (0, 2, 3)
            can_bob = owner in (1, 2) and i % 8 != 0
            self.assertEqual(k in alice, can_alice, k)
            self.assertEqual(k in bob, can_bob, k)
            self.assertEqual(k in anon, owner == 2 and i % 8 != 0, k)    # no token: only 'all', strict mode
        with self.assertRaises(ResourceNotFoundError):
            c.get_document("h0", query_source_authorization="tok-bob")
        self.assertEqual(c.get_document("h0", query_source_authorization="tok-alice")["id"], "h0")
        with self.assertRaises(ClientAuthenticationError):
            self.visible(c, x_ms_enable_elevated_read=True)
        c2, _ = self.secured(fabric_allow_elevated_read=True)
        self.assertEqual(len(self.visible(c2, x_ms_enable_elevated_read=True)), 40)

    def test_protected_paging_stays_on_iterator(self):
        c, _ = self.secured()
        pager = c.search(None, query_source_authorization="tok-alice", top=3, fabric_page_size=1)
        pages = pager.by_page()
        self.assertEqual(len(list(next(pages))), 1)
        self.assertIsNone(pager.continuation_token)
        self.assertEqual([len(list(p)) for p in pages], [1, 1])

    def test_kql_trimming_and_rls_commands(self):
        from fabric_vecsearch.preview.documents._security import rls_commands
        c, _ = self.secured()
        idx = c._index()
        conn = FakeKusto()
        conn.registry.append({"kind": "index", "name": "sec", "definition": idx.to_json(), "etag": "e", "deleted": False})
        ec = SearchClient("https://x.kusto.fabric.microsoft.com", "sec", None, database="db",
                          fabric_engine=EventhouseEngine(conn), fabric_identity_resolver=lambda t: USERS[t],
                          fabric_sensitivity_labels=[FabricSensitivityLabel(label_id="secret", allowed_principals=["all"])])
        list(ec.search(None, vector_queries=[VectorizedQuery(vector=[0.1] * DIM)], query_source_authorization="tok-alice"))
        csl = [q for q in conn.queries if "fvs_ranked" in q[0]][-1][0]
        self.assertIn(f'set_intersect(todynamic(userIds), dynamic(["{GUID.format(1)}", "{GUID.format(10)}", "all"]))', csl)
        self.assertIn('label in ("secret")', csl)
        cmds = rls_commands(idx)
        self.assertIn("current_principal_details()['ObjectId']", cmds[0])
        self.assertIn("policy row_level_security enable", cmds[1])

    def test_kql_bm25_average_length_over_trimmed_rows(self):
        c, _ = self.secured()
        idx = c._index()
        conn = FakeKusto()
        conn.registry.append({"kind": "index", "name": "sec", "definition": idx.to_json(), "etag": "e", "deleted": False})
        ec = SearchClient("https://x.kusto.fabric.microsoft.com", "sec", None, database="db",
                          fabric_engine=EventhouseEngine(conn), fabric_identity_resolver=lambda t: USERS[t],
                          fabric_sensitivity_labels=[FabricSensitivityLabel(label_id="secret", allowed_principals=["all"])])
        list(ec.search("hotel wifi", query_source_authorization="tok-alice"))
        csl = [q for q in conn.queries if "fvs_ranked" in q[0]][-1][0]
        stats = [l for l in csl.splitlines() if "_stats = " in l][0]
        self.assertIn("set_intersect", stats)
        avg = [l for l in csl.splitlines() if "_avg = " in l][0]
        self.assertIn("_stats | sample 20000", avg)
        self.assertFalse([q for q in conn.queries if "summarize avg_len" in q[0]],
                         "no untrimmed average-length query when trimming applies")
        list(c.search("hotel wifi"))   # local engine still fine without trimming

    def test_graph_identity_resolution_with_obo(self):
        from fabric_vecsearch.preview.documents._http import HttpPipeline
        from fabric_vecsearch.preview.documents._security import IdentityResolver
        calls = []

        def transport(method, url, headers, body):
            calls.append((method, url, headers["Authorization"]))
            if url.endswith("/me?$select=id"):
                return Response(200, {}, json.dumps({"id": GUID.format(7)}).encode())
            return Response(200, {}, json.dumps({"value": [GUID.format(70), GUID.format(71)]}).encode())
        obo = OnBehalfOf("t", "app", credential_factory=lambda a: StaticTokenCredential("graph:" + a))
        r = IdentityResolver(HttpPipeline(transport=transport), obo)
        self.assertEqual(r.resolve("u1"), (GUID.format(7), (GUID.format(70), GUID.format(71))))
        r.resolve("u1")
        self.assertEqual(len(calls), 2)                                  # cached per token
        self.assertTrue(all(h == "Bearer graph:u1" for _, _, h in calls))

    def test_client_side_encryption(self):
        import os as _os

        class FakeWrapper:          # stands in for Key Vault wrapkey / unwrapkey
            def __init__(self):
                self.kek, self.calls = _os.urandom(32), []

            def wrap(self, dek):
                self.calls.append("wrap")
                return {"kid": "https://kv.vault.azure.net/keys/k/1", "value": base64.b64encode(
                    bytes(a ^ b for a, b in zip(dek, self.kek))).decode(), "alg": "test"}

            def unwrap(self, w):
                self.calls.append("unwrap")
                return bytes(a ^ b for a, b in zip(base64.b64decode(w["value"]), self.kek))
        idx = hotel_index(name="enc", encryption_key=SearchResourceEncryptionKey(key_name="k", vault_uri="https://kv.vault.azure.net"),
                          extra_fields=[SimpleField(name="secret_note", type="Edm.String")])
        docs = hotel_docs(10)
        for d in docs:
            d["secret_note"] = "PIN " + d["id"]
        w = FakeWrapper()
        c, eng = local(idx, docs, key_wrapper=w)
        stored = eng.docs["h3"]["secret_note"]
        self.assertTrue(stored.startswith("fvsenc:v2:k0:") and "PIN" not in stored)
        self.assertEqual(c.get_document("h3")["secret_note"], "PIN h3")
        self.assertEqual(next(iter(c.search("hotel", select="id,secret_note", top=1)))["secret_note"][:4], "PIN ")
        # ciphertext is bound to its document: swapping it between documents fails
        with self.assertRaises(Exception):
            eng.cipher(idx).decrypt_doc({"secret_note": stored}, key="h4")
        self.assertEqual(w.calls.count("wrap"), 1)
        self.assertGreaterEqual(w.calls.count("unwrap"), len(docs))
        cmds = create_commands(idx, table_exists=False)
        self.assertIn("secret_note:string", cmds[0])


if __name__ == "__main__":
    unittest.main(verbosity=1)
