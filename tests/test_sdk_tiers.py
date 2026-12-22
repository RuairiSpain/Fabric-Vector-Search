"""Tests for the tier 2, 3 and 4 features of the client SDK.

Run:  python3 tests/test_sdk_tiers.py
Network is never used: Azure OpenAI, Graph, AI Vision, OneLake and Key Vault calls go through
fake transports or the fabric_* override hooks.
"""
import base64
import json
import math
import os
import random
import unittest
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
warnings.filterwarnings("ignore", category=UserWarning)

from test_sdk import DIM, FakeKusto, cos, hashing_vectorizer, overlap_reranker  # noqa: E402
from fabric_search import ClientAuthenticationError, ResourceNotFoundError, SearchClient
from fabric_search._engines.engine import EventhouseEngine, LocalEngine, prepare_document  # noqa: E402
from fabric_search._http import Response  # noqa: E402
from fabric_search.identity import OnBehalfOf, StaticTokenCredential  # noqa: E402
from fabric_search.indexes import SearchIndexClient  # noqa: E402
from fabric_search.indexes._index_client import create_commands, validate_index  # noqa: E402
from fabric_search.indexes.models import *  # noqa: E402,F401,F403
from fabric_search.models import VectorQuery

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
    profile = VectorSearchProfile
    profiles = [profile(name="p1"), profile(name="psq", compression=VectorCompression(oversampling=4)),
                profile(name="pbq", compression=VectorCompression(kind="binary", oversampling=10)),
                profile(name="pbqt", compression=VectorCompression(kind="binary", truncate_dimensions=16, oversampling=10)),
                profile(name="pdisc", compression=VectorCompression(discard_originals=True)),
                profile(name="pimg", vectorizer=AIVisionVectorizer(endpoint="https://vision.cognitiveservices.azure.com"))]
    return SearchIndex(name=kw.pop("name", "hotels"), fields=fields, vector_profiles=profiles, semantic_configurations=[
        SemanticConfiguration(name="sem", title_field="name", content_fields=["description"])], **kw)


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
    return SearchClient(None, index.name, engine=eng, vectorizer=hashing_vectorizer,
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
        r = self.client.search(None, vector_queries=[VectorQuery(vector=[0.1] * DIM, k_nearest_neighbors=20)],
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

    def test_scoring_profile_functions_and_text_weights(self):
        idx = hotel_index(scoring_profiles=[
            ScoringProfile(name="fresh", functions=[ScoringFunction(kind="freshness", field_name="renovated", boost=10,
                                                                    boosting_duration="P3650D")]),
            ScoringProfile(name="rated", functions=[ScoringFunction(kind="magnitude", field_name="rating", boost=20,
                                                                    boosting_range_start=1, boosting_range_end=5)]),
            ScoringProfile(name="tagged", functions=[ScoringFunction(kind="tag", field_name="tags", boost=50,
                                                                     tags_parameter="mytags")]),
            ScoringProfile(name="near", functions=[ScoringFunction(
                kind="distance", field_name="location", boost=50, reference_point_parameter="here", boosting_distance=50)]),
            ScoringProfile(name="nameweight", text_weights={"name": 5.0})])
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
            ScoringFunction(kind="magnitude", field_name="rating", boost=1.0, boosting_range_start=0, boosting_range_end=1)


class TestQuerySyntaxAnalyzersSynonyms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = hotel_index(syn=["s1"])
        synonyms = [SynonymMap(name="s1", synonyms=["usa, united states, america", "color => colour", "jacuzzi => spa"])]
        cls.client, cls.eng = local(cls.index, synonym_maps=synonyms)
        cls.full_client, _ = local(cls.index, synonym_maps=synonyms)

    def ids(self, q, **kw):
        c = self.full_client if kw.get("query_type") == "full" else self.client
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
        boosted = list(self.full_client.search("spa^5 OR wifi", query_type="full", top=5, select="id,description"))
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
        cmds = create_commands(self.index, None)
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
        exact = VectorQuery(vector=q, exhaustive=True, k_nearest_neighbors=2)
        hits = list(c.search(vector_queries=[exact], filter="category eq 'allowed'"))
        self.assertEqual([r["id"] for r in hits], ["near"])
        self.assertAlmostEqual(hits[0]["@search.score"], 1 / math.sqrt(1.01))
        with self.assertRaisesRegex(ValueError, "requires preFilter"):
            c.search(vector_queries=[VectorQuery(vector=q)], filter="category eq 'allowed'",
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
            got = {r["id"] for r in c.search(None, vector_queries=[VectorQuery(vector=q, k_nearest_neighbors=10, **vq)],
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
        c = SearchClient("https://x.kusto.fabric.microsoft.com", "hotels", None, database="db", engine=EventhouseEngine(conn))
        list(c.search(None, vector_queries=[VectorQuery(vector=[0.5] * DIM, k_nearest_neighbors=5)], top=5))
        csl = [q for q in conn.queries if "fvs_ranked" in q[0]][-1][0]
        self.assertIn("bitset_count_ones(binary_xor(tolong(fvs_q_vec[0])", csl)
        self.assertIn("sort by score desc, id asc | take 50", csl)       # k=5 x oversampling 10
        self.assertIn("series_cosine_similarity(fvs_q_v0, todynamic(vec))", csl)   # rescoring

    def test_filter_per_vector_query(self):
        c, eng = local()
        q = [0.2] * DIM
        res = list(c.search(None, vector_queries=[
            VectorQuery(vector=q, k_nearest_neighbors=10, filter="category eq 'Luxury'")],
            filter="category eq 'Budget'", top=10, select="id,category"))
        self.assertTrue(res and all(r["category"] == "Luxury" for r in res))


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
    def setUpClass(cls):
        cls.client, cls.eng = local(chat_model=None)

    def test_captions_and_extractive_answers(self):
        r = self.client.search("rooftop pool wifi", query_type="semantic", semantic_configuration_name="sem",
                               query_caption="extractive|highlight-true", query_answer="extractive|count-2", top=5)
        items = list(r)
        cap = items[0]["@search.captions"][0]
        self.assertIn("<em>", cap.highlights)
        ans = r.get_answers()
        self.assertTrue(ans and ans[0].key in self.eng.docs and "pool" in ans[0].text)

    def test_llm_answers_and_rewrites(self):
        c, _ = local(chat_model=fake_llm)
        r = c.search("hotel spa", query_type="semantic", query_answer="extractive", query_rewrites="generative|count-2",
                     vector_queries=[VectorQuery(text="hotel spa", k_nearest_neighbors=20)], top=5)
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
        from fabric_search.identity import wrap
        c._rt.vectorizer.cred = wrap(StaticTokenCredential("t"))
        self.assertEqual(len(list(c.search(None, vector_queries=[VectorQuery(image_url="https://x/a.png", k_nearest_neighbors=3)], top=3))), 3)
        list(c.search(None, vector_queries=[VectorQuery(image_base64=base64.b64encode(b"img").decode(),
                                                                         k_nearest_neighbors=3)], top=3))
        self.assertIn("retrieval:vectorizeImage", calls[0][0])
        self.assertEqual(calls[1][1], "application/octet-stream")


class TestKnowledgeBases(unittest.TestCase):
    def setUp(self):
        from fabric_search.knowledgebases import KnowledgeBase, KnowledgeSource
        self.conn = FakeKusto()
        self.client, self.eng = local()
        self.conn.registry.append({"kind": "index", "name": "hotels", "definition": hotel_index().to_json(), "etag": "e",
                                   "deleted": False})
        ic = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, _connection=self.conn)
        for ks in (KnowledgeSource(name="hotels-ks", description="hotel catalogue", index_name="hotels",
                                   semantic_configuration_name="sem"),
                   KnowledgeSource(name="web", kind="web", allowed_domains=["learn.microsoft.com"]),
                   KnowledgeSource(name="sp", kind="sharePoint")):
            ic.create_or_update_knowledge_source(ks)
        ic.create_or_update_knowledge_base(KnowledgeBase(name="kb", knowledge_sources=["hotels-ks", "web"],
                                                         answer_instructions="Be brief."))
        ic.create_or_update_knowledge_base(KnowledgeBase(name="kbsp", knowledge_sources=["sp"]))
        self.ic = ic

    QUESTION = "Which hotels have wifi?"

    def kb(self, name="kb", **kw):
        from fabric_search.knowledgebases import KnowledgeBaseClient
        web = lambda q, top: [{"url": "https://learn.microsoft.com/fabric", "title": "Fabric", "content": "docs"},
                              {"url": "https://evil.example.com", "title": "x", "content": "y"}]
        return KnowledgeBaseClient("https://x.kusto.fabric.microsoft.com", name, None, _connection=self.conn,
                                   search_client_factory=lambda n: self.client, chat_model=fake_llm, web_search=web, **kw)

    def test_definitions_round_trip(self):
        self.assertEqual([s.name for s in self.ic.list_knowledge_sources()], ["hotels-ks", "web", "sp"])
        self.assertEqual(self.ic.get_knowledge_base("kb").knowledge_sources, ["hotels-ks", "web"])
        self.ic.delete_knowledge_base("kbsp")
        self.assertEqual([b.name for b in self.ic.list_knowledge_bases()], ["kb"])
        with self.assertRaises(ResourceNotFoundError):
            self.kb("kbsp").retrieve(self.QUESTION)

    def test_planning_synthesis_and_web_filtering(self):
        out = self.kb().retrieve(self.QUESTION, reasoning_effort="medium", output_mode="answerSynthesis")
        types = [a["type"] for a in out.activity]
        self.assertEqual(types[0], "planning")
        self.assertIn("planning", types[1:])                             # medium: follow-up round
        self.assertEqual(types[-1], "answer")
        self.assertIn("[ref_id:0]", out.text)
        webrefs = [r for r in out.references if r.kind == "web"]
        self.assertTrue(webrefs and all("learn.microsoft.com" in r.url for r in webrefs))
        searched = {a["query"] for a in out.activity if a.get("kind") == "searchIndex"}
        self.assertTrue({"boutique hotel wifi", "hotel spa breakfast", "family beach resort"} <= searched)

    def test_streaming(self):
        events = list(self.kb().retrieve_stream([{"role": "user", "content": self.QUESTION}], reasoning_effort="low",
                                                output_mode="answerSynthesis"))
        self.assertEqual((events[0]["type"], events[-1]["type"]), ("references", "done"))
        text = "".join(e["text"] for e in events if e["type"] == "text")
        self.assertEqual(text, "Boutique hotels offer free wifi [ref_id:0].")
        self.assertEqual(events[-1]["result"].text, text)

    def test_filters_and_queries(self):
        out = self.kb().retrieve(queries=["hotel wifi"], filters={"hotels-ks": "category eq 'Luxury'"})
        rows = [r.source_data for r in out.references if r.source_name == "hotels-ks"]
        self.assertTrue(rows and all(r["category"] == "Luxury" for r in rows))
        for bad in (dict(filters={"other": "id eq 'x'"}), dict(user="x")):
            with self.assertRaises((ValueError, TypeError)):
                self.kb().retrieve(self.QUESTION, **bad)
        with self.assertRaises(ValueError):
            self.kb().retrieve([{"role": "assistant", "content": "hello"}])

    def test_remote_sharepoint_as_user(self):
        from fabric_search._http import HttpPipeline
        seen = []

        def transport(method, url, headers, body):
            seen.append((url, headers["Authorization"]))
            return Response(200, {}, json.dumps({"value": [{"hitsContainers": [{"hits": [
                {"hitId": "1", "rank": 1, "summary": "<c0>wifi</c0> policy", "resource": {
                    "name": "Policy.docx", "webUrl": "https://contoso.sharepoint.com/p"}}]}]}]}).encode())
        obo = OnBehalfOf("t", "app", credential_factory=lambda a: StaticTokenCredential("obo:" + a))
        kb = self.kb("kbsp", on_behalf_of=obo, transport=transport)
        kb._http = HttpPipeline(transport=transport)
        out = kb.retrieve(self.QUESTION, user_assertion="user-token")
        self.assertEqual(seen[0], ("https://graph.microsoft.com/v1.0/search/query", "Bearer obo:user-token"))
        self.assertEqual(out.references[0].url, "https://contoso.sharepoint.com/p")
        with self.assertRaises(ValueError):
            kb.retrieve(self.QUESTION)                                    # no user: refused


# ============================================================================ tier 4
USERS = {"tok-alice": (GUID.format(1), (GUID.format(10),)), "tok-bob": (GUID.format(2), ())}


class TestPermissionsLabelsEncryption(unittest.TestCase):
    def secured(self, **kw):
        idx = hotel_index(name="sec", sensitivity_label_field="label",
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
        labels = [SensitivityLabel(label_id="secret", allowed_principals=[GUID.format(1)])]
        return local(idx, docs, labels=labels, identity_resolver=lambda t: USERS[t], **kw)

    def visible(self, c, tok=None, **kw):
        if tok:
            kw["user_token"] = tok
        return {r["id"] for r in c.search(None, top=100, select="id", **kw)}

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
            c.get_document("h0", user_token="tok-bob")
        self.assertEqual(c.get_document("h0", user_token="tok-alice")["id"], "h0")
        with self.assertRaises(ClientAuthenticationError):
            self.visible(c, elevated_read=True)
        c2, _ = self.secured(allow_elevated_read=True)
        self.assertEqual(len(self.visible(c2, elevated_read=True)), 40)

    def test_protected_paging_stays_on_iterator(self):
        c, _ = self.secured()
        pager = c.search(None, user_token="tok-alice", top=3, page_size=1)
        pages = pager.by_page()
        self.assertEqual(len(list(next(pages))), 1)
        self.assertIsNone(pager.continuation_token)
        self.assertEqual([len(list(p)) for p in pages], [1, 1])

    def test_kql_trimming_and_rls_commands(self):
        from fabric_search._security.permissions import rls_commands
        c, _ = self.secured()
        idx = c._index()
        conn = FakeKusto()
        conn.registry.append({"kind": "index", "name": "sec", "definition": idx.to_json(), "etag": "e", "deleted": False})
        ec = SearchClient("https://x.kusto.fabric.microsoft.com", "sec", None, database="db",
                          engine=EventhouseEngine(conn), identity_resolver=lambda t: USERS[t],
                          sensitivity_labels=[SensitivityLabel(label_id="secret", allowed_principals=["all"])])
        list(ec.search(None, vector_queries=[VectorQuery(vector=[0.1] * DIM)], user_token="tok-alice"))
        csl = [q for q in conn.queries if "fvs_ranked" in q[0]][-1][0]
        self.assertIn(f'set_intersect(todynamic(userIds), dynamic(["{GUID.format(1)}", "{GUID.format(10)}", "all"]))', csl)
        self.assertIn('label in ("secret")', csl)
        cmds = rls_commands(idx, [GUID.format(5)], [GUID.format(10)], GUID.format(99), index_tables=["sec_VecIndex_v1"])
        self.assertIn("current_principal_details()['ObjectId']", cmds[0])
        self.assertIn(f"aadgroup={GUID.format(10)};{GUID.format(99)}", cmds[0])
        self.assertIn("sec_VecIndex_v1 policy row_level_security enable", cmds[2])       # vectors close first
        self.assertIn(".alter table sec policy row_level_security enable", cmds[3])

    def test_kql_bm25_average_length_over_trimmed_rows(self):
        c, _ = self.secured()
        idx = c._index()
        conn = FakeKusto()
        conn.registry.append({"kind": "index", "name": "sec", "definition": idx.to_json(), "etag": "e", "deleted": False})
        ec = SearchClient("https://x.kusto.fabric.microsoft.com", "sec", None, database="db",
                          engine=EventhouseEngine(conn), identity_resolver=lambda t: USERS[t],
                          sensitivity_labels=[SensitivityLabel(label_id="secret", allowed_principals=["all"])])
        list(ec.search("hotel wifi", user_token="tok-alice"))
        csl = [q for q in conn.queries if "fvs_ranked" in q[0]][-1][0]
        stats = [l for l in csl.splitlines() if "_stats = " in l][0]
        self.assertIn("set_intersect", stats)
        avg = [l for l in csl.splitlines() if "_avg = " in l][0]
        self.assertIn("_stats | sample 20000", avg)
        self.assertFalse([q for q in conn.queries if "summarize avg_len" in q[0]],
                         "no untrimmed average-length query when trimming applies")
        list(c.search("hotel wifi"))   # local engine still fine without trimming

    def test_graph_identity_resolution_with_obo(self):
        from fabric_search._http import HttpPipeline
        from fabric_search._security.permissions import IdentityResolver, ReadPolicy
        calls = []

        def transport(method, url, headers, body):
            calls.append((method, url, headers["Authorization"]))
            if url.endswith("/me?$select=id"):
                return Response(200, {}, json.dumps({"id": GUID.format(7)}).encode())
            return Response(200, {}, json.dumps({"value": [GUID.format(70), GUID.format(71)]}).encode())
        obo = OnBehalfOf("t", "app", credential_factory=lambda a: StaticTokenCredential("graph:" + a))
        r = IdentityResolver(HttpPipeline(transport=transport), obo)
        policy = ReadPolicy(kind="user_assertion", user="u1")
        for _ in range(2):
            self.assertEqual(r.principals(policy, True, None, hotel_index()),
                             (GUID.format(7), GUID.format(70), GUID.format(71)))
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
        idx = hotel_index(name="enc", encryption_key=EncryptionKey(key_name="k", vault_url="https://kv.vault.azure.net"),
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
        cmds = create_commands(idx, None)
        self.assertIn("secret_note:string", cmds[0])


if __name__ == "__main__":
    unittest.main(verbosity=1)
