"""Tier 2 tour: facets, highlights, scoring profiles, Lucene syntax, analyzers, synonyms,
suggest / autocomplete, complex fields and compression - runs locally, no Fabric needed.

    FABRIC_VECSEARCH_ENABLE_PREVIEW=1 python samples/sdk_tier2_relevance.py

On Fabric, build the same SearchIndex with SearchIndexClient(<eventhouse>, cred, database=...)
and use SearchClient(<eventhouse>, "hotels", cred, database=...): the calls below do not change."""
import os
import random
import sys

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "python"),
                os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")]
from fabric_vecsearch.preview.documents import SearchClient, LocalEngine            # noqa: E402
from fabric_vecsearch.preview.documents.indexes.models import *                      # noqa: E402,F403
from fabric_vecsearch.preview.documents.models import VectorizedQuery                # noqa: E402

DIM = 16
rnd = random.Random(0)
index = SearchIndex(
    name="hotels",
    fields=[SimpleField(name="id", type="Edm.String", key=True, filterable=True),
            SearchableField(name="name"),
            SearchableField(name="description", analyzer_name="en.lucene", synonym_map_names=["travel"]),
            SimpleField(name="category", type="Edm.String", filterable=True, facetable=True),
            SimpleField(name="rating", type="Edm.Double", filterable=True, facetable=True, sortable=True),
            ComplexField(name="address", fields=[SearchableField(name="city", filterable=True, facetable=True)]),
            ComplexField(name="rooms", collection=True, fields=[
                SimpleField(name="type", type="Edm.String", filterable=True, facetable=True),
                SimpleField(name="rate", type="Edm.Double", filterable=True)]),
            SearchField(name="vec", type="Collection(Edm.Single)", vector_search_dimensions=DIM,
                        vector_search_profile_name="compressed")],
    vector_search=VectorSearch(
        profiles=[VectorSearchProfile(name="compressed", algorithm_configuration_name="ivf", compression_name="sq")],
        algorithms=[HnswAlgorithmConfiguration(name="ivf")],
        compressions=[ScalarQuantizationCompression(compression_name="sq")]),
    scoring_profiles=[ScoringProfile(name="top-rated", text_weights=TextWeights(weights={"name": 2.0}),
                                     functions=[MagnitudeScoringFunction(field_name="rating", boost=3,
                                         parameters=MagnitudeScoringParameters(boosting_range_start=1, boosting_range_end=5))])],
    suggesters=[SearchSuggester(name="sg", source_fields=["name", "description"])])

docs = [{"id": str(i), "name": f"{['Grand', 'Budget', 'Royal'][i % 3]} Hotel {i}",
         "description": ["Rooftop pool and free wifi in the united states.", "Family resort; kids running club.",
                         "Historic inn with colour murals and a spa."][i % 3],
         "category": ["Luxury", "Budget", "Boutique"][i % 3], "rating": 1 + i % 5,
         "address": {"city": ["Madrid", "Paris", "Seattle"][i % 3]},
         "rooms": [{"type": "Suite" if i % 2 else "Standard", "rate": 80 + 20 * (i % 6)}],
         "vec": [rnd.gauss(0, 1) for _ in range(DIM)]} for i in range(60)]
engine = LocalEngine(index, docs, synonym_maps=[SynonymMap(name="travel", synonyms=["usa, united states", "color => colour"])])
client = SearchClient("memory://", "hotels", None, fabric_engine=engine)

r = client.search("pool", facets=["category", "rating,interval:2", "address/city"], highlight_fields="description",
                  include_total_count=True, top=3)
for doc in r:
    print(doc["name"], doc["@search.highlights"])
print("facets:", r.get_facets())
print("lucene:", [d["name"] for d in client.search('description:"free wifi" AND NOT name:budget', query_type="full", top=3)])
print("stemming (runs ~ running):", len(list(client.search("runs", top=50))))
print("synonyms (usa -> united states):", len(list(client.search("usa", top=50))))
print("scoring profile:", [(d["name"], d["rating"]) for d in client.search("hotel", scoring_profile="top-rated", top=3)])
print("complex filter:", len(list(client.search(None, filter="rooms/any(r: r/type eq 'Suite' and r/rate lt 150)", top=50))))
print("suggest:", client.suggest("roo", "sg", select=["id", "name"]))
print("autocomplete:", client.autocomplete("histo", "sg"))
print("compressed vector search:", [d["id"] for d in client.search(
    None, vector_queries=[VectorizedQuery(vector=docs[7]["vec"], k_nearest_neighbors=3, oversampling=8)], top=3)])
