"""Facets, highlights, scoring profiles, Lucene syntax, analyzers, synonyms, suggestions, complex fields and
compressed vectors. Runs offline; with an Eventhouse the search calls are the same.

    python samples/relevance.py"""
import os
import random
import sys

sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "src")]
from fabric_search import SearchClient, VectorQuery                                             # noqa: E402
from fabric_search.indexes import (ComplexField, ScoringFunction, ScoringProfile, SearchableField,  # noqa: E402
                                   SearchIndex, SearchSuggester, SimpleField, SynonymMap, VectorCompression,
                                   VectorField, VectorSearchProfile)

DIM = 16
rnd = random.Random(0)
index = SearchIndex(
    name="hotels",
    fields=[SimpleField(name="id", type="Edm.String", key=True),
            SearchableField(name="name"),
            SearchableField(name="description", analyzer_name="en.lucene", synonym_map_names=["travel"]),
            SimpleField(name="category", type="Edm.String", filterable=True, facetable=True),
            SimpleField(name="rating", type="Edm.Double", filterable=True, facetable=True, sortable=True),
            ComplexField(name="address", fields=[SearchableField(name="city", filterable=True, facetable=True)]),
            ComplexField(name="rooms", collection=True, fields=[
                SimpleField(name="type", type="Edm.String", filterable=True, facetable=True),
                SimpleField(name="rate", type="Edm.Double", filterable=True)]),
            VectorField(name="vector", dimensions=DIM)],
    vector_profiles=[VectorSearchProfile(compression=VectorCompression(kind="scalar"))],
    scoring_profiles=[ScoringProfile(name="top-rated", text_weights={"name": 2.0}, functions=[ScoringFunction(
        kind="magnitude", field_name="rating", boost=3, boosting_range_start=1, boosting_range_end=5)])],
    suggesters=[SearchSuggester(name="names", source_fields=["name", "description"])])

docs = [{"id": str(i), "name": f"{['Grand', 'Budget', 'Royal'][i % 3]} Hotel {i}",
         "description": ["Rooftop pool and free wifi in the united states.", "Family resort; kids running club.",
                         "Historic inn with colour murals and a spa."][i % 3],
         "category": ["Luxury", "Budget", "Boutique"][i % 3], "rating": 1 + i % 5,
         "address": {"city": ["Madrid", "Paris", "Seattle"][i % 3]},
         "rooms": [{"type": "Suite" if i % 2 else "Standard", "rate": 80 + 20 * (i % 6)}],
         "vector": [rnd.gauss(0, 1) for _ in range(DIM)]} for i in range(60)]
client = SearchClient.from_documents(index, docs, synonym_maps=[
    SynonymMap(name="travel", synonyms=["usa, united states", "color => colour"])])


def names(*args, **kwargs):
    return [doc["name"] for doc in client.search(*args, **kwargs)]


results = client.search("pool", facets=["category", "rating,interval:2", "address/city"], highlight_fields="description",
                        include_total_count=True, top=3)
for doc in results:
    print(doc["name"], doc["@search.highlights"])
print("facets:", results.get_facets())
print("lucene:", names('description:"free wifi" AND NOT name:budget', query_type="full", top=3))
print("stemming, 'runs' finds 'running':", len(names("runs")))
print("synonyms, 'usa' finds 'united states':", len(names("usa")))
print("scoring profile:", names("hotel", scoring_profile="top-rated", top=3))
print("complex filter:", len(names(filter="rooms/any(r: r/type eq 'Suite' and r/rate lt 150)")))
print("suggest:", client.suggest("roo", "names", select=["id", "name"], top=2))
print("autocomplete:", client.autocomplete("histo", "names"))
print("compressed vectors:", names(vector_queries=[VectorQuery(vector=docs[7]["vector"], oversampling=8)], top=3))
