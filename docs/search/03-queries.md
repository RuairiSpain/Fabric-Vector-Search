# 3. Queries

```python
results = client.search("rooftop pool", filter="category eq 'Luxury' and rating ge 4", top=10)
for doc in results:
    print(doc["@search.score"], doc["title"])
```

Results are dictionaries with the selected fields plus `@search.score`, `@search.reranker_score`,
`@search.highlights` and `@search.captions`. `search()` reads the index definition, checks the arguments and finds out
who the user is, so mistakes in those raise at once. The search itself runs when you iterate, or call `by_page()`,
`get_count()`, `get_facets()` or `get_answers()`.

## Search modes

| Call | Runs |
|---|---|
| `client.search("text")` | the mode of the index's `search_defaults`, else keyword search |
| `client.search("text", mode="hybrid")` | keyword and vector search, fused with reciprocal rank fusion (k = 60) |
| `client.search("text", mode="vector")` | vector search; the index's vectorizer embeds the text |
| `client.search("text", mode="keyword")` | BM25 (k1 = 1.2, b = 0.75) |
| `client.search(filter="...")` | no ranking: every document that matches the filter |

Add `semantic=True` to rerank the results; see [Relevance](04-relevance.md).

For full control, pass your own vector queries. Text and vector queries in one call are fused:

```python
from fabric_search import VectorQuery

client.search("rooftop pool", vector_queries=[
    VectorQuery(vector=embedding, fields="description_vector", k_nearest_neighbors=100, weight=2.0),
    VectorQuery(image_url="https://contoso.com/pool.jpg", fields="photo_vector", k_nearest_neighbors=50)])
```

| `VectorQuery` argument | Meaning |
|---|---|
| `vector`, `text`, `image_url`, `image_base64` | exactly one; text and images need a vectorizer on the field's profile |
| `fields` | the vector field, or several separated by commas |
| `k_nearest_neighbors` | results this query contributes, 1 to 1,000 |
| `weight` | its share in the fusion |
| `filter` | a filter for this query only |
| `min_similarity`, `min_score` | drop weak matches |
| `exhaustive` | compare with every row |
| `effort` | `fast`, `balanced` or `accurate`; `nprobe` sets the number of clusters directly |
| `oversampling` | candidates per result on compressed fields |
| `query_rewrites` | also search for rewritten versions of the text |

`text_weight` sets the share of keyword search, and `max_text_recall` how many keyword matches enter the fusion.

## Filters

Filters use the OData language of Azure AI Search. Fields need `filterable=True`.

```text
category eq 'news' and year ge 2024
not (status eq 'draft') or rating gt 4.5
published_at ge 2026-01-01T00:00:00Z and author ne null
search.in(region, 'emea,apac')
tags/any(t: t eq 'pool')
address/city eq 'Madrid' and rooms/any(r: r/type eq 'Suite' and r/rate lt 200)
geo.distance(location, geography'POINT(-3.70 40.42)') lt 10
search.ismatch('rooftop pool', 'description', 'full', 'all')
```

- Insert values from users with `odata`, which quotes them:
  `filter=odata("category eq {c} and year ge {y}", c=category, y=2024)` (from `fabric_search`). In a filter that you
  write by hand, a quote inside a string is `''`.
- Values are escaped for KQL and field names are checked against the index, so a filter cannot run other commands. It can still select any document the caller may read: do not build
  *permission* rules from filter text that a user or a model wrote. Use [permission fields](06-identity-and-security.md).
- A comparison with a missing value is false, except `ne`, which is true. Test for it with `eq null` and `ne null`.

**Filters with vector search.** `vector_filter_mode` sets the order of the two steps:

| Mode | Runs | Returns |
|---|---|---|
| `preFilter` (default) | the filter inside the vector search; more clusters are read when it is selective, and small filtered sets are compared exactly | the full number of results when enough documents match |
| `postFilter` | the filter over a larger set of nearest neighbours | sometimes fewer |
| `strictPostFilter` | the filter over the final results | often fewer |

Permission rules always run first, whatever the mode.

## Sorting, paging and counts

```python
results = client.search("*", filter="price lt 200", order_by=["rating desc", "name"], top=100, include_total_count=True)
print(results.get_count())
for page in results.by_page():
    print([doc["name"] for doc in page])
```

- `order_by` takes sortable fields and `search.score()`. A search with text sorts its best `max_window` matches
  (1,000 by default); a browse (`"*"` or no text) sorts every match.
- `skip + top` cannot exceed `max_window`. Use a filter to reach further.
- The first page holds the whole ranked list, so later pages only look up documents. `results.continuation_token`
  resumes with the same client object: `client.search(...).by_page(token)`. Searches that depend on a user do not
  give tokens; keep the iterator.
- `group_by="parent_id"` keeps the best result for each value, for example one chunk per article.

## Facets and highlights

```python
results = client.search("hotel", include_total_count=True,
                        facets=["category,count:5,sort:-count", "rating,interval:1", "price,values:100|200|300",
                                "renovated,interval:year", "address/city"],
                        highlight_fields="description,name-3")
print(results.get_facets()["category"])          # [{"value": "Luxury", "count": 12}, ...]
```

- Facet kinds: values, numeric intervals, date intervals (minute to year) and ranges. Fields need `facetable=True`.
- Keyword searches count every match. Vector and hybrid searches count the ranked window;
  `count_and_facet_mode="countAllResults"` adds all keyword matches.
- `name-3` limits the number of highlights. `highlight_pre_tag` and `highlight_post_tag` replace `<em>`.

## Lucene syntax

| `query_type` | Example |
|---|---|
| `simple` (default) | `wifi +pool -smoking "rooftop pool" bout*` |
| `full` | `title:hotel AND (pool OR spa^3) NOT smoking` |
| `full` | `"rooftop pool"~3`, `boutiqe~1`, `b?utique`, `/bou.ique/` |

- `search_mode="all"` requires every word; the default is any word. `search_fields` limits the fields.
- In simple syntax `-word` always excludes the word.
- Fuzzy matches allow one edit in an Eventhouse, two in memory.
- Wildcards and regular expressions match the stored terms and are not analyzed.

### Long texts

On an index with permission fields or sensitivity labels, the text of one search may expand to at most 64 terms and 512
clauses in an Eventhouse. Synonyms, query rewrites and `search.ismatch` filters count too. A longer text raises
`ValueError` before the search runs. Shorten a pasted text first, let a [knowledge base](05-knowledge-bases.md) with
`reasoning_effort="low"` plan the searches, or use `mode="vector"`, which has no such limit.

## Suggestions and autocomplete

```python
client.suggest("bouti", "names", select=["id", "name"], top=5, use_fuzzy_matching=True)
client.autocomplete("rooftop p", "names", mode="twoTerms")
```

They read the fields of a `SearchSuggester(name="names", source_fields=["name"])`. `suggest` returns documents,
`autocomplete` returns completions (`oneTerm`, `twoTerms`, `oneTermWithContext`).

`query_speller="lexicon"` corrects words that the index does not contain. It is refused on searches that depend on
a user, because the word list comes from all documents.

## Other reads

```python
client.get_document("42", selected_fields=["title"])
client.get_document_count()
```

`results.get_debug_info()` returns the time of each stage and the index versions, and with
`search(..., debug=True)` the KQL that ran (not on searches that depend on a user).
