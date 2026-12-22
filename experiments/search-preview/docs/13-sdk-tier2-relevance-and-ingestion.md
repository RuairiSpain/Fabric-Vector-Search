# 13. Tier 2: relevance, index and ingestion features

Everything here uses the Azure AI Search SDK names. Code written for `azure.search.documents`
runs unchanged once the import and endpoint are switched (docs/08). Each section says what runs
where, so you know the cost.

To run the full-syntax, scoring profile, captions or SDK pipeline examples, set
`FABRIC_VECSEARCH_ENABLE_PREVIEW=1` before client/app construction. See the
[runtime matrix](12-sdk-feature-matrix.md) for operations that remain available by default.

## Facets

```python
r = client.search("hotel", facets=["category,count:5,sort:-count", "rating,interval:1",
                                   "price,values:100|200|300", "renovated,interval:year", "address/city", "tags"],
                  include_total_count=True)
for f, buckets in r.get_facets().items():
    print(f, buckets)       # [{"value": "Luxury", "count": 12}, ...] or [{"from": 100, "to": 200, "count": 7}, ...]
```

- **Kinds:** value facets (`count`, `sort` = count, -count, value or -value), numeric intervals,
  date intervals (minute to year), and ranges (`values:a|b|c`). Collections and complex sub-fields
  (`address/city`, `rooms/type`) work too. A facetable field is required, as in AI Search.
- **Scope:** text-only and browse queries facet every matching document. Vector and hybrid
  queries facet the ranked window, or the window plus all text matches with
  `hybrid_search=HybridSearch(count_and_facet_mode="countAllResults")`.
- **Cost:** facets travel in the same Eventhouse request as the search (a KQL batch: one extra
  `summarize` per facet). Collection facets count documents, not elements.

## Highlights

`highlight_fields="description,name-3"` (the `-3` is the maximum number of fragments), with
`highlight_pre_tag` and `highlight_post_tag`. Fragments are built on the client from the returned
text. Matching uses the analyzed query terms, so stems, synonyms and prefixes are highlighted
too. No extra round trip is needed: the fields are fetched with the page.

## Scoring profiles

```python
ScoringProfile(name="boost", text_weights=TextWeights(weights={"title": 3.0}),
               functions=[FreshnessScoringFunction(field_name="published", boost=2,
                              parameters=FreshnessScoringParameters(boosting_duration="P30D")),
                          MagnitudeScoringFunction(field_name="rating", boost=3,
                              parameters=MagnitudeScoringParameters(boosting_range_start=1, boosting_range_end=5)),
                          DistanceScoringFunction(field_name="location", boost=4,
                              parameters=DistanceScoringParameters(reference_point_parameter="here", boosting_distance=10)),
                          TagScoringFunction(field_name="tags", boost=5, parameters=TagScoringParameters(tags_parameter="mytags"))],
               function_aggregation="sum")
client.search("hotel", scoring_profile="boost", scoring_parameters=["here--3.70,40.42", "mytags-spa,pool"])
```

- **Text weights** run inside the BM25 query, as one per-field score per weight group.
- **Functions** multiply each result's fused score by `1 + aggregate((boost - 1) × interpolation)`.
  Interpolation can be linear, constant, quadratic or logarithmic. They are applied to a ranked
  window of 200 results (`fabric_scoring_window=`), which costs one narrow fetch of the function
  fields.
- `default_scoring_profile` on the index applies when no profile is named.

## Query syntax: simple and full (Lucene)

| Syntax | Example | Notes |
|---|---|---|
| simple | `wifi +pool -smoking "rooftop pool" bout*` | `+` AND, `|` OR, `-` NOT, phrases, prefix |
| full | `title:hotel AND (pool OR spa^3) NOT smoking` | fields, boolean operators, grouping, boosts |
| full | `"rooftop pool"~3`, `boutiqe~1`, `b?utique`, `/bou.ique/` | phrase slop, fuzzy, wildcard, regex |

- The query becomes a KQL predicate built from `has`, `has_prefix` and RE2 regular expressions.
  RE2 is linear time, so a regex cannot cause catastrophic backtracking. BM25 then scores the
  analyzed terms with their boosts.
- Prefix matches score as constants, like Lucene.
- Wildcard and regex terms are not analyzed, as in AI Search. Use them on fields with the
  standard analyzer.
- **One deliberate difference:** in simple syntax, `-term` always excludes the term. AI Search
  reads `a -b` with `searchMode=any` as `a OR NOT b`, which matches almost every document.
- `search.ismatch('query', 'fields', 'full', 'all')` works inside filters.

## Analyzers and normalisation

- **Built-in analyzers:** `standard.lucene` (default), `standardasciifolding.lucene`, `keyword`,
  `simple`, `stop`, `whitespace`, `pattern`, `en.lucene` / `en.microsoft` (Porter stemming), and
  `es.*`, `fr.*`, `de.*`, `pt.*`, `it.*`, `nl.*` (stop words and light stemming).
- **Custom analyzers:** `CustomAnalyzer(tokenizer_name, token_filters, char_filters)` with these
  components:
  - tokenizers: standard, classic, whitespace, keyword, letter, lowercase, pattern, edgeNGram,
    nGram, uax_url_email and path_hierarchy;
  - filters: lowercase, asciifolding, stopwords, stemmer, porter_stem, edgeNGram, nGram, length,
    truncate, trim, unique, reverse, elision, apostrophe and word_delimiter;
  - char filters: html_strip, mapping and pattern_replace.
- **How it is stored:** analysis runs in the SDK at upload. For each searchable field with a
  non-default analyzer (and every searchable sub-field of a complex type), the SDK writes a hidden
  column `fvs_t_<path>` holding the analyzed tokens. Queries are analyzed with the field's search
  analyzer and matched against that column. Eventhouse needs no plug-ins.
- **Keeping analysis consistent:** documents loaded by other tools (Spark, pipelines) must go
  through `upload_documents` or `prepare_document()` so the hidden columns are filled in.
- `SearchIndexClient.analyze_text()` runs the exact analyzer used by indexing and queries.

## Synonym maps

```python
index_client.create_synonym_map(SynonymMap(name="travel", synonyms=["usa, united states, america", "colour => color"]))
SearchableField(name="description", analyzer_name="en.lucene", synonym_map_names=["travel"])
```

- Synonym maps use the Solr format and are stored in the registry table.
- They are expanded at query time, per field, so changing a map needs no re-index.
- Multi-word synonyms become phrases.

## Suggesters, suggest and autocomplete

```python
SearchIndex(..., suggesters=[SearchSuggester(name="sg", source_fields=["name", "city"])])
client.suggest("bouti", "sg", select=["id", "name"], top=5, use_fuzzy_matching=True,
               highlight_pre_tag="<b>", highlight_post_tag="</b>")
client.autocomplete("rooftop p", "sg", mode="twoTerms")   # oneTerm | twoTerms | oneTermWithContext
```

- Suggest returns documents whose source fields contain a word that starts with the typed text.
- Autocomplete ranks completions by document frequency over up to 200 matching documents.
- Both are a single `has_prefix` query. Add a filter on a low-cardinality field when the index
  is very large.

## Vector compression and truncation

```python
VectorSearchProfile(name="p", algorithm_configuration_name="ivf", compression_name="bq")
BinaryQuantizationCompression(compression_name="bq", truncation_dimension=512,
                              rescoring_options=RescoringOptions(default_oversampling=10))
ScalarQuantizationCompression(compression_name="sq")                       # int8
ScalarQuantizationCompression(compression_name="small", rescoring_options=RescoringOptions(
    enable_rescoring=False, rescore_storage_method="discardOriginals"))      # codes only
```

| Option | Stored per vector (1536-d) | Candidate scoring | Typical use |
|---|---|---|---|
| none (Vector16) | ~3 KB | full precision | default |
| int8 scalar | ~1.5 KB codes + originals | `series_cosine_similarity` on int8 | 2× smaller scan, near-exact |
| binary | 192 B codes + originals | Hamming (`bitset_count_ones(binary_xor())`) | 16× smaller scan, rescoring required |
| binary + truncation 512 | 64 B | Hamming on 512 dims | Matryoshka models (text-embedding-3) |
| discardOriginals | codes only | codes only | storage first, recall second |

- Candidates are restricted to the probed IVF lists when an e-means index exists.
- The top `k × oversampling` candidates are rescored with the originals.
- Per query, `VectorizedQuery(..., oversampling=20)` overrides the oversampling.
- `discardOriginals` skips the IVF index, because there are no full vectors to cluster.

## Per-query filters

`VectorizedQuery(..., filter_override="category eq 'Luxury'")` gives one vector query its own
filter. The request `filter` still applies to the other legs and to text search.

## Complex fields

```python
ComplexField(name="address", fields=[SearchableField(name="city", filterable=True, facetable=True)])
ComplexField(name="rooms", collection=True, fields=[SimpleField(name="type", type="Edm.String", filterable=True),
                                                     SimpleField(name="rate", type="Edm.Double", filterable=True)])
client.search(None, filter="address/city eq 'Paris' and rooms/any(r: r/type eq 'Suite' and r/rate lt 200)",
              select="id,address/city,rooms/type")
```

- Complex fields are stored as `dynamic` columns.
- Filters support paths, `any` and `all` lambdas (correlated conditions use KQL `mv-apply`),
  `geo.distance` and `geo.intersects`.
- Simple collections use set functions such as `set_has_element` and `set_intersect`, with no
  `mv-apply` needed.
- Searchable sub-fields are indexed through hidden columns.
- `select` can name sub-fields.

## Semantic captions

`query_type="semantic", query_caption="extractive|highlight-true"` adds `@search.captions` to
each result: the best passage from the semantic content fields, with highlighted terms. Captions
are computed on the client from the page documents, at no extra model cost.

## Data sources, skillsets and indexers (the SDK pipeline)

```python
# client_for_index resolves each declared destination to a SearchClient using a persistent-in-process
# LocalEngine instance for that destination. The Eventhouse connection below stores metadata only.
ixc = SearchIndexerClient(eventhouse_uri, ManagedIdentityCredential(), database="VectorsDB",
                          fabric_search_client_factory=client_for_index)
ixc.create_or_update_data_source_connection(SearchIndexerDataSourceConnection(
    name="policies", type="onelake", connection_string="workspace=<ws id>;item=<lakehouse id>",
    container=SearchIndexerDataContainer(name="policies")))                    # Files/policies
ixc.create_or_update_skillset(SearchIndexerSkillset(name="chunk-embed", skills=[
    SplitSkill(inputs=[InputFieldMappingEntry(name="text", source="/document/content")],
               outputs=[OutputFieldMappingEntry(name="textItems", target_name="pages")],
               maximum_page_length=2000, page_overlap_length=200),
    AzureOpenAIEmbeddingSkill(context="/document/pages/*", resource_url=aoai, deployment_name="text-embedding-3-large",
                              dimensions=1024, inputs=[InputFieldMappingEntry(name="text", source="/document/pages/*")],
                              outputs=[OutputFieldMappingEntry(name="embedding", target_name="vector")])],
    index_projection=SearchIndexerIndexProjection(selectors=[SearchIndexerIndexProjectionSelector(
        target_index_name="chunks", parent_key_field_name="parent_id", source_context="/document/pages/*",
        mappings=[InputFieldMappingEntry(name="chunk", source="/document/pages/*"),
                  InputFieldMappingEntry(name="vector", source="/document/pages/*/vector"),
                  InputFieldMappingEntry(name="title", source="/document/metadata_storage_name")])])))
ixc.create_or_update_indexer(SearchIndexer(name="policies-ix", target_index_name="chunks",
                                           data_source_name="policies", skillset_name="chunk-embed"))
ixc.run_indexer("policies-ix")                  # incremental; schedule it in a Fabric notebook
print(ixc.get_indexer_status("policies-ix").last_result)
```

| Data source `type` | Reads | Change detection | Deletion detection |
|---|---|---|---|
| `onelake` | Lakehouse `Files/<folder>` over the OneLake DFS API | reread by default; optional last-modified cursor | — |
| `adlsgen2`, `azureblob` | Public-cloud DFS/Blob account origin (Entra ID; keys and SAS are refused) | reread by default; optional last-modified cursor | — |
| `fabricLakehouseTable` | Delta rows from a trusted `fabric_delta_reader(workspace, item, table)` callback | high-water-mark column | soft-delete column |
| `fabricEventhouseTable` | KQL table (optional `container.query` where clause) | high-water-mark column | soft-delete column |
| `fabricInline` | records passed in code (notebooks, tests) | high-water-mark column | soft-delete column |

- **Supported files:**
  - extracted as text: txt, md, csv, json, xml, log, yaml, html, htm, docx and pptx;
  - pdf with `pypdf` installed.
- **Parsing modes:** `default`, `json`, `jsonArray`, `jsonLines` and `delimitedText`.
- **Skills:**
  - `SplitSkill` (pages or sentences, overlap, token units);
  - `AzureOpenAIEmbeddingSkill` (batched 16 per call);
  - `WebApiSkill` (the custom skill contract);
  - `ShaperSkill`, `MergeSkill` and `ConditionalSkill`.
- **Custom-skill destinations:** in operator code, pass
  `fabric_allowed_skill_destinations={"https://skills.example.com": "api://your-skill"}` to
  `SearchIndexerClient`. Approve one exact HTTPS origin (port 443) and one exact audience per
  origin, or `None` for no SDK token. This opt-in authorizes sending inputs to any path on that
  origin; only approve APIs that may receive those inputs. Do not populate it from registry
  definitions or user input. HTTP redirects are not followed.
- **Trusted readers:** the built-in SDK does not give Storage tokens to native Delta transports,
  whose redirects and secondary reads it cannot govern. Use an Eventhouse shortcut or supply a
  trusted Delta callback with its own credentials and egress policy. Existing `fabric_kusto_factory`
  and `fabric_embedder` callbacks likewise own their authentication and egress.
- **Not run by the SDK:** built-in Azure AI services skills (OCR, entities, translation). Call them
  from a `WebApiSkill`.
- **Index projections:** each parent produces one document per chunk. When a document shrinks or
  is soft-deleted, its stale chunks are deleted. A malformed or omitted skill response is a
  failure, not an empty projection. Web API skills must return each requested record ID exactly
  once with all declared outputs; Azure embeddings must return each requested input index exactly
  once. Custom embedders return one valid vector per nonblank input in request order. An explicit
  empty projection collection is allowed; a missing collection or unresolved mapped vector is
  not. An explicit `null` is supported for an optional no-vector field. Non-null projected
  vectors must match the destination field's dimensions and metric: zero is valid for Euclidean
  but not cosine; an object, including `{}`, is not a vector or a null. All replacement writes
  for a row must be acknowledged before its stale children are deleted, and its cleanup must
  finish before later writes. This preserves action order even if a later parent reuses a child
  key. A failed cleanup can leave both old and new children until replay; replacement and
  cleanup are not a transaction.
- **Field mappings** support `base64Encode`, `base64Decode`, `urlEncode`, `urlDecode`,
  `extractTokenAtPosition` and `jsonArrayToStringCollection`. Set the document key through
  source fields or initial field mappings, not enrichment output mappings; this keeps the
  revision-order check bound to the key actually written.
- **Keys:** files without a key get `base64url(metadata_storage_path)`, as in AI Search.
- **Status and history:** stored in the registry. `get_indexer_status()` returns
  `IndexerExecutionResult` records with counts, errors, warnings and tracking states.
  Any failed source read, mapping, skill, stale-child cleanup, or document action leaves the
  prior checkpoint unchanged. `max_failed_items` can permit processing healthy rows, not
  checkpointing past a failed record. A run can already have written some items; retries replay
  the range. Failure counts are per source row (plus a reader failure), not per projected chunk.
  Unsupported file types are an explicit exclusion; unreadable or malformed supported files
  and missing PDF support fail the run.
- **Cursor contract:** high-water columns must have one comparable type (numbers or consistently
  formatted, sortable strings) and all changes first visible after a run must have a value
  strictly greater than that run's maximum. Use a stable read of the source; late arrivals,
  equal marks, and physical file deletions are not discovered by high-water tracking. If those
  guarantees cannot be made, omit the row change policy and reread. Set
  `parameters={"configuration": {"fabric_file_last_modified_tracking": True}}` only if a serialized
  publisher can meet the same strict rule over file listings and their timestamp precision.
  Neither rereading nor reset infers source hard deletes; use soft deletes or reconcile the target.
  Tracked row sources are buffered and sorted by the normalized mark before writes; use a bounded
  source read. Every row in a tracked Delta read, including soft deletes, must have a non-null,
  nonblank mark; the run refuses the read before writes or filtering if one is missing.
  Multiple eligible revisions for the same mapped document key require distinguishable marks;
  tied marks across different keys are allowed. A Delta reread without a change policy requires
  a snapshot with unique mapped keys.
- **Binding and serialization:** only in-process `LocalEngine` targets are admitted, including
  every projection target. Direct Eventhouse and hosted targets are refused before processing.
  The checkpoint binds the source/processing configuration and each local target generation;
  legacy records without a binding are reread. A source/schema/generation change requires
  reconciliation and explicit reset. When replacing the source at the same coordinates, change
  the operator's `fabric_source_generation` configuration value before reconciliation/reset.
  Keep definitions and source generation stable and serialize run/reset, overlapping target
  writers, and metadata edits externally across processes. A process-local run/reset guard and
  an exact ETag-and-payload readback are not CAS. An indeterminate commit raises and blocks the
  same client from further checkpoint writes; reconcile the registry, source and target before
  opening another client. A `LocalEngine` is not a durable document store across restarts.
- **Reset:** `reset_indexer` clears the tracking state. For an opted-in SDK pipeline,
  `reset_indexer(name, fabric_clear_cache=True)` switches to a new embedding cache generation
  after the reset is acknowledged. Old entries are never reused, even if writing fresh entries
  fails. The SDK does not drop cache tables. Fabric jobs manage their own cache.
- **Indexer cache (embedding reuse, 0.5.0a1):** `SearchIndexer(..., cache=SearchIndexerCache())` (the
  AI Search property name). Each chunk is fingerprinted (skill, endpoint, deployment, model, dimensions,
  exact text) and its vector kept in `<indexer>_embcache`, or `SearchIndexerCache(fabric_table=...)`.
  After a reset that preserves the same binding, unchanged chunks reuse stored vectors and only
  changed text reaches the model. A new processing/target/cache configuration or an unproven
  generation (including legacy checkpoints) starts a fresh namespace. Unconfirmed publication
  can increase embedding calls but cannot revive an older namespace. Skills run once per batch of 50 rows
  (`parameters={"configuration": {"fabric_rows_per_batch": 50}}`), so cache lookups and embedding calls
  are batched across rows; identical chunks in a batch are embedded once. New cache entries
  are published only after a clean run with acknowledged writes and cleanup, and only for
  vectors used in validated destination fields. Without declared skill `dimensions`, cached
  vectors do not set the expected width for fresh responses. If a cached response fails
  enrichment (`ValueError`) or destination validation, the row is recomputed once without cache
  reuse before any write; this recovery applies only to skillsets without a `WebApiSkill`. If a
  skillset contains any `WebApiSkill`, wherever it is listed, none of its embedding skills read
  the cache, so no cache-triggered retry occurs: that retry reruns the whole row, including an
  earlier custom skill, and a custom skill's rejection is not a vector-validation result. There is
  no contract that custom skills are safe to call additional times (beyond the existing resend of
  each row once to isolate a batch failure, and run replay). The cost is fresh embedding calls for
  mixed skillsets; their validated vectors can still be published, and skillsets with only
  built-in skills keep cache reuse. Custom skill record errors and HTTP, transport, authentication or throttling errors
  are never retried without the cache; they fail the row with their original error and preserve
  the checkpoint. A failed run leaves the cache unchanged. Publication is best effort, in requests bounded by
  the streaming-ingest byte and record limits (including worst-case gzip overhead); a failed request
  or an entry too large for one request is skipped with a warning while other entries publish, and
  this does not invalidate confirmed document writes.
  Run results report
  `fabric_embeddings_created` and `fabric_embeddings_reused`. `storage_connection_string` is accepted for
  compatibility; the cache always lives in the indexer's KQL database.
- **Fabric job indexers** (`fabric_workspace_id` + `fabric_item_id`) still start the root
  package's notebooks through the Fabric REST API.
