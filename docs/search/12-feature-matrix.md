# 12. Feature matrix

**EH**, **Spark** and **Memory** are search execution backends, not data source kinds: EH is an Eventhouse index,
Spark is a Lakehouse index read by `SparkEngine`, and Memory is the in-process `LocalEngine` used by
`SearchClient.from_documents`. The ingestion table below lists source kinds. `DeltaLakehouseStore` is another
current Lakehouse vector-index store, used through `VectorIndexManager` rather than as a `SearchClient` engine.
The last column names the tests that cover the feature; `tests/test_docs.py` checks that they exist.
The tests use a simulated Eventhouse, real Spark with Delta tables, and in-memory data. **No feature has been run
against a live Eventhouse, Fabric workspace or Foundry project yet.**

## Search

| Feature | EH | Spark | Memory | Tests |
|---|---|---|---|---|
| Keyword search (BM25) | ✓ | ✓ | ✓ | `test_restricted_bm25_aggregate_budget_precedes_render`, `test_bm25_statistics_ignore_hidden_documents`, `test_keyword_index_refresh` |
| Vector search, approximate index | ✓ | ✓ | ✓ | `test_ivf_query_shape_parameters_and_parsing`, `test_search_agrees_with_the_local_engine` |
| Exact vector search | ✓ | ✓ | ✓ | `test_no_index_yet_uses_exact`, `test_lists_probed_fully_equal_exact_search` |
| Cosine, Euclidean and dot-product metrics, several vector fields | ✓ | one field | ✓ | `test_vector_legs_use_their_own_field_and_metric` |
| Hybrid search with weighted fusion | ✓ | ✓ | ✓ | `test_hybrid_rrf`, `test_prefilter_hybrid_and_escaping`, `test_rrf` |
| Text to vector by the index's vectorizer | ✓ | ✓ | ✓ | `test_vectorizable_text_query_uses_vectorizer` |
| Image queries | ✓ | ✓ | ✓ | `test_image_queries_through_ai_vision` |
| Filter per vector query, similarity thresholds | ✓ | ✓ | ✓ | `test_filter_per_vector_query`, `test_prefilter_and_threshold` |
| preFilter, postFilter, strictPostFilter | ✓ | ✓ | ✓ | `test_filtered_recall`, `test_probes_more_lists_until_the_filter_leaves_enough_rows` |
| OData filters: comparisons, logic, lambdas, complex fields, geography | ✓ | ✓ | ✓ | `test_agrees_with_python_evaluation`, `test_collections_complex_fields_and_dates`, `test_complex_fields_filters_search_and_select` |
| Simple and full Lucene syntax | ✓ | terms, phrases, prefixes | ✓ | `test_full_lucene_syntax`, `test_simple_syntax_operators`, `test_keyword_predicate` |
| Sorting | ✓ | ✓ | ✓ | `test_order_by`, `test_ordered_browse_pages_match_single_window` |
| Paging, continuation tokens, counts | ✓ | ✓ | ✓ | `test_paging_one_search_then_lookups_and_continuation`, `test_mixed_writes_change_the_count` |
| One result per group | ✓ | ✓ | ✓ | `test_build_and_search_with_the_saved_defaults` |
| Facets | ✓ | – | ✓ | `test_value_interval_range_and_collection_facets`, `test_facets_on_vector_search_count_the_window` |
| Highlights | ✓ | ✓ | ✓ | `test_highlights` |
| Suggest and autocomplete | ✓ | – | ✓ | `test_suggest_and_autocomplete` |
| Speller | ✓ | – | ✓ | `test_speller` |
| Values from users in filters (`odata()`) | ✓ | ✓ | ✓ | `test_odata_quotes_values` |
| Search defaults of the index | ✓ | ✓ | ✓ | `test_default_mode_of_the_index` |

## Relevance

| Feature | EH | Spark | Memory | Tests |
|---|---|---|---|---|
| Semantic ranking | ✓ | ✓ | ✓ | `test_semantic_rerank` |
| Feature, ONNX, cascade, chat and Web API rerankers | ✓ | ✓ | ✓ | `test_feature_reranker_needs_no_network`, `test_batches_feeds_and_scales`, `test_windows_shrink_and_survivors_lead`, `test_web_api_parallel_and_trimmed_through_parameters` |
| Score cache, parallel calls, early exit | ✓ | ✓ | ✓ | `test_cache_scores_only_misses`, `test_parallel_score_keeps_order`, `test_early_exit_skips_expensive_stage` |
| Training the feature reranker | ✓ | ✓ | ✓ | `test_fit_learns_from_labels` |
| Scoring profiles | ✓ | functions only | ✓ | `test_scoring_profile_functions_and_text_weights` |
| Captions and answers | ✓ | ✓ | ✓ | `test_captions_and_extractive_answers`, `test_llm_answers_and_rewrites` |
| Query rewrites | ✓ | ✓ | ✓ | `test_llm_answers_and_rewrites`, `test_keyword_rewrite_count_and_facets_cover_distinct_full_matches` |
| Analyzers, stemming, synonyms | ✓ | ✓ | ✓ | `test_stemming_and_synonyms` |
| Quality reports | ✓ | ✓ | ✓ | `test_relevance_report`, `test_report_ignores_search_defaults`, `test_filtered_recall` |

## Indexes and ingestion

| Feature | Tests |
|---|---|
| Create, update, read, list and delete indexes | `test_create_get_list_delete`, `test_update_that_does_not_fit_the_documents` |
| Index over an existing table from a few options | `test_index_definition`, `test_index_and_clients` |
| Aliases, environment variables, `.env` files | `test_alias_files_resolve`, `test_per_alias_variables_override_the_file`, `test_env_file` |
| Build with an atomic swap | `test_documents_are_complete_before_the_swap`, `test_refused_swap_keeps_the_live_table`, `test_unknown_outcome_drops_nothing`, `test_one_build_at_a_time` |
| Embeddings reused for unchanged text | `test_a_rebuild_removes_deleted_rows_and_embeds_only_changed_text`, `test_another_embedding_model_reuses_nothing` |
| Lakehouse, Eventhouse, OneLake file, Blob, ADLS and inline sources | `test_lakehouse_table_reader`, `test_large_eventhouse_table_is_read_in_slices`, `test_onelake_files`, `test_blob_records_get_keys_from_their_position` |
| Text from HTML, Word, PowerPoint, PDF; JSON and CSV records; field mappings | `test_onelake_files`, `test_formats_and_mapping_functions` |
| Split, embedding, Web API and Python skills | `test_split_text`, `test_azure_openai_answers_are_matched_by_index`, `test_web_api_skill`, `test_python_skill` |
| Build as a Fabric job | `test_poller`, `test_failed_job_and_timeout` |
| Append documents, delete documents | `test_replacements_fail_before_write_and_explicit_append_normalises`, `test_upload_normalises_merge_delete` |
| Scalar and binary compression, truncation, rescoring | `test_scalar_binary_truncation_rescoring`, `test_compressed_kql`, `test_compressed_exhaustive_scores_originals_and_discard_rejects` |
| Training, incremental indexing, automatic retraining | `test_reindex_warm_starts_from_previous_centroids`, `test_new_topic_triggers_reindex`, `test_maintain_reports_collapsed_duplicates` |
| Definitions saved by version 0.3 | `test_indexes`, `test_other_objects` |
| Async clients | `test_every_public_method_has_an_async_twin`, `test_async_search` |

## Knowledge bases

| Feature | Tests |
|---|---|
| Retrieval with references | `test_minimal_retrieve` |
| Planning, cited answers, web sources | `test_planning_synthesis_and_web_filtering` |
| Streaming | `test_streaming` |
| SharePoint as the user | `test_remote_sharepoint_as_user` |

## Security

| Feature | Tests |
|---|---|
| Agent mode (`user_id=`) with groups from Microsoft Graph | `test_groups_from_microsoft_graph_with_the_application_identity`, `test_eventhouse_receives_the_filter_and_no_user_credential` |
| Delegated mode (`user_token=`, `user_assertion=`) | `test_user_token_sends_every_query_as_the_user`, `test_user_assertion_is_exchanged` |
| No fallback to the application | `test_missing_user_never_falls_back_to_the_application`, `test_rejected_user_token_is_not_retried_as_the_application`, `test_user_is_checked_before_the_question_reaches_a_model` |
| Permission fields | `test_trimming_by_user_group_all_and_labels`, `test_kql_trimming_and_rls_commands`, `test_count_is_trimmed` |
| Row-level security | `test_enable_and_disable`, `test_row_level_security_covers_every_moment`, `test_policy_that_cannot_be_set_fails_closed`, `test_update_policy_is_refused_before_any_change` |
| Sensitivity labels | `test_trimming_by_user_group_all_and_labels`, `test_unlabeled_deny` |
| Client-side encryption and key rotation | `test_client_side_encryption`, `test_rewrap_rewraps_every_key`, `test_eventhouse_data_key_rotation_only_appends_and_keeps_legacy_values_readable` |
| Approved destinations only | `test_kusto_approval_and_generic_audience_are_separate_operator_decisions`, `test_custom_skill_origin_and_audience_contract`, `test_settings_from_the_environment_do_not_approve_a_host` |

## Not available

| Feature | Instead |
|---|---|
| Replacing or merging single documents in an Eventhouse | `build_index`; an Eventhouse has no atomic replacement of a row |
| Refreshing only the rows changed since the last build | every build reads the source; embeddings of unchanged text are reused |
| Deleting old data keys | they stay; see [Identity and security](06-identity-and-security.md#client-side-encryption) |
| Built-in OCR, translation and entity skills | a `@skill` function that calls the service you choose |
| Shaper, Merge and Conditional skills, custom projections | a `@skill` function |
| HTTP search server, MCP endpoint, connections to Azure AI Search | removed; see [Migration](13-migration.md) |
