"""Feature registry for the Azure AI Search features beyond tier 1, with the tier that
delivered each one and how it is implemented on Fabric. One place drives the feature-matrix
doc (docs/12, a test keeps them in sync) and the errors for the few things that stay out of
scope (NOT_SUPPORTED).

Tier 2  relevance and index features: facets, highlights, scoring profiles, full Lucene syntax,
        synonyms, suggesters, analyzers, compression, truncation, skillsets, data sources,
        per-query filters, complex fields, captions
Tier 3  agentic and multimodal: answers, query rewrites, speller, image queries, knowledge base
        planning, answer synthesis, streaming, non-index knowledge sources, MCP endpoint
Tier 4  security: document-level permission trimming, sensitivity labels, customer-managed keys
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, Tuple

from .exceptions import PreviewFeatureNotAvailable

# feature -> (tier, how it is implemented on Fabric)
FEATURES: Dict[str, Tuple[int, str]] = {
    # ---- tier 2
    "facets": (2, "value, interval (numeric and date) and range facets; KQL summarize in the same request (batch)."),
    "highlight_fields": (2, "client-side fragments from the analyzed query terms; custom pre/post tags."),
    "scoring_profile": (2, "text weights inside BM25; freshness, magnitude, distance and tag functions on the ranked window."),
    "scoring_parameters": (2, "name-value1,value2 parameters for distance and tag functions."),
    "query_type=full": (2, "Lucene syntax: fields, boolean operators, phrases with slop, fuzzy, wildcard, regex, boosts."),
    "synonym_maps": (2, "Solr-format synonym maps in the registry; expanded per field at query time."),
    "suggesters": (2, "prefix matching on the suggester source fields (has_prefix)."),
    "suggest": (2, "documents whose source fields contain words starting with the typed text; fuzzy optional."),
    "autocomplete": (2, "oneTerm, twoTerms and oneTermWithContext completions ranked by document frequency."),
    "analyzers": (2, "built-in and custom analyzers run in the SDK; analyzed tokens stored in hidden columns."),
    "vector_compression": (2, "int8 scalar and binary quantization with oversampling and full-precision rescoring."),
    "truncation_dimension": (2, "Matryoshka truncation of the quantized vectors (originals kept for rescoring)."),
    "skillsets": (2, "split, Azure OpenAI embedding, web API, shaper, merge and conditional skills; index projections."),
    "data_sources": (2, "OneLake files, Lakehouse Delta tables, ADLS Gen2, Blob, Eventhouse tables, inline records."),
    "per_query_filter": (2, "filter_override on each vector query."),
    "complex_fields": (2, "dynamic columns; paths and any/all lambdas in filters; searchable sub-fields."),
    "fast_rerankers": (2, "in-process feature, ONNX cross-encoder and cascade rerankers with a score cache; "
                          "replaces the LLM judge's network call (docs/16)."),
    "semantic_captions": (2, "extractive captions from the semantic content fields, with highlights."),
    "semantic_reranking": (2, "semantic reranking via the configured reranker or a callable."),
    "vectorizable_text_query": (2, "query text vectorization via the configured vectorizer or a callable."),
    "sdk_indexer_pipeline": (2, "in-process ingestion into an atomic LocalEngine target."),
    # ---- tier 3
    "semantic_answers": (3, "extractive answers; a chat model extracts the span when one is configured."),
    "query_rewrites": (3, "generative rewrites from a chat model, fused with RRF across text and vector legs."),
    "query_speller": (3, "lexicon speller over the index vocabulary (edit distance 2)."),
    "vectorizable_image_query": (3, "image URL / base64 queries through AI Vision, Foundry (AML) or web API vectorizers."),
    "knowledge_base_retrieval": (3, "knowledge base retrieval with source references."),
    "knowledge_base_planning": (3, "low / medium reasoning effort: a chat model plans sub-queries (medium adds a follow-up round)."),
    "knowledge_base_answer_synthesis": (3, "answerSynthesis output with [ref_id:N] citations."),
    "knowledge_base_streaming": (3, "retrieve_stream yields activity, references and answer deltas."),
    "knowledge_sources_non_index": (3, "remote SharePoint (Graph search as the user), web (your search callable), "
                                       "indexed OneLake / Blob (generated index, skillset and indexer)."),
    "mcp_endpoint": (3, "Model Context Protocol tools/list and tools/call on /knowledgebases/{name}/mcp."),
    # ---- tier 4
    "permission_filter": (4, "userIds / groupIds (/ rbacScope) trimming from the user's Graph identity; Eventhouse RLS helper."),
    "sensitivity_labels": (4, "label field + label policy (who may read each label) trimming."),
    "encryption_key": (4, "client-side AES-256-GCM for retrievable-only fields; data key wrapped by Key Vault."),
}

# what stays out of scope, with the recommended path
NOT_SUPPORTED: Dict[str, Tuple[int, str]] = {
    "cognitive_skill": (2, "built-in Azure AI services skills (OCR, entity recognition, translation...) are not run by "
                           "the SDK; call them from a WebApiSkill or a Fabric notebook."),
    "rbac_scope": (4, "rbacScope permission fields need fabric_rbac_scope_resolver= (token -> list of scopes)."),
}

# The tier registry describes implementation history, not runtime availability.
PREVIEW_OPT_IN = {name: FEATURES[name][0] for name in (
    "scoring_profile", "scoring_parameters", "query_type=full", "semantic_reranking", "semantic_captions", "semantic_answers",
    "query_rewrites", "query_speller", "vectorizable_text_query", "vectorizable_image_query",
    "fast_rerankers", "skillsets", "data_sources", "sdk_indexer_pipeline", "knowledge_base_retrieval",
    "knowledge_base_planning", "knowledge_base_answer_synthesis", "knowledge_base_streaming",
    "knowledge_sources_non_index", "mcp_endpoint",
)}

FEATURE_AVAILABILITY = {name: ("opt-in" if name in PREVIEW_OPT_IN else "supported") for name in FEATURES}
FEATURE_AVAILABILITY.update(cognitive_skill="unavailable", rbac_scope="supported")

_PIPELINE_EXECUTION = dict.fromkeys(("sdk_indexer_pipeline", "data_sources", "skillsets"), "unavailable")
# Backend qualifiers are authoritative overrides of the unqualified feature-family inventory.
FEATURE_AVAILABILITY_BY_BACKEND = MappingProxyType({
    "local": MappingProxyType({feature: FEATURE_AVAILABILITY[feature] for feature in _PIPELINE_EXECUTION}),
    "eventhouse": MappingProxyType(_PIPELINE_EXECUTION),
    "hosted": MappingProxyType(_PIPELINE_EXECUTION),
})


def stub(feature: str, detail: str = ""):
    tier, hint = NOT_SUPPORTED.get(feature) or FEATURES[feature]
    raise PreviewFeatureNotAvailable(feature, tier, (detail + " " if detail else "") + hint)


def reject_unsupported(kwargs: Dict[str, Any], mapping: Dict[str, str]) -> None:
    for name, feature in mapping.items():
        val = kwargs.get(name)
        if val not in (None, False, [], (), "", {}):
            stub(feature)
