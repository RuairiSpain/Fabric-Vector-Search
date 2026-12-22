"""Knowledge bases: what they search, and what retrieve() returns."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..indexes.models import _Model, _choice
from ..models import _Result

REASONING_EFFORTS = ("minimal", "low", "medium")
OUTPUT_MODES = ("extractiveData", "answerSynthesis")


class KnowledgeSource(_Model):
    """One place a knowledge base searches.

    kind            needs
    "searchIndex"   index_name; semantic_configuration_name, source_fields (fields to return)
    "sharePoint"    nothing; Microsoft Graph search as the user, so retrieve() needs user_assertion=.
                    filter_expression ('Path:"https://contoso.sharepoint.com/sites/hr"'), resource_metadata, entity_types
    "web"           nothing; calls the web_search= function of the client. allowed_domains, blocked_domains

    description tells the planning model what the source holds."""

    def __init__(self, *, name: str, kind: str = "searchIndex", description: Optional[str] = None,
                 index_name: Optional[str] = None, semantic_configuration_name: Optional[str] = None,
                 source_fields: Sequence[str] = (), filter_expression: Optional[str] = None,
                 resource_metadata: Sequence[str] = (), entity_types: Sequence[str] = ("driveItem", "listItem"),
                 allowed_domains: Sequence[str] = (), blocked_domains: Sequence[str] = ()):
        _choice("knowledge source kind", kind, ("searchIndex", "sharePoint", "web"))
        if (kind == "searchIndex") != bool(index_name):
            raise ValueError("index_name is needed for a searchIndex knowledge source, and only there")
        super().__init__(name=name, kind=kind, description=description, index_name=index_name,
                         semantic_configuration_name=semantic_configuration_name)
        if kind == "searchIndex":
            self.source_fields = list(source_fields)
        elif kind == "sharePoint":
            self.filter_expression, self.resource_metadata = filter_expression, list(resource_metadata)
            self.entity_types = list(entity_types)
        else:
            self.allowed_domains, self.blocked_domains = list(allowed_domains), list(blocked_domains)


class AzureOpenAIChatModel(_Model):
    """The chat deployment that plans searches and writes answers."""

    def __init__(self, *, endpoint: str, deployment: str, api_version: str = "2024-10-21"):
        super().__init__(endpoint=endpoint, deployment=deployment, api_version=api_version)


class KnowledgeBase(_Model):
    """reasoning_effort  "minimal": search for the question as it is
                      "low": the chat model plans up to 3 searches from the conversation
                      "medium": up to 5 searches, then a second round for what is missing
    output_mode       "extractiveData": the passages as JSON
                      "answerSynthesis": an answer that cites them as [ref_id:N]"""

    def __init__(self, *, name: str, knowledge_sources: Sequence[str], reasoning_effort: str = "minimal",
                 output_mode: str = "extractiveData", chat_model: Optional[AzureOpenAIChatModel] = None,
                 retrieval_instructions: Optional[str] = None, answer_instructions: Optional[str] = None,
                 description: Optional[str] = None):
        super().__init__(name=name, knowledge_sources=list(knowledge_sources),
                         reasoning_effort=_choice("reasoning_effort", reasoning_effort, REASONING_EFFORTS),
                         output_mode=_choice("output_mode", output_mode, OUTPUT_MODES), chat_model=chat_model,
                         retrieval_instructions=retrieval_instructions, answer_instructions=answer_instructions,
                         description=description)


class RetrievalReference(_Result):
    """A passage the answer can cite as [ref_id:<id>]. key: document key in the index; url: SharePoint or web."""

    def __init__(self, *, id: str, source_name: str, kind: str, key: Optional[str] = None,  # noqa: A002
                 url: Optional[str] = None, title: Optional[str] = None, score: Optional[float] = None,
                 reranker_score: Optional[float] = None, source_data: Optional[Dict[str, Any]] = None):
        self.id, self.source_name, self.kind, self.key, self.url, self.title = id, source_name, kind, key, url, title
        self.score, self.reranker_score, self.source_data = score, reranker_score, source_data


class RetrievalResult(_Result):
    """text: the answer, or the passages as JSON. activity: one dict per planning, search and answer step."""

    def __init__(self, *, text: str, references: List[RetrievalReference], activity: List[Dict[str, Any]]):
        self.text, self.references, self.activity = text, references, activity


__all__ = ["KnowledgeBase", "KnowledgeSource", "AzureOpenAIChatModel", "RetrievalResult", "RetrievalReference"]
