"""Chat model client for the tier 3 features (query rewrites, answers, knowledge base planning,
answer synthesis, streaming). Azure OpenAI / Foundry chat completions with the client's Entra ID
credential; or any callable you pass as fabric_llm=:

    def my_llm(messages, *, json_mode=False, stream=False) -> str | Iterator[str]
"""
from __future__ import annotations

import json
import re
from typing import Callable, Dict, Iterator, List, Optional

from ..exceptions import HttpResponseError
from ..identity import COGNITIVE_SERVICES_SCOPE, auth_headers, cognitive_headers  # noqa: F401


class ChatModel:
    def __init__(self, http, credential, *, resource_url: Optional[str] = None, deployment_name: Optional[str] = None,
                 api_version: str = "2024-10-21", override: Optional[Callable] = None, max_tokens: int = 800):
        self.http, self.cred = http, credential
        self.resource_url, self.deployment, self.api_version = resource_url, deployment_name, api_version
        self.override, self.max_tokens = override, max_tokens

    @classmethod
    def from_params(cls, http, credential, params, override=None) -> Optional["ChatModel"]:
        """params: AzureOpenAIVectorizerParameters / FabricRerankerParameters / KnowledgeBaseAzureOpenAIModel."""
        if override is not None:
            return cls(http, credential, override=override)
        p = getattr(params, "azure_open_ai_parameters", None) or params
        if p is None or not getattr(p, "resource_url", None) or not getattr(p, "deployment_name", None):
            return None
        return cls(http, credential, resource_url=p.resource_url, deployment_name=p.deployment_name,
                   api_version=getattr(p, "api_version", None) or "2024-10-21")

    @property
    def available(self) -> bool:
        return self.override is not None or bool(self.resource_url and self.deployment)

    def _url(self) -> str:
        return (f"{self.resource_url.rstrip('/')}/openai/deployments/{self.deployment}/chat/completions"
                f"?api-version={self.api_version}")

    def complete(self, messages: List[Dict[str, str]], *, json_mode: bool = False, temperature: float = 0.0) -> str:
        if self.override is not None:
            out = self.override(messages, json_mode=json_mode, stream=False)
            return out if isinstance(out, str) else "".join(out)
        if not self.available:
            raise ValueError("no chat model configured (give a model on the knowledge base / semantic configuration, "
                             "or fabric_llm=)")
        body = {"messages": messages, "temperature": temperature, "max_tokens": self.max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = self.http.send("POST", self._url(), cognitive_headers(self.cred, self._url()), json_body=body)
        try:
            return r.json()["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise HttpResponseError(f"chat model returned an unreadable answer: {e}") from e

    def complete_json(self, messages: List[Dict[str, str]]) -> dict:
        raw = self.complete(messages, json_mode=True)
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            return json.loads(m.group(0) if m else raw)
        except ValueError as e:
            raise HttpResponseError(f"chat model did not return JSON: {raw[:200]}") from e

    def stream(self, messages: List[Dict[str, str]], *, temperature: float = 0.0) -> Iterator[str]:
        if self.override is not None:
            out = self.override(messages, json_mode=False, stream=True)
            if isinstance(out, str):
                yield out
            else:
                yield from out
            return
        body = {"messages": messages, "temperature": temperature, "max_tokens": self.max_tokens, "stream": True}
        for line in self.http.send_stream("POST", self._url(), cognitive_headers(self.cred, self._url()), body):
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                ch = json.loads(data).get("choices") or []
            except ValueError:
                continue
            if ch:
                delta = (ch[0].get("delta") or {}).get("content")
                if delta:
                    yield delta
