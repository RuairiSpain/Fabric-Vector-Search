"""Exceptions. Names and shapes follow azure.core.exceptions so that existing
`except HttpResponseError` / `except ResourceNotFoundError` blocks keep working.
If azure-core is installed, these classes subclass the azure-core ones, so code that
catches the azure.core types catches these too."""
from __future__ import annotations

import re
from typing import Optional

try:  # optional: make `except azure.core.exceptions.X` work unchanged
    from azure.core import exceptions as _az  # type: ignore
    _Base, _NotFound, _Exists, _Auth = (_az.HttpResponseError, _az.ResourceNotFoundError,
                                        _az.ResourceExistsError, _az.ClientAuthenticationError)
    _HAS_AZURE_CORE = True
except Exception:  # pragma: no cover - depends on environment
    _HAS_AZURE_CORE = False

    class _Base(Exception):
        pass

    class _NotFound(_Base):
        pass

    class _Exists(_Base):
        pass

    class _Auth(_Base):
        pass


def _init(self, message: str, status_code: Optional[int], error_code: Optional[str], request_id: Optional[str]):
    Exception.__init__(self, message)
    self.message = message
    self.status_code = status_code
    self.error_code = error_code
    self.request_id = request_id
    self.reason = error_code
    self.response = None
    self.error = None


class HttpResponseError(_Base):
    """The service returned an error. status_code, error_code and request_id are set when known."""

    def __init__(self, message: str = "", status_code: Optional[int] = None, error_code: Optional[str] = None,
                 request_id: Optional[str] = None, **_):
        _init(self, message, status_code, error_code, request_id)

    def __str__(self):
        parts = [self.message]
        if self.status_code:
            parts.append(f"(HTTP {self.status_code}")
            parts[-1] += f", {self.error_code})" if self.error_code else ")"
        if self.request_id:
            parts.append(f"request id {self.request_id}")
        return " ".join(parts)


class ResourceNotFoundError(HttpResponseError, _NotFound):
    pass


class ResourceExistsError(HttpResponseError, _Exists):
    pass


class ClientAuthenticationError(HttpResponseError, _Auth):
    pass


class ServiceRequestError(HttpResponseError):
    """The request never reached the service (DNS, TLS, connection reset) after all retries."""


class EventhouseQueryError(HttpResponseError):
    """An Eventhouse response did not confirm a complete query."""


class RequestEntityTooLargeError(HttpResponseError):
    pass


def missing_table(error: HttpResponseError, table: str) -> bool:
    """Recognize resolution of this table only, not generic 400/404 or partial query failures."""
    if type(error) is not HttpResponseError or error.status_code != 400:
        return False
    return bool(re.search(r"\bfailed to resolve (?:table|table or column expression) '"
                          + re.escape(table) + r"'", error.message, re.IGNORECASE))


class PreviewFeatureNotAvailable(NotImplementedError):
    """A feature is disabled by the supported profile or unavailable on the current backend.

    `.feature` and `.tier` identify the capability; the tier is not a support guarantee."""

    def __init__(self, feature: str, tier: int, detail: str = "", *, opt_in_required: bool = False):
        self.feature, self.tier = feature, tier
        status = "disabled in the supported profile" if opt_in_required else "not available in fabric_vecsearch.preview.documents yet"
        msg = f"'{feature}' is {status} (roadmap tier {tier}; see docs/12-sdk-feature-matrix.md)."
        super().__init__(msg + (" " + detail if detail else ""))
