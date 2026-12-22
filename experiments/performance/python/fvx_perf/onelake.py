"""OneLake helpers for Fabric Python notebooks.

delta-rs / object_store talk to OneLake through its ADLS Gen2-compatible endpoint. Two settings
matter: a bearer token for the `storage` audience, and `use_fabric_endpoint` so URLs on
*.dfs.fabric.microsoft.com are accepted. The token comes from notebookutils, which caches and
renews it; DeltaRsIO asks for fresh options on every table open, so long builds do not fail
when a token expires.
"""
from __future__ import annotations

from typing import Optional

ONELAKE_HOST = "onelake.dfs.fabric.microsoft.com"


def tables_uri(workspace: str, lakehouse: str, schema: Optional[str] = None, host: str = ONELAKE_HOST) -> str:
    """abfss URI of a Lakehouse Tables folder.

    Prefer GUIDs (workspace id, lakehouse id): they never change and need no escaping.
    With names, pass the lakehouse name without '.Lakehouse'. For schema-enabled lakehouses
    pass schema='dbo' (or your schema).
    """
    item = lakehouse if _is_guid(lakehouse) or lakehouse.endswith(".Lakehouse") else f"{lakehouse}.Lakehouse"
    base = f"abfss://{workspace}@{host}/{item}/Tables"
    return f"{base}/{schema}" if schema else base


def _is_guid(s: str) -> bool:
    import re
    return bool(re.fullmatch(r"[0-9a-fA-F]{8}-([0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", s or ""))


def fabric_storage_options() -> dict:
    """storage_options for delta-rs inside Fabric (token for the 'storage' audience)."""
    try:
        import notebookutils  # type: ignore
    except ImportError:  # pragma: no cover - outside Fabric
        try:
            from notebookutils import mssparkutils as notebookutils  # type: ignore
        except ImportError as e:
            raise RuntimeError("Not in a Fabric notebook: pass storage_options=... (e.g. a token or "
                               "{'use_azure_cli': 'true', 'use_fabric_endpoint': 'true'})") from e
    return {"bearer_token": notebookutils.credentials.getToken("storage"), "use_fabric_endpoint": "true"}


def current_context() -> dict:
    """Workspace / default lakehouse ids of the running notebook, when Fabric exposes them."""
    try:
        import notebookutils  # type: ignore
        ctx = dict(notebookutils.runtime.context)
    except Exception:
        return {}
    keys = ("currentWorkspaceId", "currentWorkspaceName", "defaultLakehouseId", "defaultLakehouseName",
            "defaultLakehouseWorkspaceId")
    return {k: ctx.get(k) for k in keys if ctx.get(k)}
