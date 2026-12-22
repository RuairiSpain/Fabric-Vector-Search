"""Capability checks for the optional Eventhouse sidecar and the standalone source query."""
from __future__ import annotations


def indexed_core():
    from fabric_vecindex import kql
    from fabric_vecindex.stores import eventhouse

    confirm = getattr(eventhouse, "confirmed_active_state", None)
    if not (callable(confirm) and callable(getattr(kql, "current_assignments", None))):
        from .documents._errors import PreviewFeatureNotAvailable
        raise PreviewFeatureNotAvailable(
            "indexed Eventhouse vector search", 2,
            "The loaded fabric_vecindex lacks confirmed state and source revision support. "
            "Use a core with both capabilities, or explicitly request exhaustive search.")
    return kql, confirm


class IncompatibleGeneration(ValueError):
    """An active generation cannot be used by the bound vector query."""


def check_generation(dim, metric, *, query_metric, query_dim=None):
    if type(dim) is not int or dim < 1 or (query_dim is not None and dim != query_dim) or metric != query_metric:
        raise IncompatibleGeneration("the active Eventhouse generation dimension or metric does not match the query; "
                                     "rebuild the generation or explicitly request exhaustive search")


def current_source_rows(table, key, fields, *, ids=None, project=False):
    from fabric_vecindex import kql

    helper = getattr(kql, "current_source_rows", None)
    if callable(helper):
        return helper(table, key, fields, ids=ids, project=project)
    # The frozen core wheel predates this helper. Keep the same revision and ambiguity checks.
    fields = tuple(fields)
    used = set(fields)

    def alias(suffix):
        name = "fvs_rev_" + suffix
        while name in used:
            name += "_"
        used.add(name)
        return name

    left, right, at, stamp, rows, latest, unstamped, valid = map(
        alias, ("left", "key", "at", "stamp", "rows", "latest", "unstamped", "valid"))
    src = table if ids is None else f"{table} | where tostring({key}) in ({ids})"
    select = ", ".join(kql._q(f) for f in dict.fromkeys(fields)) + ", " if project else ""
    sourced = f"{src} | project {select}{at} = ingestion_time()" if project else f"{src} | extend {at} = ingestion_time()"
    statements = [
        f"let fvs_source_rows = {sourced};",
        f"let fvs_source_revisions = fvs_source_rows | project {right} = tostring({key}), {stamp} = {at}"
        f" | where isnotempty({right}) | summarize {rows} = count() by {right}, {stamp}"
        f" | summarize arg_max({stamp}, {rows}), {latest} = sum({rows}),"
        f" {unstamped} = sumif({rows}, isnull({stamp})) by {right};",
        f"let fvs_current = fvs_source_rows | extend {left} = tostring({key})"
        f" | join kind=inner (fvs_source_revisions) on $left.{left} == $right.{right}"
        f" | where {latest} == 1 or {unstamped} > 0 or {at} == {stamp}"
        f" | extend {valid} = {latest} == 1 or ({rows} == 1 and {unstamped} == 0)"
        f" | project-away {left}, {right}, {stamp}, {rows}, {latest}, {unstamped};",
        f"let fvs_source = fvs_current | where {valid} | project-away {valid};",
    ]
    return statements, at, valid
