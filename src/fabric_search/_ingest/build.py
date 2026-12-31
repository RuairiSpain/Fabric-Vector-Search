"""Builds the documents of an index from its data source and replaces the index in one step.

    read -> field mappings -> skills -> documents -> a new table next to the live one -> checks -> swap

Searches use the previous documents until the swap. A build that fails leaves them in place."""
from __future__ import annotations

import json
import struct
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..exceptions import FeatureNotSupportedError, HttpResponseError
from ..indexes.models import SearchIndex
from ..models import IndexBuildResult
from .embedding_cache import publish
from .reader import apply_field_mappings, file_key
from .skills import SkillRunner, _float32_vector

ROWS_PER_BATCH = 50
CACHE_FLUSH_SIZE = 500                         # new embeddings held in memory before they are cached
MAX_ERRORS = 100
TABLE_MARK = "fabric-search documents"         # docstring of the tables that the SDK created


class BuildFailed(Exception):
    """The build stopped; the index still serves its previous documents."""


def check_data_source(index: SearchIndex) -> None:
    """Every configuration error that can be found without reading the source."""
    ds = index.data_source
    if ds is None:
        raise ValueError(f"index {index.name!r} has no data_source; set SearchIndex.data_source or use "
                         "SearchClient.upload_documents()")
    if index.source_table:
        raise FeatureNotSupportedError("build_index() for an index over an existing table",
                                       "The SDK never replaces a table that it did not create (source_table).")
    names = {f.name for f in index.fields}
    parent = ds.parent_key_field
    if parent is not None and (parent not in names or parent == index.key_field.name):
        raise ValueError("parent_key_field must be a field of the index other than its key")
    if parent is not None and ds.split is None:
        raise ValueError("parent_key_field needs a SplitSkill in the data source")


def _vector_values(doc: dict, index: SearchIndex) -> set:
    """Check the vectors of a document. Returns them as tuples."""
    from .._engines.engine import _prepare_vector
    out = set()
    for f in index.vector_fields():
        value = doc.get(f.name)
        if value is None:
            continue
        if isinstance(value, (str, bytes, dict)):
            raise ValueError(f"invalid vector for field {f.name}")
        _, metric, _ = _prepare_vector(index, f, value)
        if metric == "cosine" and not any(x for x, in struct.iter_unpack("=f", _float32_vector(value))):
            raise ValueError(f"{f.name}: cosine vector is zero in float32")
        out.add(tuple(value))
    return out


class _Documents:
    """Turns source records into index documents."""

    def __init__(self, index: SearchIndex, runner: SkillRunner):
        self.index, self.source, self.runner = index, index.data_source, runner
        self.fields = {f.name for f in index.fields}
        self.key = index.key_field.name

    def _finish(self, key: str, records: List[dict]):
        split, parent = self.source.split is not None, self.source.parent_key_field
        docs, valid = [], set()
        for n, r in enumerate(records):
            doc = {k: v for k, v in r.items() if k in self.fields}
            doc[self.key] = f"{key}_{n}" if split else key
            if parent:
                doc[parent] = key
            valid |= _vector_values(doc, self.index)
            docs.append(doc)
        return docs, valid

    def _one(self, key, result):
        records, created, reused = result
        docs, valid = self._finish(key, records)
        return docs, {fp: v for fp, v in created.items() if tuple(v) in valid}

    def batch(self, rows: List[tuple]) -> List[tuple]:
        """rows: (key, record). Returns (key, documents, new embeddings, error) for each."""
        try:
            results = self.runner.run([r for _, r in rows])
            return [(k, *self._one(k, res), None) for (k, _), res in zip(rows, results)]
        except Exception:  # noqa: BLE001 - find out which rows fail
            return [self._isolated(k, r) for k, r in rows]

    def _isolated(self, key, record):
        reused = []
        try:
            result = self.runner.run([record])[0]
            reused = result[2]
            return (key, *self._one(key, result), None)
        except Exception as first:  # noqa: BLE001 - reported for this row
            if isinstance(first, ValueError) and (reused or self.runner.read_cache and self.runner.cache is not None):
                try:                                    # a stored vector may not fit this index any more
                    return (key, *self._one(key, self.runner.run([record], use_cache=False)[0]), None)
                except Exception as e:  # noqa: BLE001
                    first = e
            return key, [], {}, f"{type(first).__name__}: {first}"


def run_build(index: SearchIndex, reader, runner: SkillRunner, target, *, cache=None, allow_empty: bool = False,
              rows_per_batch: int = ROWS_PER_BATCH) -> IndexBuildResult:
    """target: begin(), write(documents), finish(count, allow_empty) and abandon()."""
    started = datetime.now(timezone.utc).isoformat()
    ds, key_name = index.data_source, index.key_field.name
    warnings: List[str] = reader.warnings
    errors: List[dict] = []
    failed = rows = written = 0
    seen: set = set()
    new_embeddings: Dict[str, list] = {}
    documents = _Documents(index, runner)
    status = "failed"

    def fail(key, message):
        nonlocal failed
        failed += 1
        if len(errors) < MAX_ERRORS:
            errors.append({"key": key, "message": message})
        if ds.max_failed_items != -1 and failed > ds.max_failed_items:
            raise BuildFailed(f"{failed} source rows failed (max_failed_items={ds.max_failed_items})")

    cache_warnings: List[str] = []

    def flush_cache():
        if new_embeddings and cache is not None:
            publish(cache, new_embeddings, cache_warnings)
        new_embeddings.clear()

    def process(group):
        nonlocal written
        ready = []
        for record in group:
            try:
                record = apply_field_mappings(record, ds.field_mappings)
                key = record.get(key_name)
                key = str(key) if key not in (None, "") else file_key(record)
                if not key:
                    raise ValueError(f"the record has no value for the key field {key_name!r}")
            except Exception as e:  # noqa: BLE001 - reported for this row
                fail(record.get(key_name), f"{type(e).__name__}: {e}")
                continue
            ready.append((key, record))
        out = []
        for key, docs, created, error in documents.batch(ready) if ready else ():
            if error is not None:
                fail(key, error)
                continue
            for d in docs:
                if d[key_name] in seen:
                    raise BuildFailed(f"two source rows give the same document key {d[key_name]!r}; keys must be unique")
                seen.add(d[key_name])
            out += docs
            new_embeddings.update(created)
        if len(new_embeddings) >= CACHE_FLUSH_SIZE:
            flush_cache()
        if out:
            target.write(out)
            written += len(out)

    try:
        target.begin()
        group = []
        try:
            records = iter(reader.read())
            while True:
                try:
                    record = next(records)
                except StopIteration:
                    break
                except Exception as e:
                    raise BuildFailed(f"reading the source failed: {type(e).__name__}: {e}") from e
                rows += 1
                group.append(record)
                if len(group) >= rows_per_batch:
                    process(group)
                    group = []
            if group:
                process(group)
            target.finish(written, allow_empty)
            status = "success"
        except BaseException:
            target.abandon(warnings)
            raise
    except BuildFailed as e:
        errors.insert(0, {"key": None, "message": str(e)})
    except HttpResponseError as e:
        errors.insert(0, {"key": None, "message": f"{type(e).__name__}: {e}"})
    flush_cache()                                      # paid for, so kept even when the build failed
    warnings += target.warnings
    warnings += dict.fromkeys(cache_warnings)          # after the swap warnings, so they are never crowded out
    return IndexBuildResult(status=status, row_count=rows, document_count=written if status == "success" else 0,
                            failed_count=failed, errors=errors[:MAX_ERRORS], warnings=warnings[:MAX_ERRORS],
                            embeddings_created=runner.embeddings_created, embeddings_reused=runner.embeddings_reused,
                            start_time=started, end_time=datetime.now(timezone.utc).isoformat())


# =========================================================================== targets
class LocalTarget:
    """The in-memory engine."""

    def __init__(self, engine):
        self.engine, self.warnings, self.rows = engine, [], []

    def begin(self):
        self.rows = []

    def write(self, documents):
        self.rows += documents

    def finish(self, count: int, allow_empty: bool):
        if not count and self.engine.docs and not allow_empty:
            raise BuildFailed("the source has no rows but the index has documents (allow_empty=True to empty it)")
        self.engine.replace_documents(self.rows)

    def abandon(self, warnings):
        self.rows = []


class EventhouseTarget:
    """Loads a new table and renames it into place. `.rename tables` changes both names in one transaction."""

    def __init__(self, conn, index: SearchIndex, cipher=None, definition_etag=None):
        self.conn, self.index, self.cipher = conn, index, cipher
        self.id = uuid.uuid4().hex[:12]
        self.staging = f"{index.table}_build_{self.id}"
        self.previous = f"{index.table}_previous_{self.id}"
        self.mark = f"{TABLE_MARK}; build {self.id}"
        self.warnings: List[str] = []
        self.definition_etag = definition_etag      # fn() -> e_tag of the stored definition
        self._created = False
        self._keep_staging = False
        self._rls: Optional[str] = None             # function of the row-level security policy

    # ---------------------------------------------------------------- state of the live table
    def _live(self) -> Optional[Dict[str, Any]]:
        """None when there is no live table, else its docstring, row count and newest row."""
        from .._engines.kql import q, s
        info = self.conn.mgmt(f".show tables | where TableName == {s(self.index.table)} | project TableName, DocString")[0]
        if not info:
            return None
        rows = self.conn.query(f"{q(self.index.table)} | summarize rows = count(), newest = "
                               "format_datetime(max(ingestion_time()), 'yyyy-MM-ddTHH:mm:ss.fffffff')",
                               options={"queryconsistency": "strongconsistency"})[0]
        return {"mark": info[0].get("DocString") or "", "rows": int(rows[0]["rows"]), "newest": rows[0]["newest"]}

    def _command(self, csl: str):
        return self.conn.mgmt(csl)

    def begin(self):
        from .._engines.kql import q, s
        from .._security.permissions import rls_functions, rls_policy_command
        from ..indexes._index_client import create_commands
        self.before = self._live()
        self.etag = self.definition_etag() if self.definition_etag else None
        for c in create_commands(self.index, None, table=self.staging, mark=self.mark):
            self._command(c)
            self._created = True
        # The new table is protected before it holds any row.
        docs_fn = rls_functions(self.index.table)[0]
        if self.conn.mgmt(f".show functions | where Name == {s(docs_fn)} | project Name")[0]:
            self._command(rls_policy_command(self.staging, docs_fn))
            self._rls = docs_fn
        self._clear_schema_cache(self.staging)
        self._name = q(self.staging)

    def _clear_schema_cache(self, table):
        """Streaming ingestion caches table schemas for some minutes; make it see the new table now."""
        from .._engines.kql import q
        try:
            self._command(f".clear table {q(table)} cache streamingingestion schema")
        except HttpResponseError as e:
            self.warnings.append(f"could not clear the streaming ingestion schema cache of {table}: {e}")

    def write(self, documents):
        from .._engines.engine import _batches, prepare_document
        rows = [prepare_document(self.index, d, cipher=self.cipher) for d in documents]
        for batch in _batches(rows):
            self.conn.ingest_stream(self.staging, batch, "FvsJsonMapping")

    def finish(self, count: int, allow_empty: bool):
        from .._engines.kql import q
        if not count and self.before and self.before["rows"] and not allow_empty:
            raise BuildFailed("the source has no rows but the index has documents (allow_empty=True to empty it)")
        self._verify(count)
        if self.definition_etag and self.definition_etag() != self.etag:
            raise BuildFailed("the index definition changed during the build; run it again")
        if self._live() != self.before:
            raise BuildFailed("documents were written to the index during the build; run it again")
        swap = (f".rename tables {q(self.previous)} = {q(self.index.table)} ifexists, "
                f"{q(self.index.table)} = {q(self.staging)}")
        try:
            self._command(swap)
        except Exception as e:  # noqa: BLE001 - the reply can be lost after the rename happened
            self._confirm_swap(e)
        self._created = False
        self._protect()
        self._clear_schema_cache(self.index.table)
        self._remove_previous()

    def _protect(self):
        """The policy of the new table still names the table it was loaded as, so reads fail until the policy
        is written again with the final name. No row is readable in between."""
        from .._engines.kql import q
        from .._security.permissions import rls_policy_command
        if self._rls is None:
            return
        command = rls_policy_command(self.index.table, self._rls)
        for attempt in range(4):
            if attempt:
                time.sleep(attempt)
            try:
                self._command(command)
                return
            except Exception as e:  # noqa: BLE001 - tried again, then reported
                error = e
        raise BuildFailed(f"table {q(self.index.table)} was replaced, but its row-level security could not be set, so "
                          f"nobody can read it. Run enable_row_level_security({self.index.name!r}): {error}") from error

    def _verify(self, count: int):
        from .._engines.kql import q
        key = q(self.index.key_field.name)
        found = None
        for attempt in range(6):
            if attempt:
                time.sleep(min(0.5 * 2 ** attempt, 10))
            found = self.conn.query(f"{self._name} | summarize copies = count() by k = tostring({key})"
                                    " | summarize rows = sum(copies), keys = count()",
                                    options={"queryconsistency": "strongconsistency"})[0]
            found = (int(found[0].get("rows") or 0), int(found[0].get("keys") or 0)) if found else (0, 0)
            if found == (count, count):
                return
        raise BuildFailed(f"the new table holds {found[0]} rows with {found[1]} keys instead of {count} documents"
                          + (". With row-level security, the identity that builds the index must be one of "
                             "full_access_ids" if self._rls else ""))

    def _confirm_swap(self, error):
        for attempt in range(3):
            if attempt:
                time.sleep(attempt)
            try:
                live = self._live()
            except Exception:  # noqa: BLE001 - try again
                continue
            if live is not None and live["mark"] == self.mark:
                return
            raise BuildFailed(f"replacing the table failed: {error}") from error
        self._keep_staging = True
        raise BuildFailed(f"no answer to the command that replaces the table, and its state could not be read. Check "
                          f"whether table {self.index.table} or {self.staging} carries the description {self.mark!r}"
                          ) from error

    def _remove_previous(self):
        from .._engines.kql import q
        if self.before is None:
            return
        if not self.before["mark"].startswith(TABLE_MARK):
            self.warnings.append(f"the previous table was not created by build_index() or create_index() of this "
                                 f"version, so it was kept as {self.previous}; drop it when you no longer need it")
            return
        try:
            self._command(f".drop table {q(self.previous)} ifexists")
        except Exception as e:  # noqa: BLE001 - the index is already complete
            self.warnings.append(f"could not drop the previous table {self.previous}: {e}")

    def abandon(self, warnings):
        from .._engines.kql import q
        if not self._created or self._keep_staging:
            return
        try:
            self._command(f".drop table {q(self.staging)} ifexists")
        except Exception as e:  # noqa: BLE001 - reported; the live table is unaffected
            warnings.append(f"could not drop the unfinished table {self.staging}: {e}")


def result_record(result: IndexBuildResult) -> dict:
    return json.loads(json.dumps(vars(result), default=str))
