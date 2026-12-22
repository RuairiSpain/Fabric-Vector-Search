"""Exercise HANDOVER.md live Fabric test plan step 1 from a Fabric notebook.

Attach the configured Lakehouse as the notebook's default Lakehouse, fill in
the IDs and endpoints below, then run this file in the notebook. It creates a
new run-specific Lakehouse table and Eventhouse index and intentionally leaves
both in place. No credentials or secrets belong in this file.
"""
from __future__ import annotations

import threading
import uuid


# Set these to the exact workspace and default Lakehouse attached to the notebook.
LAKEHOUSE_WORKSPACE_ID = None
LAKEHOUSE_ID = None
EVENTHOUSE_HOST = None  # DNS hostname only, without scheme, port, or path
EVENTHOUSE_DATABASE = None
EMBEDDING_ENDPOINT = None  # e.g. https://<resource>.openai.azure.com
EMBEDDING_DEPLOYMENT = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
SEARCH_POLL_SECONDS = 0.5

INITIAL_ROWS = [
    ("stable", "The violet kestrel observes a quiet harbor."),
    ("changing", "Before rebuild, the cobalt lantern marks the intake ledger."),
    ("deleted", "The brass compass records the retired parcel route."),
    ("unchanged", "The silver meadow stores the archive folio."),
]
UPDATED_TEXT = "After rebuild, the amber beacon marks the intake ledger."
OLD_SNAPSHOT = dict(INITIAL_ROWS)
NEW_SNAPSHOT = {**{key: text for key, text in INITIAL_ROWS if key != "deleted"}, "changing": UPDATED_TEXT}


def _require_configuration() -> None:
    required = {
        "LAKEHOUSE_WORKSPACE_ID": LAKEHOUSE_WORKSPACE_ID,
        "LAKEHOUSE_ID": LAKEHOUSE_ID,
        "EVENTHOUSE_HOST": EVENTHOUSE_HOST,
        "EVENTHOUSE_DATABASE": EVENTHOUSE_DATABASE,
        "EMBEDDING_ENDPOINT": EMBEDDING_ENDPOINT,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(f"Set the Fabric live-test configuration first: {', '.join(missing)}")


def _verify_notebook_lakehouse() -> None:
    try:
        import notebookutils

        context = dict(notebookutils.runtime.context)
    except (ImportError, AttributeError, TypeError) as exc:
        raise RuntimeError("Run this sample in a Fabric notebook with the configured Lakehouse attached.") from exc

    workspace_id = context.get("currentWorkspaceId")
    lakehouse_id = context.get("defaultLakehouseId")
    if (str(workspace_id).casefold() != str(LAKEHOUSE_WORKSPACE_ID).casefold()
            or str(lakehouse_id).casefold() != str(LAKEHOUSE_ID).casefold()):
        raise RuntimeError(
            "The notebook's current workspace and default Lakehouse must match "
            "LAKEHOUSE_WORKSPACE_ID and LAKEHOUSE_ID."
        )


def _search_ids(client, query: str) -> tuple[int | None, set[str]]:
    results = client.search(
        query,
        mode="keyword",
        semantic=False,
        top=10,
        select=["id"],
        include_total_count=True,
    )
    hits = list(results)
    return results.get_count(), {str(hit["id"]) for hit in hits}


def _assert_search(client, query: str, expected_ids: set[str], absent_ids: set[str] = ()) -> None:
    count, ids = _search_ids(client, query)
    if not expected_ids.issubset(ids) or ids.intersection(absent_ids):
        raise AssertionError(
            f"Search {query!r} returned document IDs {sorted(ids)} (count={count}); "
            f"expected at least {sorted(expected_ids)} and none of {sorted(absent_ids)}."
        )


def _sample_rebuild_search(indexes, search, index_name):
    """Return the snapshot name only when the build claim brackets the search."""
    if not indexes.get_index_status(index_name)["build_running"]:
        return None

    results = search.search(
        "*", mode="keyword", semantic=False, top=10, select=["id", "text"], include_total_count=True
    )
    rows = list(results)
    count = results.get_count()
    snapshot = {row["id"]: row["text"] for row in rows}
    if len(snapshot) != len(rows) or (count, snapshot) not in (
        (len(OLD_SNAPSHOT), OLD_SNAPSHOT), (len(NEW_SNAPSHOT), NEW_SNAPSHOT)
    ):
        raise AssertionError(f"Search returned a mixed or incomplete snapshot: count={count}, rows={rows!r}")

    if not indexes.get_index_status(index_name)["build_running"]:
        return None
    return "old" if snapshot == OLD_SNAPSHOT else "new"


def run(spark):
    """Create isolated resources, rebuild after a source mutation, and assert outcomes."""
    _require_configuration()
    _verify_notebook_lakehouse()

    from azure.identity import DefaultAzureCredential

    from fabric_search.identity import trust_kusto_hosts
    from fabric_search.indexes import SearchIndexClient

    run_id = uuid.uuid4().hex
    source_table = f"fvs_live_step1_{run_id}_source"
    index_name = f"fvs_live_step1_{run_id}"
    eventhouse_endpoint = f"https://{EVENTHOUSE_HOST}"

    print(f"Run ID: {run_id}")
    print(f"Lakehouse source table: {source_table}")
    print(f"Eventhouse index: {index_name} ({EVENTHOUSE_DATABASE})")

    trust_kusto_hosts(EVENTHOUSE_HOST)
    try:
        with SearchIndexClient(
            eventhouse_endpoint,
            DefaultAzureCredential(),
            database=EVENTHOUSE_DATABASE,
        ) as indexes:
            if spark.catalog.tableExists(source_table):
                raise RuntimeError(f"Refusing to overwrite existing Lakehouse table {source_table!r}.")
            if index_name in set(indexes.list_index_names()):
                raise RuntimeError(f"Refusing to update existing Eventhouse index {index_name!r}.")

            spark.createDataFrame(INITIAL_ROWS, schema="id STRING, text STRING").write.format("delta").saveAsTable(
                source_table
            )
            if spark.table(source_table).count() != len(INITIAL_ROWS):
                raise AssertionError("The newly created Lakehouse source table has an unexpected row count.")

            options = {
                "source": {"workspace": LAKEHOUSE_WORKSPACE_ID, "lakehouse": LAKEHOUSE_ID},
                "target": {
                    "eventhouse": eventhouse_endpoint,
                    "database": EVENTHOUSE_DATABASE,
                    "index_name": index_name,
                },
                "embedding": {
                    "endpoint": EMBEDDING_ENDPOINT,
                    "deployment": EMBEDDING_DEPLOYMENT,
                    "model": EMBEDDING_DEPLOYMENT,
                    "dimensions": EMBEDDING_DIMENSIONS,
                    "reuse_unchanged": True,
                },
                "chunking": {"enabled": False},
                "search": {"mode": "keyword", "semantic": False},
            }
            index = indexes.create_index_from_table(
                source_table,
                key="id",
                text="text",
                index_name=index_name,
                options=options,
            )

            first = indexes.build_index(index.name, train="never")
            if first.status != "success" or first.document_count != len(INITIAL_ROWS):
                raise AssertionError(f"Initial build did not index all source rows: {first.errors}")
            if (first.embeddings_created, first.embeddings_reused) != (4, 0):
                raise AssertionError(
                    "Initial build should create four embeddings and reuse none; "
                    f"got created={first.embeddings_created}, reused={first.embeddings_reused}."
                )
            if indexes.get_index_statistics(index.name).document_count != 4:
                raise AssertionError("Eventhouse index statistics do not show four documents after the first build.")

            search = indexes.get_search_client(index.name)
            try:
                _assert_search(search, "violet kestrel", {"stable"})
                _assert_search(search, "cobalt lantern", {"changing"})
                _assert_search(search, "brass compass", {"deleted"})

                spark.sql(
                    f"UPDATE {source_table} SET text = '{UPDATED_TEXT}' WHERE id = 'changing'"
                )
                spark.sql(f"DELETE FROM {source_table} WHERE id = 'deleted'")
                changed_rows = {row["id"]: row["text"] for row in spark.table(source_table).collect()}
                if (set(changed_rows) != {"stable", "changing", "unchanged"}
                        or changed_rows.get("changing") != UPDATED_TEXT):
                    raise AssertionError("The source-table update and delete did not produce the expected three rows.")

                stop_monitor = threading.Event()
                monitor_ready = threading.Event()
                observations = []
                monitor_errors = []

                def observe_searches():
                    monitor_ready.set()
                    while not stop_monitor.is_set():
                        try:
                            snapshot = _sample_rebuild_search(indexes, search, index.name)
                            if snapshot is not None:
                                observations.append(snapshot)
                        except Exception as exc:  # noqa: BLE001 - report the live search failure explicitly
                            monitor_errors.append(f"{type(exc).__name__}: {exc}")
                        if stop_monitor.wait(SEARCH_POLL_SECONDS):
                            break

                monitor = threading.Thread(target=observe_searches, name="fabric-step1-search-monitor", daemon=True)
                monitor.start()
                if not monitor_ready.wait(timeout=10):
                    stop_monitor.set()
                    monitor.join()
                    raise RuntimeError("The in-flight search monitor did not start.")

                try:
                    second = indexes.build_index(index.name, train="never")
                finally:
                    stop_monitor.set()
                    monitor.join(timeout=120)
                    if monitor.is_alive():
                        raise TimeoutError("The in-flight search monitor did not finish within 120 seconds.")

                if monitor_errors:
                    raise AssertionError("Search failed or returned an invalid state during rebuild: "
                                         + "; ".join(monitor_errors))
                if second.status != "success" or second.document_count != 3:
                    raise AssertionError(f"Rebuild did not produce the expected three documents: {second.errors}")
                if (second.embeddings_created, second.embeddings_reused) != (1, 2):
                    raise AssertionError(
                        "Rebuild should embed only the changed text and reuse two unchanged texts; "
                        f"got created={second.embeddings_created}, reused={second.embeddings_reused}."
                    )
                if indexes.get_index_statistics(index.name).document_count != 3:
                    raise AssertionError("Eventhouse index statistics do not show three documents after rebuild.")

                _assert_search(search, "violet kestrel", {"stable"})
                _assert_search(search, "cobalt lantern", set(), {"changing"})
                _assert_search(search, "amber beacon", {"changing"})
                _assert_search(search, "brass compass", set(), {"deleted"})
            finally:
                search.close()

            if "old" in observations:
                print("Search during rebuild: PASS (observed the previous four-document index before the swap).")
            else:
                print(
                    "Search during rebuild: INCONCLUSIVE (no in-flight search observed the previous index "
                    f"state; completed in-flight observations: {len(observations)})."
                )

            print(
                "Build assertions: PASS (4 documents initially; 3 after update/delete; "
                "one changed embedding created and two unchanged embeddings reused)."
            )
            print("Post-rebuild searches: PASS (stable and changed text found; old text and deleted row absent).")
            return {
                "run_id": run_id,
                "source_table": source_table,
                "index_name": index.name,
                "initial_document_count": first.document_count,
                "final_document_count": second.document_count,
                "embeddings_created_on_rebuild": second.embeddings_created,
                "embeddings_reused_on_rebuild": second.embeddings_reused,
                "in_flight_search_observations": len(observations),
                "in_flight_previous_index_observed": "old" in observations,
            }
    finally:
        print(
            "Manual cleanup only: if this run created resources, review and then remove the printed Lakehouse source "
            "table, the Eventhouse index definition, and its related Eventhouse document/vector/embedding-cache "
            "tables. This script deletes nothing."
        )


# In a Fabric notebook, run: RESULT = run(spark)
