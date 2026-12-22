"""Defensive preview contracts. All network-facing calls use fake transports."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock, patch

import test_sdk
from test_sdk import overlap_reranker, wsgi_transport

from fabric_vecsearch.preview.documents import ClientAuthenticationError, HttpResponseError, LocalEngine, SearchClient
from fabric_vecsearch.preview.documents._ai import QueryVectorizer
from fabric_vecsearch.preview.documents._crypto import DataKeyMissing, FieldCipher, KeyVaultKeyWrapper
from fabric_vecsearch.preview.documents import _destinations
from fabric_vecsearch.preview.documents._engine import EndpointEngine, EventhouseEngine
from fabric_vecsearch.preview.documents._errors import EventhouseQueryError, ResourceNotFoundError
from fabric_vecsearch.preview.documents._http import HttpPipeline, Response
from fabric_vecsearch.preview.documents._kql import sample_query
from fabric_vecsearch.preview.documents._kusto import KustoConnection
from fabric_vecsearch.preview.documents._plan_builder import InvalidOrderBy
from fabric_vecsearch.preview.documents.credentials import (
    KUSTO_SCOPE, CallableTokenCredential, OnBehalfOf, StaticTokenCredential, trust_kusto_hosts, wrap,
)
from fabric_vecsearch.preview.documents.indexes import SearchIndexClient, SearchIndexerClient
from fabric_vecsearch.preview.documents.knowledgebases import KnowledgeBaseRetrievalClient
from fabric_vecsearch.preview.documents.indexes._indexer import Reader, SkillRunner
from fabric_vecsearch.preview.documents.indexes.models import (
    AzureMachineLearningParameters, AzureMachineLearningVectorizer, ComplexField, SearchableField, SearchIndex,
    SearchIndexerDataContainer, SearchIndexerDataSourceConnection,
    SearchResourceEncryptionKey, SearchSuggester, SemanticConfiguration, SemanticField,
    SemanticPrioritizedFields, SemanticSearch, SimpleField, WebApiSkill, WebApiVectorizer, WebApiVectorizerParameters,
    _Model,
)
from fabric_vecsearch.preview.documents.server import SearchApp, VerifiedPrincipal
from fabric_vecsearch.preview.simple import SearchTable

ALICE, BOB = "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"
KUSTO = "https://cluster.kusto.fabric.microsoft.com"
KUSTO_HOST = "cluster.kusto.fabric.microsoft.com"


def secured_index():
    index = SearchIndex(
        name="catalog", fields=[
            SimpleField(name="id", type="Edm.String", key=True),
            SearchableField(name="title"),
            SearchableField(name="internal", retrievable=False, facetable=True),
            SimpleField(name="owners", type="Collection(Edm.String)", filterable=True, retrievable=False,
                        permission_filter="userIds"),
            ComplexField(name="details", collection=True, fields=[
                SearchableField(name="summary"), SearchableField(name="notes", retrievable=False)]),
        ], suggesters=[SearchSuggester(name="sg", source_fields=["title", "internal", "details/summary"])],
        semantic_search=SemanticSearch(configurations=[SemanticConfiguration(
            name="ineligible", prioritized_fields=SemanticPrioritizedFields(
                content_fields=[SemanticField(field_name="internal")]))]))
    docs = [
        {"id": "a", "title": "apricot", "internal": "apple", "owners": [ALICE],
         "details": [{"summary": "pear", "notes": "plum"}]},
        {"id": "b", "title": "avocado", "internal": "asparagus", "owners": [BOB]},
    ]
    return index, docs


def identities(token):
    return {"a": ALICE, "b": BOB}[token], ()


def kusto_response(columns, rows, status=(), *, include_status=True, additional=()):
    def table(cols, data):
        return {"Columns": [{"ColumnName": name} for name in cols], "Rows": data}

    tables = [table(columns, rows)] + [table(cols, data) for cols, data in additional]
    if include_status:
        entries = [[i, "QueryResult", "PrimaryResult"] for i in range(len(tables))]
        entries.append([len(tables), "QueryStatus", "QueryStatus"])
        tables += [table(["Timestamp", "Severity", "SeverityName", "StatusCode", "StatusDescription"], status),
                   table(["Ordinal", "Kind", "Name"], entries)]
    return Response(200, {}, json.dumps({"Tables": tables}).encode())


class TestSuggestionSort(unittest.TestCase):
    def setUp(self):
        self.index = SearchIndex(
            name="catalog", fields=[
                SimpleField(name="id", type="Edm.String", key=True),
                SearchableField(name="title", sortable=True),
                SimpleField(name="priority", type="Edm.Int32", sortable=True),
                SimpleField(name="category", type="Edm.String"),
            ], suggesters=[SearchSuggester(name="sg", source_fields=["title"])])
        self.engine = LocalEngine(self.index, [
            {"id": "a", "title": "apple", "priority": 1, "category": "fruit"},
            {"id": "b", "title": "apricot", "priority": 2, "category": "fruit"},
            {"id": "c", "title": "avocado", "priority": 2, "category": "fruit"},
        ])

    def test_local_schema_and_direction_contract(self):
        client = SearchClient("http://local", "catalog", None, fabric_engine=self.engine)
        with patch.object(self.engine, "sample_rows", wraps=self.engine.sample_rows) as sample_rows:
            for clause, error in (
                ("category desc", "not sortable"), ("unknown", "unknown sort field"),
                ("title ascending", "asc or desc"), ("title asc desc", "asc or desc"),
                (" ", "asc or desc"),
            ):
                with self.subTest(clause=clause):
                    with self.assertRaisesRegex(ValueError, error):
                        client.suggest("a", "sg", order_by=[clause])
                    with self.assertRaisesRegex(ValueError, error):
                        list(client.search("*", order_by=[clause]))
            with self.assertRaisesRegex(ValueError, "unknown sort field"):
                client.suggest("a", "sg", order_by=["search.score() desc"])
            sample_rows.assert_not_called()
        order = ["priority DESC", "title"]
        self.assertEqual([r["id"] for r in client.suggest("a", "sg", order_by=order, top=2)], ["b", "c"])
        self.assertEqual([r["id"] for r in client.search("*", order_by=order)], ["b", "c", "a"])
        self.assertEqual([r["id"] for r in client.suggest("a", "sg", order_by=tuple(order), top=2)], ["b", "c"])
        self.assertEqual([r["id"] for r in client.search("*", order_by=tuple(order))], ["b", "c", "a"])
        self.assertEqual(len(list(client.search("*", order_by=["search.score() desc"]))), 3)

    def test_local_wrong_sort_types_raise_typed_validation_error(self):
        client = SearchClient("http://local", "catalog", None, fabric_engine=self.engine)
        for order_by in (1, False, {"title": "asc"}, ["title asc", 1], b""):
            with self.subTest(order_by=order_by):
                with self.assertRaises(InvalidOrderBy):
                    list(client.search("*", order_by=order_by))
                with self.assertRaises(InvalidOrderBy):
                    client.suggest("a", "sg", order_by=order_by)

    def test_eventhouse_validates_before_candidate_query(self):
        conn = Mock()
        conn.query.return_value = [[], [{"_ambiguous": 0}]]
        client = SearchClient("http://local", "catalog", None, fabric_engine=EventhouseEngine(conn),
                              index_definition=self.index)
        with self.assertRaisesRegex(ValueError, "not sortable"):
            client.suggest("a", "sg", order_by=["category asc"])
        with self.assertRaisesRegex(ValueError, "asc or desc"):
            client.suggest("a", "sg", order_by=["title ascending"])
        conn.query.assert_not_called()
        client.suggest("a", "sg", order_by=["priority DESC", "title"], top=2)
        conn.query.assert_called_once()
        self.assertIn(" | sort by priority desc, title asc | take 2 | project ", conn.query.call_args.args[0])

    def test_ordering_refuses_hidden_non_scalar_and_unsupported_score_before_queries(self):
        self.index.fields.extend([SimpleField(name="internal", type="Edm.String", sortable=True, hidden=True),
                                  SimpleField(name="tags", type="Collection(Edm.String)", sortable=True)])
        conn = Mock()
        backend = EventhouseEngine(conn)
        client = SearchClient("memory://", "catalog", None, index_definition=self.index, fabric_engine=backend)
        for clause in ("internal desc", "tags asc", "search.score() asc", "search.score ASC"):
            with self.subTest(clause=clause), self.assertRaises(InvalidOrderBy):
                client.search("*", order_by=clause)
        conn.query.assert_not_called()
        app = SearchApp({"catalog": self.engine}, resolve_principal=lambda _: VerifiedPrincipal("tenant", "reader"),
                        authorize_resource=lambda *args: True)
        send = wsgi_transport(app)
        for route, sort in (("search", "internal desc"), ("search", "search.score() asc"), ("suggest", "internal")):
            response = send("POST", f"https://search.example.com/indexes/catalog/docs/{route}", {},
                            json.dumps({"search": "a", "suggesterName": "sg", "orderby": sort}).encode())
            self.assertEqual((response.status, response.json()), (
                400, {"error": {"code": "400", "message": "invalid order_by"}}))
        self.assertEqual(self.engine.counter["search"], 0)

    def test_custom_engine_without_ordering_contract_is_never_queried(self):
        engine = Mock(spec=["search"])
        c = SearchClient("memory://", "catalog", None, index_definition=self.index, fabric_engine=engine)
        with self.assertRaisesRegex(InvalidOrderBy, "ordering before paging"):
            c.search("*", order_by="priority desc")
        engine.search.assert_not_called()

    def test_hosted_suggest_validates_against_server_schema(self):
        app = SearchApp({"catalog": self.engine},
                        isolated_trusted=True, allow_anonymous=True)
        send = wsgi_transport(app)
        client = SearchClient("https://search.example.com", "catalog", None, transport=send)
        with patch.object(self.engine, "sample_rows", wraps=self.engine.sample_rows) as sample_rows:
            with self.assertRaisesRegex(HttpResponseError, "not sortable") as raised:
                client.suggest("a", "sg", order_by=["category desc"])
            self.assertEqual(raised.exception.status_code, 400)
            for orderby in ("", []):
                with self.subTest(orderby=orderby):
                    response = send("POST", "https://search.example.com/indexes/catalog/docs/suggest", {},
                                    json.dumps({"search": "a", "suggesterName": "sg", "orderby": orderby}).encode())
                    self.assertEqual(response.status, 400)
            sample_rows.assert_not_called()
        results = client.suggest("a", "sg", order_by=["priority DESC", "title asc"], top=2)
        self.assertEqual([r["id"] for r in results], ["b", "c"])

    def test_http_only_normalizes_typed_sort_errors_in_shared_mode(self):
        detail = "synthetic sort diagnostic"
        body = json.dumps({"search": "a", "suggesterName": "sg", "orderby": "title asc"}).encode()
        for isolated in (False, True):
            options = ({"isolated_trusted": True, "allow_anonymous": True} if isolated else
                       {"resolve_principal": lambda _: VerifiedPrincipal("tenant", "reader"),
                        "authorize_resource": lambda *args: True})
            send = wsgi_transport(SearchApp({"catalog": self.engine}, **options))
            for route in ("search", "suggest"):
                url = f"https://search.example.com/indexes/catalog/docs/{route}"
                for error in (InvalidOrderBy, ValueError):
                    with self.subTest(isolated=isolated, route=route, error=error.__name__):
                        with patch.object(SearchClient, route, side_effect=error(detail)):
                            response = send("POST", url, {}, body)
                        expected = "invalid order_by" if not isolated and error is InvalidOrderBy else detail
                        self.assertEqual(response.status, 400)
                        self.assertEqual(json.loads(response.body),
                                         {"error": {"code": "400", "message": expected}})

    def test_shared_http_sort_validation(self):
        app = SearchApp({"catalog": self.engine},
                        resolve_principal=lambda _: VerifiedPrincipal("tenant", "reader"),
                        authorize_resource=lambda *args: True)
        send = wsgi_transport(app)
        url = "https://search.example.com/indexes/catalog/docs/suggest"
        body = {"search": "a", "suggesterName": "sg"}
        search_url = url.rsplit("/", 1)[0] + "/search"
        malformed = ("title ascending", 1, 0, 1.5, True, False, {}, {"title": "asc"},
                     ["title asc", 1], [["title asc"]])
        for endpoint, query, orderings in (
            (search_url, {"search": "*"}, malformed),
            (url, body, (*malformed, [], ["title asc"])),
        ):
            for orderby in orderings:
                with self.subTest(endpoint=endpoint, orderby=orderby):
                    response = send("POST", endpoint, {}, json.dumps(dict(query, orderby=orderby)).encode())
                    self.assertEqual(response.status, 400)
                    self.assertEqual(json.loads(response.body),
                                     {"error": {"code": "400", "message": "invalid order_by"}})

        response = send("POST", url, {}, json.dumps(dict(body, orderby="title asc", top=101)).encode())
        self.assertEqual(response.status, 400)
        self.assertEqual(json.loads(response.body)["error"]["message"], "top must be 1..100")
        response = send("POST", url, {}, json.dumps(dict(body, orderby="priority desc, title asc", top=2)).encode())
        self.assertEqual(response.status, 200)
        self.assertEqual([row["id"] for row in json.loads(response.body)["value"]], ["b", "c"])
        for orderby in ("priority desc, title asc", ["priority desc", "title asc"]):
            with self.subTest(orderby=orderby):
                response = send("POST", search_url, {},
                                json.dumps({"search": "*", "orderby": orderby}).encode())
                self.assertEqual(response.status, 200)
                self.assertEqual([row["id"] for row in json.loads(response.body)["value"]], ["b", "c", "a"])

    def test_endpoint_backed_server_rejects_ordered_suggestions_without_forwarding(self):
        backend = EndpointEngine("https://upstream.example.com", Mock(), None, None, "test")
        app = SearchApp({"catalog": backend}, isolated_trusted=True, allow_anonymous=True)
        client = SearchClient("https://search.example.com", "catalog", None, transport=wsgi_transport(app))
        value = [{"id": "a", "@search.text": "apple"}]
        with patch.object(backend, "post_raw", return_value={"value": value}) as post_raw:
            with self.assertRaisesRegex(HttpResponseError, "requires a locally bound index schema") as raised:
                client.suggest("a", "sg", order_by=["title asc"])
            self.assertEqual(raised.exception.status_code, 400)
            post_raw.assert_not_called()

            self.assertEqual(client.suggest("a", "sg"), value)
            post_raw.assert_called_once()
            self.assertNotIn("orderby", post_raw.call_args.args[2])


class TestReadPolicy(unittest.TestCase):
    def test_eventhouse_suggestions_project_only_selected_analyzer_columns(self):
        idx, _ = secured_index()
        idx.field("title").analyzer_name = "keyword"
        idx.fields.append(SimpleField(name="category", type="Edm.String", filterable=True))
        idx.fields.extend(SimpleField(name=name, type="Edm.String")
                          for name in ("fvs_t_title_archive", "fvs_t_category"))
        source_fields = ", ".join(f.name for f in idx.fields)
        available_analyzers = {"fvs_t_title", "fvs_t_details__summary", "fvs_t_details__notes"}
        for profile in (None, "1"):
            with test_sdk.sdk_profile(profile):
                conn = test_sdk.FakeKusto()
                with SearchClient("memory://", idx.name, None, index_definition=idx,
                                  fabric_identity_resolver=identities, fabric_engine=EventhouseEngine(conn)) as client:
                    for path, analyzer, row, output_field in (
                        ("title", "fvs_t_title", {"title": "apple"}, "title"),
                        ("details/summary", "fvs_t_details__summary",
                         {"details": [{"summary": "apple"}]}, "details"),
                    ):
                        conn.handler = lambda *_: [[{"id": "a", **row}], [{"_ambiguous": 0}]]
                        options = dict(search_fields=[path], filter="category eq 'fruit'",
                                       query_source_authorization="a")
                        for operation, read, expected in (
                            ("suggest", lambda: client.suggest("ap", "sg", select=["id"], **options),
                             [{"id": "a", "@search.text": "apple"}]),
                            ("autocomplete", lambda: client.autocomplete("ap", "sg", **options),
                             [{"text": "apple", "query_plus_text": "apple"}]),
                        ):
                            with self.subTest(profile=profile, path=path, operation=operation):
                                self.assertEqual(read(), expected)
                                csl = conn.queries[-1][0]
                                source, output = csl.split("\nfvs_source | where ", 1)
                                self.assertEqual(source.splitlines()[0],
                                                 f"let fvs_source_rows = catalog | project {source_fields}, "
                                                 f"{analyzer}, fvs_rev_at = ingestion_time();")
                                self.assertIn("let fvs_source = fvs_current | where fvs_rev_valid", source)
                                data = output.split(";\n", 1)[0]
                                acl = data.index("set_intersect(todynamic(owners)")
                                user_filter = data.index('category == "fruit"')
                                match = data.index(f'{analyzer} has_prefix "ap"')
                                self.assertLess(max(acl, user_filter), match)
                                self.assertTrue(data.endswith(f" | project id = tostring(id), {output_field}"))
                                for column in (available_analyzers - {analyzer}) | {"source_batch", "import_label"}:
                                    self.assertNotRegex(csl, rf"\b{column}\b")

    def test_eventhouse_suggest_autocomplete_and_count_use_authorized_current_rows(self):
        idx, _ = secured_index()
        idx.fields.append(SimpleField(name="category", type="Edm.String", filterable=True))
        idx.field("title").sortable = True
        for profile in (None, "1"):
            with self.subTest(profile=profile), test_sdk.sdk_profile(profile):
                conn = test_sdk.FakeKusto()
                obo = OnBehalfOf("demo-tenant", "demo-app",
                                 credential_factory=lambda token: StaticTokenCredential("user:" + token))
                with SearchClient("memory://", idx.name, None, index_definition=idx, on_behalf_of=obo,
                                  fabric_identity_resolver=identities, fabric_engine=EventhouseEngine(conn)) as client:
                    auth = {"query_source_authorization": "a"}
                    options = dict(auth, search_fields=["title"], filter="category eq 'fruit'")
                    results = (
                        ("suggest", lambda: client.suggest("ap", "sg", order_by=["title desc"], top=2,
                                                           select=["id"], **options),
                         [{"id": "b", "title": "apricot"}, {"id": "a", "title": "apple"}],
                         [{"id": "b", "@search.text": "apricot"}, {"id": "a", "@search.text": "apple"}],
                         " | top 2 by title desc | project id = tostring(id), title"),
                        ("autocomplete", lambda: client.autocomplete("ap", "sg", **options),
                         [{"id": "a", "title": "apple"}, {"id": "b", "title": "apricot"}],
                         [{"text": "apple", "query_plus_text": "apple"},
                          {"text": "apricot", "query_plus_text": "apricot"}],
                         " | take 200 | project id = tostring(id), title"),
                        ("count", lambda: client.get_document_count(**auth), [{"Count": 2}], 2, " | count"),
                    )
                    for operation, read, rows, expected, tail in results:
                        with self.subTest(operation=operation):
                            conn.handler = lambda *_: [rows, [{"_ambiguous": 0}]]
                            self.assertEqual(read(), expected)
                            csl = conn.queries[-1][0]
                            source, separator, output = csl.partition("\nfvs_source | where ")
                            self.assertTrue(separator, "the read must use the current source before ACL/filter")
                            # Model a physical table with additional operational columns, not indexed fields.
                            declared = ["id", "title", "internal", "owners", "details", "category"]
                            physical = [*declared, "source_batch", "import_label"]
                            self.assertEqual(source.splitlines()[0],
                                             "let fvs_source_rows = catalog | project "
                                             + ", ".join(declared) + ", fvs_rev_at = ingestion_time();")
                            for column in set(physical) - set(declared):
                                self.assertNotIn(column, csl)
                            self.assertIn("summarize fvs_rev_rows = count() by fvs_rev_key, fvs_rev_stamp", source)
                            self.assertIn("arg_max(fvs_rev_stamp, fvs_rev_rows)", source)
                            self.assertIn("by fvs_rev_key;", source)
                            self.assertIn("join kind=inner (fvs_source_revisions) on $left.fvs_rev_left "
                                          "== $right.fvs_rev_key", source)
                            self.assertIn("fvs_rev_latest == 1 or fvs_rev_unstamped > 0 or fvs_rev_at == fvs_rev_stamp",
                                          source)
                            self.assertIn("fvs_rev_rows == 1 and fvs_rev_unstamped == 0", source)
                            self.assertIn("let fvs_source = fvs_current | where fvs_rev_valid", source)
                            self.assertNotIn("set_intersect", source)
                            data, meta = output.split(";\n", 1)
                            self.assertIn("set_intersect(todynamic(owners)", data)
                            self.assertIn(ALICE, data)
                            self.assertTrue(data.endswith(tail), data)
                            self.assertNotIn("internal", data)
                            self.assertIn("print _ambiguous = toscalar(fvs_current | where not(fvs_rev_valid)", meta)
                            self.assertIn("set_intersect(todynamic(owners)", meta)
                            self.assertTrue(meta.endswith(" | take 1 | count)"), meta)
                            if operation != "count":
                                self.assertNotIn("category ==", source)
                                self.assertIn('category == "fruit"', data)
                                self.assertIn('category == "fruit"', meta)
                                self.assertIn('title has_prefix "ap"', data)
                                self.assertLess(data.index("set_intersect"), data.index("has_prefix"))
                    self.assertEqual(conn.creds, ["user:a"] * len(results))

    def test_eventhouse_suggest_autocomplete_and_count_require_confirmed_revisions(self):
        idx, _ = secured_index()
        conn = test_sdk.FakeKusto()
        with SearchClient("memory://", idx.name, None, index_definition=idx, fabric_identity_resolver=identities,
                          fabric_engine=EventhouseEngine(conn)) as client:
            auth = {"query_source_authorization": "a"}
            for operation, read, rows in (
                ("suggest", lambda: client.suggest("ap", "sg", **auth), [{"id": "a", "title": "apple"}]),
                ("autocomplete", lambda: client.autocomplete("ap", "sg", **auth), [{"id": "a", "title": "apple"}]),
                ("count", lambda: client.get_document_count(**auth), [{"Count": 1}]),
            ):
                for metadata, message in (
                    ([], "did not confirm current document"),
                    ([[]], "did not confirm current document"),
                    ([[{}]], "did not confirm current document"),
                    ([[{"_ambiguous": False}]], "did not confirm current document"),
                    ([[{"_ambiguous": 0}, {"_ambiguous": 0}]], "did not confirm current document"),
                    ([[{"_ambiguous": 1}]], "ambiguous current document"),
                ):
                    with self.subTest(operation=operation, metadata=metadata):
                        conn.handler = lambda *_: [rows, *metadata]
                        with self.assertRaisesRegex(HttpResponseError, message) as error:
                            read()
                        self.assertEqual(error.exception.status_code, 502)

    def test_invalid_pinned_reranker_does_not_acquire_delegated_credentials(self):
        for profile in (None, "1"):
            with self.subTest(profile=profile), test_sdk.sdk_profile(profile):
                factory = Mock(return_value=StaticTokenCredential("fixture"))
                obo = OnBehalfOf("demo-tenant", "demo-app", credential_factory=factory)
                conn = test_sdk.FakeKusto()
                idx = test_sdk.make_index()
                idx.semantic_search.configurations[0].fabric_reranker = test_sdk.FabricRerankerParameters(kind="webApi")
                with SearchClient("memory://", idx.name, None, index_definition=idx,
                                  fabric_engine=EventhouseEngine(conn), on_behalf_of=obo) as client:
                    with self.assertRaises(ClientAuthenticationError):
                        client.search("fruit", query_type="semantic")
                    with self.assertRaisesRegex(ValueError, "webApi reranker needs url"):
                        client.search("fruit", query_type="semantic", query_source_authorization="assertion")
                factory.assert_not_called()
                self.assertEqual(conn.queries, [])

    def test_pinned_experimental_search_checks_assertion_without_acquiring_credential(self):
        factory = Mock(return_value=StaticTokenCredential("fixture"))
        obo = OnBehalfOf("demo-tenant", "demo-app", credential_factory=factory)
        conn = test_sdk.FakeKusto()
        idx = test_sdk.make_index()
        with test_sdk.sdk_profile(), SearchClient("memory://", idx.name, None, index_definition=idx,
                                                  fabric_engine=EventhouseEngine(conn), on_behalf_of=obo) as client:
            with self.assertRaises(ClientAuthenticationError):
                client.search("title:fruit", query_type="full")
            with self.assertRaisesRegex(test_sdk.PreviewFeatureNotAvailable, "query_type=full"):
                client.search("title:fruit", query_type="full", query_source_authorization="assertion")
            factory.assert_not_called()
            self.assertEqual(conn.queries, [])
            client.search("fruit", query_source_authorization="assertion")
            factory.assert_called_once()

    def test_suggest_and_autocomplete_on_same_client(self):
        idx, docs = secured_index()
        rendezvous = Barrier(2, timeout=5)

        class Engine(LocalEngine):
            def get_index(self, *args):
                rendezvous.wait()
                return super().get_index(*args)

        c = SearchClient("memory://", idx.name, None, fabric_engine=Engine(idx, docs),
                         fabric_identity_resolver=identities)
        with ThreadPoolExecutor(max_workers=2) as pool:
            suggest = pool.submit(c.suggest, "a", "sg", query_source_authorization="a")
            complete = pool.submit(c.autocomplete, "a", "sg", query_source_authorization="b")
            self.assertEqual(suggest.result(), [{"id": "a", "@search.text": "apricot"}])
            self.assertEqual(complete.result(), [{"text": "avocado", "query_plus_text": "avocado"}])

    def test_projection_and_derived_text_follow_schema(self):
        idx, docs = secured_index()
        c = SearchClient("memory://", idx.name, None, fabric_engine=LocalEngine(idx, docs),
                         fabric_identity_resolver=identities, reranker=overlap_reranker)
        auth = {"query_source_authorization": "a"}
        self.assertEqual(c.get_document("a", **auth),
                         {"id": "a", "title": "apricot", "details": [{"summary": "pear"}]})
        self.assertEqual(c.get_document("a", ["details"], **auth), {"details": [{"summary": "pear"}]})
        self.assertEqual(c.suggest("pe", "sg", select=["details"], **auth),
                         [{"@search.text": "pear", "details": [{"summary": "pear"}]}])
        self.assertEqual(c.autocomplete("app", "sg", **auth), [])
        row = next(iter(c.search("pear", select=["id"], highlight_fields="details/summary", **auth)))
        self.assertIn("<em>pear</em>", row["@search.highlights"]["details/summary"][0])
        self.assertEqual(c.get_document_count(**auth), 1)
        for read in (
            lambda: c.get_document("a", ["details/notes"], **auth),
            lambda: c.suggest("a", "sg", select=["owners"], **auth),
            lambda: c.autocomplete("a", "sg", search_fields=["internal"], **auth),
            lambda: c.search("pear", highlight_fields="details/notes", **auth),
            lambda: c.search("*", facets=["internal"], **auth),
            lambda: c.search("pear", query_type="semantic", semantic_configuration_name="ineligible",
                             query_caption="extractive", **auth),
        ):
            with self.assertRaisesRegex(ValueError, "retrievable"):
                read()

    def test_delegated_identity_covers_count_lookup_and_page_fetch(self):
        obo = OnBehalfOf("demo-tenant", "demo-app", credential_factory=lambda a: StaticTokenCredential("user:" + a))
        fixture = test_sdk.TestEventhouseEngine()
        c, conn = fixture.make(rows=fixture.rows(25), obo=obo)
        for read in (lambda: c.search("*"), lambda: c.get_document("d0"), c.get_document_count,
                     lambda: c.suggest("a", "sg"), lambda: c.autocomplete("a", "sg")):
            with self.assertRaises(ClientAuthenticationError):
                read()
        self.assertEqual(conn.creds, [])
        auth = {"query_source_authorization": "a"}
        pager = c.search("*", top=25, select=["title"], **auth)
        self.assertEqual([len(list(p)) for p in pager.by_page()], [10, 10, 5])
        self.assertIsNone(pager.continuation_token)
        self.assertEqual(c.get_document("d0", ["title"], **auth), {"title": "td0"})
        self.assertEqual(c.get_document_count(**auth), 0)
        self.assertGreaterEqual(conn.creds.count("user:a"), 6)
        self.assertEqual(set(conn.creds), {"user:a"})

    def test_broker_denial_does_not_touch_eventhouse(self):
        def deny(_):
            raise ClientAuthenticationError("not authorized")

        obo = OnBehalfOf("demo-tenant", "demo-app", credential_factory=deny)
        c, conn = test_sdk.TestEventhouseEngine().make(obo=obo)
        with self.assertRaises(ClientAuthenticationError):
            c.get_document_count(query_source_authorization="a")
        self.assertEqual(conn.creds, [])


class TestSharedApp(unittest.TestCase):
    def test_shared_window_fallback_requires_operator_override_and_resource_access(self):
        for profile in (None, "1"):
            with self.subTest(profile=profile), test_sdk.sdk_profile(profile):
                idx, docs = secured_index()
                semantic = idx.semantic_search.configurations[0]
                semantic.prioritized_fields.content_fields = [SemanticField(field_name="title")]
                semantic.fabric_reranker = test_sdk.FabricRerankerParameters(kind="feature")
                semantic.fabric_reranker.window = "invalid"
                eng = LocalEngine(idx, docs)
                override = Mock(side_effect=lambda _, passages: [3] * len(passages))
                authz = Mock(return_value=False)
                opts = dict(authorize_resource=authz, fabric_identity_resolver=identities,
                            resolve_principal=lambda _: VerifiedPrincipal("tenant-a", "reader", "a"))
                url = f"https://search.example.com/indexes/{idx.name}/docs/search"
                body = (b'{"search":"apricot","queryType":"semantic","top":1,'
                        b'"reranker":"client-choice","_trusted_reranker_override":true}')
                with patch.object(eng, "get_index", wraps=eng.get_index) as metadata:
                    send = wsgi_transport(SearchApp({idx.name: eng}, max_window=7, reranker=override, **opts))
                    self.assertEqual(send("POST", url, {}, body).status, 403)
                    metadata.assert_not_called()
                    override.assert_not_called()
                    authz.return_value = True
                    response = send("POST", url, {}, body)
                    self.assertEqual(response.status, 200 if profile == "1" else 501)
                    if profile == "1":
                        override.assert_called_once()
                        self.assertEqual([doc["id"] for doc in response.json()["value"]], ["a"])
                    else:
                        override.assert_not_called()
                    send = wsgi_transport(SearchApp({idx.name: eng}, max_window=7, **opts))
                    invalid = send("POST", url, {}, body)
                    self.assertEqual(invalid.status, 400)
                    self.assertIn("window must be a positive integer", invalid.json()["error"]["message"])
                    self.assertNotIn(test_sdk.PREVIEW_ENV, invalid.json()["error"]["message"])

    def test_shared_reranker_preflight_follows_resource_authorization(self):
        for profile in (None, "1"):
            with self.subTest(profile=profile), test_sdk.sdk_profile(profile):
                idx, docs = secured_index()
                semantic = idx.semantic_search.configurations[0]
                semantic.prioritized_fields.content_fields = [SemanticField(field_name="title")]
                semantic.fabric_reranker = test_sdk.FabricRerankerParameters(kind="webApi")
                eng = LocalEngine(idx, docs)
                identity = Mock(side_effect=identities)
                authz = Mock(return_value=False)
                with patch.object(eng, "get_index", wraps=eng.get_index) as metadata:
                    app = SearchApp({idx.name: eng}, authorize_resource=authz, fabric_identity_resolver=identity,
                                    resolve_principal=lambda _: VerifiedPrincipal("tenant-a", "reader", "a"))
                    send = wsgi_transport(app)
                    url = f"https://search.example.com/indexes/{idx.name}/docs/search"
                    body = json.dumps({"search": "pear", "queryType": "semantic"}).encode()
                    denied = send("POST", url, {}, body)
                    self.assertEqual(denied.status, 403)
                    self.assertEqual(denied.json()["error"]["message"], "resource access denied")
                    metadata.assert_not_called()
                    authz.return_value = True
                    invalid = send("POST", url, {}, body)
                    self.assertEqual(invalid.status, 400)
                    self.assertIn("webApi reranker needs url", invalid.json()["error"]["message"])
                    metadata.assert_called_once()
                    identity.assert_not_called()

    def test_shared_rejects_global_definition_and_checks_resource_binding(self):
        idx, docs = secured_index()
        idx.fabric_source_table = "catalog_v1"
        authz = dict(resolve_principal=lambda _: VerifiedPrincipal("tenant-a", "reader", "a"),
                     authorize_resource=lambda p, kind, name, op: name == "catalog")
        eng = LocalEngine(idx, docs)
        with self.assertRaisesRegex(ValueError, "global index_definition"):
            SearchApp({"catalog": eng}, index_definition=idx, **authz)
        for binding, expected in ((None, 400), ({"catalog": "catalog_v1"}, 200),
                                  ({"catalog": "catalog_v2"}, 400)):
            with self.subTest(binding=binding):
                app = SearchApp({"catalog": eng}, index_tables=binding, fabric_identity_resolver=identities, **authz)
                r = wsgi_transport(app)("GET", "https://search.example.com/indexes/catalog/docs/$count", {}, None)
                self.assertEqual(r.status, expected)
                self.assertEqual(r.headers["cache-control"], "no-store")
                if expected == 200:
                    self.assertEqual(r.text(), "1")

    def test_shared_checks_logical_index_and_ignores_backend_pin(self):
        idx, _ = secured_index()
        conn = test_sdk.FakeKusto(lambda csl, p: [[{"Count": 1}], [{"_ambiguous": 0}]])
        engine = EventhouseEngine(conn)
        engine.pin_index(idx)
        registry = idx.to_json()
        registry["name"] = "different"
        conn.registry.append({"kind": "index", "name": idx.name, "definition": registry, "etag": "1", "deleted": False})
        app = SearchApp({idx.name: engine}, resolve_principal=lambda _: VerifiedPrincipal("tenant", "reader", "a"),
                        authorize_resource=lambda *args: True, fabric_identity_resolver=identities)
        call = wsgi_transport(app)
        url = "https://search.example.com/indexes/catalog/docs/$count"
        self.assertEqual(call("GET", url, {}, None).status, 400)
        self.assertEqual(len(conn.queries), 1)
        registry["name"] = idx.name
        self.assertEqual(call("GET", url, {}, None).text(), "1")

    def test_verified_principal_resource_and_fresh_membership(self):
        index, docs = secured_index()
        eng = LocalEngine(index, docs)
        current = {"oid": ALICE}
        seen = []
        app = SearchApp(
            {index.name: eng}, cache_size=128,
            resolve_principal=lambda e: e.get("verified"),
            authorize_resource=lambda p, kind, name, op: (
                seen.append((p.tenant_id, kind, name, op))
                or (p.tenant_id == "tenant-a" and name == index.name and op in {"search", "count", "lookup"})),
            fabric_identity_resolver=lambda _: (current["oid"], ()))

        def send(principal, method, path, headers, body):
            def run(env, start):
                env["verified"] = principal
                return app(env, start)
            return wsgi_transport(run)(method, "https://search.example.com/indexes/catalog" + path, headers, body)

        headers = {"x-ms-query-source-authorization": "b"}
        request = b'{"search":"*","select":"id"}'
        missing = send(None, "POST", "/docs/search", headers, request)
        self.assertEqual((missing.status, missing.headers["cache-control"]), (401, "no-store"))
        denied = VerifiedPrincipal("tenant-b", "reader", "b")
        forbidden = send(denied, "GET", "/docs/$count", {}, None)
        self.assertEqual((forbidden.status, forbidden.headers["cache-control"]), (403, "no-store"))
        user = VerifiedPrincipal("tenant-a", "reader", "a")
        r = send(user, "POST", "/docs/search", headers, request)
        self.assertEqual(r.headers["cache-control"], "no-store")
        self.assertEqual([x["id"] for x in r.json()["value"]], ["a"])
        current["oid"] = BOB
        r = send(user, "POST", "/docs/search", headers, request)
        self.assertEqual([x["id"] for x in r.json()["value"]], ["b"])
        self.assertEqual(seen[-1], ("tenant-a", "indexes", index.name, "search"))
        self.assertEqual(eng.counter["search"], 2)
        not_found = send(user, "GET", "/docs/missing", {}, None)
        self.assertEqual((not_found.status, not_found.headers["cache-control"]), (404, "no-store"))

    def test_endpoint_forwards_caller_policy_for_all_read_routes(self):
        received = []

        def transport(method, url, headers, body):
            received.append(headers.get("x-ms-query-source-authorization"))
            return Response(200, {}, b"1" if "$count" in url else b'{"value":[]}')

        c = SearchClient("https://search.example.com", "docs", None, transport=transport)
        auth = {"x_ms_query_source_authorization": "a"}
        list(c.search("*", **auth))
        c.suggest("a", "sg", **auth)
        c.autocomplete("a", "sg", **auth)
        c.get_document("a", **auth)
        c.get_document_count(**auth)
        self.assertEqual(received, ["a"] * 5)


class TestSchemaAndSnapshot(unittest.TestCase):
    @staticmethod
    def _analyzer_schema(ambiguity):
        idx, _ = secured_index()
        if ambiguity == "declared":
            idx.field("title").analyzer_name = "keyword"
            idx.fields.append(SimpleField(name="fvs_t_title", type="Edm.String"))
        else:
            idx.fields.append(SearchableField(name="details__summary", analyzer_name="keyword"))
        return idx

    def test_eventhouse_registration_rejects_ambiguous_analyzer_columns_before_mutations(self):
        for profile in (None, "1"):
            with test_sdk.sdk_profile(profile):
                conn = test_sdk.FakeKusto()
                with SearchIndexClient("memory://", None, fabric_connection=conn) as client:
                    for save in (client.create_index, client.create_or_update_index):
                        for ambiguity, message in (("declared", "overlaps an SDK-managed"),
                                                   ("generated", "multiple searchable fields")):
                            with self.subTest(profile=profile, method=save.__name__, ambiguity=ambiguity):
                                with self.assertRaisesRegex(ValueError, message):
                                    save(self._analyzer_schema(ambiguity))
                self.assertEqual(conn.cmds, [])
                self.assertEqual(conn.queries, [])

    def test_eventhouse_read_binding_rejects_pinned_and_registered_analyzer_conflicts(self):
        for profile in (None, "1"):
            with test_sdk.sdk_profile(profile):
                for ambiguity in ("declared", "generated"):
                    idx = self._analyzer_schema(ambiguity)
                    conn = test_sdk.FakeKusto()
                    engine = EventhouseEngine(conn)
                    with self.subTest(profile=profile, ambiguity=ambiguity, binding="pinned"):
                        with self.assertRaisesRegex(ValueError, "analyzer column"):
                            with SearchClient("memory://", idx.name, None, index_definition=idx,
                                              fabric_engine=engine) as client:
                                client.get_document_count()
                        self.assertEqual(conn.queries, [])
                    conn.registry.append(dict(kind="index", name=idx.name, definition=idx.to_json(),
                                              deleted=False, etag="existing"))
                    with self.subTest(profile=profile, ambiguity=ambiguity, binding="registry"):
                        with SearchClient("memory://", idx.name, None, fabric_engine=engine) as client:
                            with self.assertRaisesRegex(ValueError, "analyzer column"):
                                client.get_document_count()
                        self.assertEqual(len(conn.queries), 1)
                        self.assertIn("FvsRegistry", conn.queries[0][0])

    def test_eventhouse_sample_builder_rejects_conflicting_schema_without_client_binding(self):
        idx = self._analyzer_schema("declared")
        match = Mock(fields=[])
        with self.assertRaisesRegex(ValueError, "overlaps an SDK-managed"):
            sample_query(idx, match, None, ["id"], 1)
        match.kql.assert_not_called()

    def test_shared_eventhouse_schema_validation_follows_resource_authorization(self):
        for profile in (None, "1"):
            with self.subTest(profile=profile), test_sdk.sdk_profile(profile):
                idx = self._analyzer_schema("declared")
                conn = test_sdk.FakeKusto()
                conn.registry.append(dict(kind="index", name=idx.name, definition=idx.to_json(),
                                          deleted=False, etag="existing"))
                authz = Mock(return_value=False)
                app = SearchApp({idx.name: EventhouseEngine(conn)}, authorize_resource=authz,
                                resolve_principal=lambda _: VerifiedPrincipal("tenant-a", "reader"))
                send = wsgi_transport(app)
                url = f"https://search.example.com/indexes/{idx.name}/docs/$count"
                denied = send("GET", url, {}, None)
                self.assertEqual(denied.status, 403)
                self.assertEqual(denied.json()["error"]["message"], "resource access denied")
                self.assertEqual(conn.queries, [])
                authz.return_value = True
                refused = send("GET", url, {}, None)
                self.assertEqual(refused.status, 400)
                self.assertIn("analyzer column", refused.json()["error"]["message"])
                self.assertEqual(len(conn.queries), 1)
                self.assertIn("FvsRegistry", conn.queries[0][0])

    def test_local_search_and_lookup_copy_only_selected_columns(self):
        idx, docs = secured_index()
        c = SearchClient("memory://", idx.name, None, fabric_engine=LocalEngine(idx, docs),
                         fabric_identity_resolver=identities)
        auth = {"query_source_authorization": "a"}

        from copy import deepcopy
        from fabric_vecsearch.preview.documents import _engine
        with patch.object(_engine, "deepcopy", wraps=deepcopy) as copy:
            self.assertEqual(c.get_document("a", ["id"], **auth), {"id": "a"})
            self.assertEqual([row["id"] for row in c.search("*", select=["id"], **auth)], ["a"])
        self.assertEqual([call.args[0] for call in copy.call_args_list], [{"id": "a"}, {"id": "a"}])

    def test_local_nested_inputs_and_outputs_do_not_alias_stored_rows(self):
        idx, docs = secured_index()
        engine = LocalEngine(idx, docs)
        c = SearchClient("memory://", idx.name, None, fabric_engine=engine, fabric_identity_resolver=identities)
        auth = {"query_source_authorization": "a"}
        docs[0]["details"][0]["summary"] = "changed after construction"
        self.assertEqual(c.get_document("a", ["details"], **auth), {"details": [{"summary": "pear"}]})

        changed = [{"summary": "apple"}]
        c.merge_documents([{"id": "a", "details": changed}])
        changed[0]["summary"] = "changed after merge"
        row = next(iter(c.search("*", select=["details"], **auth)))
        self.assertEqual(row["details"], [{"summary": "apple"}])
        row["details"][0]["summary"] = "changed in a response"
        inspected = engine.docs
        inspected["a"]["details"][0]["summary"] = "changed in diagnostics"
        self.assertEqual(c.get_document("a", ["details"], **auth), {"details": [{"summary": "apple"}]})

    def test_encrypted_reads_release_row_lock_before_unwrap(self):
        try:
            import cryptography  # noqa: F401
        except ImportError:
            self.skipTest("needs cryptography")

        class Wrapper:
            def __init__(self):
                self.entered, self.release = Event(), Event()
                self.wait = False

            def wrap(self, dek):
                return {"value": dek.hex()}

            def unwrap(self, key):
                if self.wait:
                    self.entered.set()
                    if not self.release.wait(5):
                        raise RuntimeError("unwrap timed out waiting for the concurrent delete")
                return bytes.fromhex(key["value"])

        for method in ("search", "lookup"):
            with self.subTest(method=method):
                idx, docs = secured_index()
                idx.field("title").facetable = True
                idx.fields.append(SimpleField(name="note", type="Edm.String"))
                idx.encryption_key = SearchResourceEncryptionKey(
                    key_name="archive", vault_uri="https://vault1.vault.azure.net")
                docs[0]["note"] = "sample"
                wrapper = Wrapper()
                c = SearchClient("memory://", idx.name, None, fabric_engine=LocalEngine(idx, docs, key_wrapper=wrapper),
                                 fabric_identity_resolver=identities)
                auth = {"query_source_authorization": "a"}

                def read():
                    if method == "lookup":
                        return c.get_document("a", ["note"], **auth)
                    rows = c.search("*", select=["note"], facets=["title"], include_total_count=True, **auth)
                    return [r["note"] for r in rows], rows.get_count(), rows.get_facets()["title"]

                wrapper.wait = True
                with ThreadPoolExecutor(max_workers=2) as pool:
                    reader = pool.submit(read)
                    try:
                        self.assertTrue(wrapper.entered.wait(5), "read did not reach the key wrapper")
                        writer = pool.submit(c.delete_documents, [{"id": "a"}])
                        self.assertTrue(writer.result(timeout=2)[0].succeeded)
                    finally:
                        wrapper.release.set()
                    result = reader.result(timeout=5)
                if method == "search":
                    self.assertEqual(result, (["sample"], 1, [{"value": "apricot", "count": 1}]))
                else:
                    self.assertEqual(result, {"note": "sample"})
                self.assertEqual(c.get_document_count(**auth), 0)

    def test_invalid_permission_metadata_is_rejected_on_create_and_load(self):
        idx, _ = secured_index()
        endpoint = "https://cluster.kusto.fabric.microsoft.com"
        for invalid in ("nested", "kind", "type", "disabled", "missing", "nonfilterable"):
            with self.subTest(invalid=invalid):
                definition = idx.to_json()
                acl = definition["fields"][3]
                if invalid == "nested":
                    definition["fields"][4]["fields"].append(definition["fields"].pop(3))
                elif invalid == "kind":
                    acl["permission_filter"] = "unsupported"
                elif invalid == "type":
                    acl["type"] = "Edm.String"
                elif invalid == "disabled":
                    definition["permission_filter_option"] = "disabled"
                elif invalid == "missing":
                    acl.pop("permission_filter")
                    definition["permission_filter_option"] = "enabled"
                else:
                    acl["filterable"] = False
                conn = test_sdk.FakeKusto()
                admin = SearchIndexClient(endpoint, None, fabric_connection=conn)
                with self.assertRaises(ValueError):
                    admin.create_index(_Model.from_dict(definition))
                self.assertEqual(conn.cmds, [])
                conn.registry.append({"kind": "index", "name": idx.name, "definition": definition,
                                      "etag": "1", "deleted": False})
                with self.assertRaises(ValueError):
                    admin.get_index(idx.name)
                with self.assertRaises(ValueError):
                    EventhouseEngine(conn).get_index(idx.name)
        c = SearchClient("memory://", idx.name, None, fabric_engine=LocalEngine(idx),
                         fabric_permission_enforcement="tokenOptional")
        c.upload_documents([{"id": "private", "owners": [ALICE]}, {"id": "public", "owners": ["all"]}])
        self.assertEqual([r["id"] for r in c.search("*")], ["public"])

    def test_local_pages_counts_and_facets_use_one_authorized_snapshot(self):
        idx, docs = secured_index()
        idx.field("title").facetable = True
        docs.append({"id": "c", "title": "apple", "owners": [ALICE]})
        c = SearchClient("memory://", idx.name, None, fabric_engine=LocalEngine(idx, docs),
                         fabric_identity_resolver=identities, page_size=1)
        auth = {"query_source_authorization": "a"}
        result = c.search("*", top=5, include_total_count=True, facets=["title"], **auth)
        pages = result.by_page()
        self.assertEqual([row["id"] for row in next(pages)], ["a"])
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(c.merge_documents, [{"id": "c", "title": "blueberry", "owners": [BOB]}]).result(timeout=5)
        self.assertEqual([(row["id"], row["title"]) for page in pages for row in page], [("c", "apple")])
        self.assertEqual(result.get_count(), 2)
        self.assertEqual({item["value"] for item in result.get_facets()["title"]}, {"apple", "apricot"})
        self.assertEqual(c.get_document_count(**auth), 1)
        with self.assertRaises(ResourceNotFoundError):
            c.get_document("c", **auth)

    def test_local_count_is_consistent_with_overlapping_write(self):
        idx, docs = secured_index()
        engine = LocalEngine(idx, docs)
        c = SearchClient("memory://", idx.name, None, fabric_engine=engine, fabric_identity_resolver=identities)
        entered, release = Event(), Event()
        from fabric_vecsearch.preview.documents import _odata
        real_matches = _odata.matches

        def pause_check(*args):
            if not entered.is_set():
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("timed out waiting for the concurrent write")
            return real_matches(*args)

        with patch.object(_odata, "matches", side_effect=pause_check), ThreadPoolExecutor(max_workers=2) as pool:
            count = pool.submit(c.get_document_count, query_source_authorization="a")
            try:
                self.assertTrue(entered.wait(5))
                write = pool.submit(c.merge_documents, [{"id": "b", "owners": [ALICE]}])
                self.assertTrue(write.result(timeout=5)[0].succeeded)
            finally:
                release.set()
            self.assertEqual(count.result(timeout=5), 1)
        self.assertEqual(c.get_document_count(query_source_authorization="a"), 2)


class TestVectorizerDestinations(unittest.TestCase):
    @test_sdk.sdk_profile("1")
    def test_shared_app_uses_operator_credential_only_for_approved_vectorizers(self):
        for kind, origin, audience in (("web", "https://emb.example.com", "api://embedding"),
                                       ("aml", "https://ml.example.com", "https://ml.azure.com")):
            with self.subTest(kind=kind):
                idx = test_sdk.make_index(semantic=False)
                if kind == "web":
                    model = WebApiVectorizer(vectorizer_name="custom", web_api_parameters=WebApiVectorizerParameters(
                        url=origin + "/embed", auth_resource_id=audience))
                else:
                    model = AzureMachineLearningVectorizer(
                        vectorizer_name="custom", aml_parameters=AzureMachineLearningParameters(
                            scoring_uri=origin + "/embed"))
                idx.vector_search.vectorizers = [model]
                idx.vector_search.profiles[0].vectorizer_name = "custom"
                conn = test_sdk.FakeKusto(lambda csl, params: [[
                    {"id": "a", "title": "apricot", "rank": 1, "score": 1.0, "_present": True}],
                    [{"_ambiguous": 0}]] if "fvs_ranked" in csl else None)
                conn.registry.append({"kind": "index", "name": idx.name, "definition": idx.to_json(),
                                      "etag": "1", "deleted": False})
                operator_scopes, delegated_scopes, backend_scopes, sent = [], [], [], []
                conn.cred = wrap(CallableTokenCredential(lambda s: backend_scopes.append(s) or "backend-stub"))
                obo = OnBehalfOf("demo-tenant", "demo-app", credential_factory=lambda _: CallableTokenCredential(
                    lambda s: delegated_scopes.append(s) or "delegated-stub"))
                operator = CallableTokenCredential(lambda s: operator_scopes.append(s) or "operator-stub")

                def transport(method, url, headers, body):
                    sent.append((url, headers.get("Authorization")))
                    vec = [1.0] * test_sdk.DIM
                    result = ({"embeddings": [vec]} if kind == "aml" else
                              {"values": [{"data": {"vector": vec}}]})
                    return Response(200, {}, json.dumps(result).encode())

                options = dict(resolve_principal=lambda _: VerifiedPrincipal("tenant", "reader", "assertion"),
                               authorize_resource=lambda *args: True, on_behalf_of=obo, transport=transport,
                               fabric_allowed_vectorizer_destinations={origin: audience})
                url = "https://search.example.com/indexes/docs/docs/search"
                body = b'{"select":"title","vectorQueries":[{"kind":"text","text":"fruit","fields":"contentVector"}]}'
                eng = EventhouseEngine(conn)
                without = wsgi_transport(SearchApp({"docs": eng}, **options))("POST", url, {}, body)
                self.assertEqual(without.status, 400)
                self.assertEqual(sent, [])
                app = SearchApp({"docs": eng}, vectorizer_credential=operator, **options)
                r = wsgi_transport(app)("POST", url, {}, body)
                self.assertEqual(r.status, 200, r.text())
                self.assertEqual([row["title"] for row in r.json()["value"]], ["apricot"])
                denied = SearchApp({"docs": eng}, vectorizer_credential=operator,
                                   **dict(options, fabric_allowed_vectorizer_destinations={}))
                self.assertEqual(wsgi_transport(denied)("POST", url, {}, body).status, 400)
                self.assertEqual(sent, [(origin + "/embed", "Bearer operator-stub")])
                self.assertEqual(operator_scopes, [audience + "/.default"])
                self.assertEqual(set(delegated_scopes), {KUSTO_SCOPE})
                self.assertEqual(backend_scopes, [])

    def test_profile_never_permits_unapproved_vectorizer_or_requests_credentials(self):
        idx = test_sdk.make_index(semantic=False)
        idx.vector_search.vectorizers = [WebApiVectorizer(
            vectorizer_name="custom", web_api_parameters=WebApiVectorizerParameters(
                url="https://emb.example.com/embed", auth_resource_id="api://embedding"))]
        idx.vector_search.profiles[0].vectorizer_name = "custom"
        token = Mock()
        send = Mock()
        request = {"vector_queries": [test_sdk.VectorizableTextQuery(text="fruit")]}
        for profile in (None, "1"):
            with self.subTest(profile=profile), test_sdk.sdk_profile(profile):
                eng = LocalEngine(idx)
                with SearchClient("memory://", idx.name, CallableTokenCredential(token),
                                  fabric_engine=eng, transport=send) as client:
                    with self.assertRaisesRegex(ValueError, "origin and audience must be approved") as denied:
                        list(client.search(**request))
                    self.assertNotIn(test_sdk.PREVIEW_ENV, str(denied.exception))
                    self.assertEqual(eng.counter.get("search", 0), 0)
        token.assert_not_called()
        send.assert_not_called()

    def test_web_and_aml_require_exact_approved_origin_and_audience(self):
        scopes, calls = [], []

        def send(method, url, headers, body):
            calls.append((url, json.loads(body)))
            if url == "https://ml.example.com/score":
                return Response(200, {}, b'{"embeddings":[[0.5,1.0]]}')
            return Response(200, {}, b'{"values":[{"data":{"vector":[0.5,1.0]}}]}')

        http = HttpPipeline(transport=send)
        cred = wrap(CallableTokenCredential(lambda scope: scopes.append(scope) or "fixture"))
        web = WebApiVectorizer(vectorizer_name="web", web_api_parameters=WebApiVectorizerParameters(
            url="https://emb.example.com/embed", auth_resource_id="api://embedding"))
        aml = AzureMachineLearningVectorizer(vectorizer_name="aml", aml_parameters=AzureMachineLearningParameters(
            scoring_uri="https://ml.example.com/score"))
        for model in (web, aml):
            with self.assertRaisesRegex(ValueError, "approved"):
                QueryVectorizer(http, cred).embed("fruit", model)
            with self.assertRaisesRegex(ValueError, "approved"):
                QueryVectorizer(http, cred).embed_image(model, url="https://images.example.com/sample.png")
        with self.assertRaises(ValueError):
            QueryVectorizer(http, cred, allowed_destinations={"https://*.example.com": "api://embedding"})
        wrong = QueryVectorizer(http, cred, allowed_destinations={"https://emb.example.com": "api://other"})
        with self.assertRaisesRegex(ValueError, "approved"):
            wrong.embed("fruit", web)
        self.assertEqual((scopes, calls), ([], []))
        approved = QueryVectorizer(http, cred, allowed_destinations={
            "https://emb.example.com": "api://embedding", "https://ml.example.com": "https://ml.azure.com",
        })
        self.assertEqual(approved.embed("fruit", web), [0.5, 1.0])
        self.assertEqual(approved.embed_image(aml, url="https://images.example.com/sample.png"), [0.5, 1.0])
        self.assertEqual(scopes, ["api://embedding/.default", "https://ml.azure.com/.default"])
        self.assertEqual([url for url, _ in calls], ["https://emb.example.com/embed", "https://ml.example.com/score"])

    def test_unauthenticated_web_requires_explicit_no_token_binding(self):
        calls = []

        def send(method, url, headers, body):
            calls.append(headers)
            return Response(200, {}, b'{"values":[{"data":{"vector":[1.0,0.5]}}]}')

        http = HttpPipeline(transport=send)
        web = WebApiVectorizer(vectorizer_name="web", web_api_parameters=WebApiVectorizerParameters(
            url="https://emb.example.com/embed"))
        approved = QueryVectorizer(http, None, allowed_destinations={"https://emb.example.com": None})
        self.assertEqual(approved.embed("fruit", web), [1.0, 0.5])
        self.assertNotIn("Authorization", calls[0])
        web.web_api_parameters.http_headers = {"Authorization": "Bearer fixture"}
        with self.assertRaises(ValueError):
            approved.embed("fruit", web)
        self.assertEqual(len(calls), 1)


class TestEventhouseCompletion(unittest.TestCase):
    def setUp(self):
        policy = patch.dict(_destinations._KUSTO_TRUSTED, {KUSTO_HOST: False}, clear=True)
        policy.start()
        self.addCleanup(policy.stop)

    def test_complete_and_partial_status_contract(self):
        ok = ["2026-12-21", 4, "Info", 0, "Completed"]
        partial = ["2026-12-21", 2, "Error", 1, "Incomplete"]
        responses = iter([
            kusto_response(["Count"], [[3]], [ok]),
            kusto_response(["Count"], [[1]], [ok, partial]),
            kusto_response(["Count"], [[1]], include_status=False),
            kusto_response(["Count"], [[1]], [["2026-12-21", None, "Info", 0, "Unknown"]]),
        ])
        opts = []

        def send(method, url, headers, body):
            opts.append(json.loads(json.loads(body)["properties"])["Options"])
            return next(responses)

        conn = KustoConnection("https://cluster.kusto.fabric.microsoft.com", "docs",
                               wrap(StaticTokenCredential("fixture")), HttpPipeline(transport=send))
        self.assertEqual(conn.query("Catalog | count", options={"deferpartialqueryfailures": False}), [[{"Count": 3}]])
        for _ in range(3):
            with self.assertRaises(EventhouseQueryError):
                conn.query("Catalog | count")
        self.assertTrue(all(o["deferpartialqueryfailures"] is True for o in opts))

    def test_partial_registry_response_produces_no_count(self):
        idx, _ = secured_index()
        calls = []

        def send(method, url, headers, body):
            calls.append(url)
            return kusto_response(["name", "definition", "etag"], [[idx.name, idx.to_json(), "1"]],
                                  [["2026-12-21", 2, "Error", 1, "Incomplete"]])

        conn = KustoConnection("https://cluster.kusto.fabric.microsoft.com", "docs",
                               wrap(StaticTokenCredential("fixture")), HttpPipeline(transport=send))
        app = SearchApp({idx.name: EventhouseEngine(conn)},
                        resolve_principal=lambda _: VerifiedPrincipal("tenant", "reader"),
                        authorize_resource=lambda *args: True)
        r = wsgi_transport(app)("GET", "https://search.example.com/indexes/catalog/docs/$count", {}, None)
        self.assertEqual((r.status, r.headers["cache-control"]), (502, "no-store"))
        self.assertEqual(len(calls), 1)


class TestOutboundDestinations(unittest.TestCase):
    def setUp(self):
        policy = patch.dict(_destinations._KUSTO_TRUSTED, clear=True)
        policy.start()
        self.addCleanup(policy.stop)

    def test_hosted_kusto_alias_is_refused_before_provider_use(self):
        scopes, calls = [], []
        cred = CallableTokenCredential(lambda scope: scopes.append(scope) or "fixture")
        trust_kusto_hosts(KUSTO_HOST, allow_generic_audience=True)
        for audience in ("kusto", "kusto/", "kusto/.default", "KUSTO/.DEFAULT", "kusto/.default/"):
            with self.subTest(audience=audience), self.assertRaisesRegex(ValueError, "direct Eventhouse"):
                SearchClient("https://search.example.com", "docs", cred, audience=audience,
                             transport=lambda *args: calls.append(args))
        self.assertEqual((scopes, calls), ([], []))

    def test_kusto_approval_and_generic_audience_are_separate_operator_decisions(self):
        scopes, calls = [], []
        cred = CallableTokenCredential(lambda scope: scopes.append(scope) or "fixture")

        def send(method, url, headers, body):
            calls.append((method, url))
            return kusto_response(["Count"], [[7]])

        kwargs = dict(database="db", transport=send)
        clients = (
            lambda uri: SearchClient(uri, "docs", cred, **kwargs),
            lambda uri: SearchIndexClient(uri, cred, **kwargs),
            lambda uri: SearchIndexerClient(uri, cred, **kwargs),
            lambda uri: KnowledgeBaseRetrievalClient(uri, "kb", cred, **kwargs),
        )
        for make in clients:
            with self.assertRaisesRegex(ValueError, "explicitly approved"):
                make(KUSTO)
        trust_kusto_hosts(KUSTO_HOST)
        with SearchIndexClient(KUSTO, cred, **kwargs) as admin:
            self.assertEqual(admin.get_search_client("docs")._rt.engine.conn.scope, KUSTO + "/.default")
        ix = SearchIndexerClient(KUSTO, cred, **kwargs)
        self.addCleanup(ix.close)
        with self.assertRaisesRegex(ValueError, "explicitly approved"):
            ix._kusto("https://another.kusto.fabric.microsoft.com", "source")
        with self.assertRaisesRegex(ValueError, "not enabled"):
            SearchClient(KUSTO, "docs", cred, audience=KUSTO_SCOPE, **kwargs)
        self.assertEqual((scopes, calls), ([], []))
        self.assertEqual(ix._kusto(KUSTO, "source").query("Catalog | count"), [[{"Count": 7}]])
        self.assertEqual(scopes, [KUSTO + "/.default"])

        trust_kusto_hosts(KUSTO_HOST, allow_generic_audience=True)
        direct = SearchClient(KUSTO, "docs", cred, audience=KUSTO_SCOPE, **kwargs)
        self.addCleanup(direct.close)
        self.assertEqual(direct._rt.engine.conn.query("Catalog | count"), [[{"Count": 7}]])
        self.assertEqual(scopes, [KUSTO + "/.default", KUSTO_SCOPE])
        self.assertEqual(calls, [("POST", KUSTO + "/v1/rest/query")] * 2)
        with self.assertRaisesRegex(ValueError, "requires|need|only supported"):
            SearchClient("https://endpoint.example.com", "docs", cred, transport=send, audience=KUSTO_SCOPE)
        sovereign = "fixture.kusto.usgovcloudapi.net"
        with self.assertRaisesRegex(ValueError, "cluster-scoped"):
            trust_kusto_hosts(sovereign, allow_generic_audience=True)

    def test_native_connectors_approve_destinations_before_token_use(self):
        def refuse(method, url, headers, body):
            self.fail("a disallowed destination must not reach the transport")

        http = HttpPipeline(transport=refuse)
        cred = wrap(StaticTokenCredential("fixture"))
        trust_kusto_hosts(KUSTO_HOST)
        cluster = KUSTO
        self.assertEqual(KustoConnection(cluster, "db", cred, http).scope, cluster + "/.default")
        for url, scope in (("https://cluster.example.com", None), (cluster + ":8443", None),
                           (cluster + "/path", None), (cluster + "?", None), (cluster + "#", None),
                           (cluster, "https://different.kusto.fabric.microsoft.com")):
            with self.assertRaises(ValueError):
                KustoConnection(url, "db", cred, http, audience=scope)
        ds = SearchIndexerDataSourceConnection(
            name="d", type="azureblob", connection_string="uri=https://files.example.com",
            container=SearchIndexerDataContainer(name="docs"))
        with self.assertRaises(ValueError):
            list(Reader(ds, http, cred).read(None))
        with self.assertRaises(ValueError):
            KeyVaultKeyWrapper(http, cred, SearchResourceEncryptionKey(
                key_name="archive", vault_uri="https://keys.example.com"))

    def test_search_table_target_settings_do_not_approve_a_host(self):
        trust_kusto_hosts(KUSTO_HOST)
        opts = {"target": {"eventhouse": "https://unapproved.kusto.fabric.microsoft.com", "database": "db"}}
        with self.assertRaisesRegex(ValueError, "explicitly approved"):
            SearchTable("docs", key="id", text="body", options=opts)
        st = SearchTable("docs", key="id", text="body", eventhouse=KUSTO, database="db",
                         credential=CallableTokenCredential(lambda _: self.fail("unexpected token request")))
        self.addCleanup(st.index_client.close)
        self.addCleanup(st.indexer_client.close)
        self.addCleanup(st.client.close)
        self.assertEqual(st.index_client._conn.scope, KUSTO + "/.default")
        self.assertEqual(st.indexer_client._conn.scope, KUSTO + "/.default")
        self.assertEqual(st.client._rt.engine.conn.scope, KUSTO + "/.default")

    def test_storage_uses_platform_destination_and_fixed_audience(self):
        from fabric_vecsearch.preview.documents.credentials import CallableTokenCredential
        scopes, calls = [], []

        def transport(method, url, headers, body):
            calls.append((method, url))
            return Response(200, {}, b"<EnumerationResults><Blobs /></EnumerationResults>")

        ds = SearchIndexerDataSourceConnection(
            name="d", type="azureblob", connection_string="uri=https://account.blob.core.windows.net",
            container=SearchIndexerDataContainer(name="docs"))
        cred = wrap(CallableTokenCredential(lambda s: scopes.append(s) or "fixture"))
        list(Reader(ds, HttpPipeline(transport=transport), cred).read(None))
        self.assertEqual(scopes, ["https://storage.azure.com/.default"])
        self.assertEqual(calls, [("GET", "https://account.blob.core.windows.net/docs?restype=container&comp=list&prefix=")])

    def test_custom_skill_origin_and_audience_contract(self):
        calls = []

        def transport(method, url, headers, body):
            calls.append((method, url))
            return Response(200, {}, json.dumps({"values": [{"recordId": "0", "data": {"label": "fruit"}}]}).encode())

        url = "https://skill.example.com/classify"
        skill = WebApiSkill(inputs=[], outputs=[], uri=url, auth_resource_id="api://classify")
        http = HttpPipeline(transport=transport)
        cred = wrap(StaticTokenCredential("fixture"))
        with self.assertRaises(ValueError):
            SkillRunner(http, cred)._WebApiSkill(skill, [{"word": "pear"}])
        wrong_audience = SkillRunner(http, cred, allowed_skill_destinations={"https://skill.example.com": "api://other"})
        with self.assertRaises(ValueError):
            wrong_audience._WebApiSkill(skill, [{"word": "pear"}])
        runner = SkillRunner(http, cred, allowed_skill_destinations={"https://skill.example.com": "api://classify"})
        self.assertEqual(runner._WebApiSkill(skill, [{"word": "pear"}]), [{"label": "fruit"}])
        self.assertEqual(calls, [("POST", url)])

    def test_ordinary_redirect_is_not_followed(self):
        calls = []

        def transport(method, url, headers, body):
            calls.append(url)
            return Response(307, {"location": "https://different.example.com/search"}, b"")

        http = HttpPipeline(transport=transport)
        url = "https://service.example.com/search"
        with self.assertRaises(HttpResponseError) as err:
            http.send("POST", url, {"Authorization": "Bearer fixture"}, json_body={"query": "fruit"})
        self.assertEqual(err.exception.status_code, 307)
        self.assertEqual(calls, [url])

    def test_delta_requires_trusted_reader(self):
        ds = SearchIndexerDataSourceConnection(
            name="d", type="fabricLakehouseTable", connection_string="workspace=ws;item=lake",
            container=SearchIndexerDataContainer(name="docs"))
        with self.assertRaisesRegex(ValueError, "fabric_delta_reader"):
            list(Reader(ds, None, None).read(None))
        seen = []
        read = Reader(ds, None, None, delta_reader=lambda *args: seen.append(args) or [{"id": "a"}])
        self.assertEqual(list(read.read(None)), [({"id": "a"}, False)])
        self.assertEqual(seen, [("ws", "lake", "docs")])

    def test_eventhouse_does_not_request_result_caching(self):
        calls = []

        def transport(method, url, headers, body):
            calls.append(json.loads(json.loads(body)["properties"])["Options"])
            return kusto_response(["id"], [], additional=[(["_ambiguous"], [[0]])])

        idx, _ = secured_index()
        http = HttpPipeline(transport=transport)
        trust_kusto_hosts(KUSTO_HOST)
        conn = KustoConnection("https://cluster.kusto.fabric.microsoft.com", "db",
                               wrap(StaticTokenCredential("fixture")), http)
        c = SearchClient(conn.uri, idx.name, None, index_definition=idx,
                         fabric_engine=EventhouseEngine(conn, results_cache_max_age="00:01:00"),
                         fabric_identity_resolver=identities)
        list(c.search("*", query_source_authorization="a"))
        self.assertEqual(calls, [{"servertimeout": "00:01:00", "deferpartialqueryfailures": True}])


class TestRevocation(unittest.TestCase):
    def test_decrypt_rechecks_wrapper_and_cross_instance_retirement(self):
        try:
            import cryptography  # noqa: F401
        except ImportError:
            self.skipTest("needs cryptography")

        class Wrapper:
            permitted = True

            def wrap(self, dek):
                return {"value": dek.hex()}

            def unwrap(self, key):
                if not self.permitted:
                    raise ClientAuthenticationError("wrapper denied this key")
                return bytes.fromhex(key["value"])

        key = SearchResourceEncryptionKey(key_name="archive", vault_uri="https://vault1.vault.azure.net")
        index = SearchIndex(name="docs", fields=[
            SimpleField(name="id", key=True, type="Edm.String"),
            SimpleField(name="note", type="Edm.String"),
        ], encryption_key=key)
        active, keys = {}, {}
        wrapper = Wrapper()

        def cipher():
            return FieldCipher(index, wrapper, lambda: active.get("record"), lambda w: active.update(record=w),
                               load_keys=lambda: dict(keys),
                               save_key=lambda i, w: keys.pop(i) if w is None else keys.update({i: w}))

        reader, admin = cipher(), cipher()
        encrypted = admin.encrypt_doc({"id": "a", "note": "sample"})
        self.assertEqual(reader.decrypt_doc(encrypted)["note"], "sample")
        wrapper.permitted = False
        with self.assertRaises(ClientAuthenticationError):
            reader.decrypt_doc(encrypted)
        wrapper.permitted = True
        admin.add_data_key()
        self.assertEqual(reader.decrypt_doc(encrypted)["note"], "sample")
        admin.retire_data_keys()
        with self.assertRaises(DataKeyMissing):
            reader.decrypt_doc(encrypted)
