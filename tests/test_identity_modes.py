"""Who a search runs as: an agent's own identity with user_id=, or the user with user_token=/user_assertion=."""
import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from test_sdk import FakeKusto
from fabric_search import ClientAuthenticationError, SearchClient
from fabric_search._engines.engine import EventhouseEngine
from fabric_search._http import Response
from fabric_search.identity import CallableTokenCredential, OnBehalfOf, StaticTokenCredential
from fabric_search.indexes import SearchIndexClient
from fabric_search.knowledgebases import KnowledgeBase, KnowledgeBaseClient, KnowledgeSource
from fabric_search.indexes.models import EncryptionKey, SearchableField, SearchIndex, SimpleField

GUID = "00000000-0000-0000-0000-0000000000{:02d}"
ALICE, BOB, TEAM, OTHER = (GUID.format(i) for i in (1, 2, 10, 11))
DOCS = [{"id": "a", "title": "alice plan", "users": [ALICE], "groups": []},
        {"id": "t", "title": "team plan", "users": [], "groups": [TEAM]},
        {"id": "p", "title": "public plan", "users": ["all"], "groups": []},
        {"id": "b", "title": "bob plan", "users": [BOB], "groups": [OTHER]}]


def make_index(**kw):
    return SearchIndex(name="plans", fields=[
        SimpleField(name="id", type="Edm.String", key=True), SearchableField(name="title"),
        SimpleField(name="users", type="Collection(Edm.String)", filterable=True, permission_filter="userIds"),
        SimpleField(name="groups", type="Collection(Edm.String)", filterable=True, permission_filter="groupIds")], **kw)


def ids(results):
    return {r["id"] for r in results}


class TestAgentMode(unittest.TestCase):
    """The query runs as the application; the SDK keeps what the named user may read."""

    def test_groups_from_the_caller(self):
        client = SearchClient.from_documents(make_index(), DOCS)
        self.assertEqual(ids(client.search("plan", user_id=ALICE, group_ids=[TEAM])), {"a", "t", "p"})
        self.assertEqual(ids(client.search("plan", user_id=BOB, group_ids=[])), {"b", "p"})
        self.assertEqual(client.get_document_count(user_id=ALICE, group_ids=[TEAM]), 3)
        self.assertEqual(ids(client.search("plan")), {"p"}, "without a user only public documents are visible")

    def test_groups_from_microsoft_graph_with_the_application_identity(self):
        scopes, calls = [], []

        def transport(method, url, headers, body):
            calls.append((method, url, json.loads(body) if body else None))
            return Response(200, {}, json.dumps({"value": [TEAM], "id": ALICE}).encode())
        agent = CallableTokenCredential(lambda scope: scopes.append(scope) or "agent-token")
        client = SearchClient.from_documents(make_index(), DOCS, credential=agent, transport=transport)
        self.assertEqual(ids(client.search("plan", user_id=ALICE)), {"a", "t", "p"})
        self.assertTrue(calls and all(u.startswith("https://graph.microsoft.com/v1.0/") and ALICE in u for _, u, _ in calls))
        self.assertEqual(set(scopes), {"https://graph.microsoft.com/.default"})

    def test_eventhouse_receives_the_filter_and_no_user_credential(self):
        conn = FakeKusto()
        client = SearchClient(None, "plans", index_definition=make_index(), engine=EventhouseEngine(conn))
        list(client.search("plan", user_id=ALICE, group_ids=[TEAM]))
        self.assertEqual(set(conn.creds), {None})
        self.assertTrue(any("set_intersect(todynamic(users)" in csl and ALICE in csl and TEAM in csl
                            for csl, _ in conn.queries))

    def test_malformed_identities_are_refused(self):
        client = SearchClient.from_documents(make_index(), DOCS)
        for bad in (None, "", " ", "alice@contoso.com", "all", f"{ALICE}' or 1==1", 7):
            for read in (lambda **k: list(client.search("plan", **k)), lambda **k: client.get_document("a", **k),
                         lambda **k: client.get_document_count(**k)):
                with self.subTest(user_id=bad), self.assertRaises((ValueError, ClientAuthenticationError)):
                    read(user_id=bad, group_ids=[])
        with self.assertRaises(ClientAuthenticationError):
            client.search("plan", user_id=ALICE, group_ids=["team-a"])
        with self.assertRaisesRegex(ValueError, "goes with user_id"):
            client.search("plan", group_ids=[TEAM])


class TestDelegatedMode(unittest.TestCase):
    """The query runs as the user."""

    def client(self, **kw):
        conn = FakeKusto()
        kw = {"identity_resolver": lambda user: (ALICE, [TEAM]), **kw}
        return SearchClient(None, "plans", StaticTokenCredential("agent"), index_definition=make_index(),
                            engine=EventhouseEngine(conn), **kw), conn

    def test_user_token_sends_every_query_as_the_user(self):
        client, conn = self.client()
        list(client.search("plan", user_token="eventhouse-token-of-alice"))
        client.get_document_count(user_token="eventhouse-token-of-alice")
        self.assertEqual(set(conn.creds), {"eventhouse-token-of-alice"})

    def test_user_assertion_is_exchanged(self):
        obo = OnBehalfOf("tenant", "app", credential_factory=lambda a: StaticTokenCredential("exchanged:" + a))
        client, conn = self.client(on_behalf_of=obo)
        list(client.search("plan", user_assertion="api-token"))
        self.assertEqual(set(conn.creds), {"exchanged:api-token"})
        with self.assertRaisesRegex(ClientAuthenticationError, "own token"):
            client.search("plan", user_id=ALICE)
        with self.assertRaises(ClientAuthenticationError):
            self.client()[0].search("plan", user_assertion="api-token")

    def test_missing_user_never_falls_back_to_the_application(self):
        client, conn = self.client()
        for empty in (None, "", "  "):
            for name in ("user_token", "user_assertion"):
                for read in (lambda **k: list(client.search("plan", **k)), lambda **k: client.get_document("a", **k),
                             lambda **k: client.get_document_count(**k)):
                    with self.subTest(name=name, value=empty), self.assertRaises((ValueError, ClientAuthenticationError)):
                        read(**{name: empty})
        strict, strict_conn = self.client(require_user_identity=True)
        for read in (lambda: list(strict.search("plan")), lambda: strict.get_document("a"), strict.get_document_count):
            with self.assertRaisesRegex(ClientAuthenticationError, "only reads for a user"):
                read()
        self.assertEqual((conn.queries, strict_conn.queries), ([], []))

    def test_rejected_user_token_is_not_retried_as_the_application(self):
        client, conn = self.client()

        def deny(csl, params):
            raise ClientAuthenticationError("Unauthorized", status_code=401)
        conn.handler = deny
        with self.assertRaises(ClientAuthenticationError):
            list(client.search("plan", user_token="expired"))
        self.assertEqual(set(conn.creds), {"expired"})

    def test_one_identity_per_read(self):
        client, _ = self.client()
        with self.assertRaisesRegex(ValueError, "only one"):
            client.search("plan", user_token="t", user_id=ALICE)
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            client.search("plan", user_token="t", elevated_read=True)

    def test_encrypted_indexes_need_the_application_identity(self):
        index = make_index(encryption_key=EncryptionKey(key_name="k", vault_url="https://kv.vault.azure.net"))
        client = SearchClient(None, "plans", index_definition=index, engine=EventhouseEngine(FakeKusto()),
                              identity_resolver=Mock())
        with self.assertRaisesRegex(ValueError, "encrypted"):
            client.search("plan", user_token="t")


class TestOnBehalfOf(unittest.TestCase):
    def test_certificate_file_is_read_for_azure_identity(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "api.pem")
            with open(path, "wb") as fh:
                fh.write(b"PEM")
            azure = Mock()
            azure.OnBehalfOfCredential.return_value = StaticTokenCredential("t")
            with patch("fabric_search.identity._identity", return_value=azure):
                OnBehalfOf("tenant", "app", client_certificate_path=path).credential_for("Bearer assertion")
        azure.OnBehalfOfCredential.assert_called_once_with("tenant", "app", user_assertion="assertion",
                                                           client_certificate=b"PEM")


class TestKnowledgeBase(unittest.TestCase):
    def test_user_is_checked_before_the_question_reaches_a_model(self):
        conn, seen = FakeKusto(), []
        admin = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, _connection=conn)
        admin.create_or_update_knowledge_source(KnowledgeSource(name="web", kind="web"))
        admin.create_or_update_knowledge_base(KnowledgeBase(name="kb", knowledge_sources=["web"], reasoning_effort="low"))
        client = KnowledgeBaseClient("https://x.kusto.fabric.microsoft.com", "kb", None, _connection=conn,
                                     require_user_identity=True, chat_model=lambda *a, **k: seen.append(a) or "{}",
                                     web_search=lambda *a: seen.append(a) or [])
        for user in ({}, {"user_token": None}, {"user_id": ""}, {"user_assertion": " "}):
            with self.subTest(user), self.assertRaises(ClientAuthenticationError):
                client.retrieve("salaries", **user)
        self.assertEqual(seen, [])


class TestElevatedRead(unittest.TestCase):
    def test_needs_permission_on_the_client(self):
        with self.assertRaisesRegex(ClientAuthenticationError, "allow_elevated_read"):
            SearchClient.from_documents(make_index(), DOCS).search("plan", elevated_read=True)
        client = SearchClient.from_documents(make_index(), DOCS, allow_elevated_read=True)
        self.assertEqual(ids(client.search("plan", elevated_read=True)), {"a", "b", "p", "t"})


if __name__ == "__main__":
    unittest.main()
