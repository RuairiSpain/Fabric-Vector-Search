"""Tests for the security review fixes in the client SDK and the reference server.

Run from experiments/search-preview:  python3 tests/test_review_fixes.py
No network is used.
"""
import io
import json
import os
import sys
import unittest
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if os.environ.get("FVS_TEST_INSTALLED") != "1":
    sys.path.insert(0, os.path.join(HERE, "..", "python"))
    sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore", category=UserWarning)

from test_sdk_tiers import GUID, USERS, hotel_docs, hotel_index, local  # noqa: E402
from fabric_vecsearch.preview.documents import ResourceNotFoundError  # noqa: E402,F401
from fabric_vecsearch.preview.documents._http import HttpPipeline, Response, check_secure  # noqa: E402
from fabric_vecsearch.preview.documents.indexes._index_client import validate_index  # noqa: E402
from fabric_vecsearch.preview.documents.indexes.models import (  # noqa: E402
    FabricSensitivityLabel, SearchResourceEncryptionKey, SimpleField)


def secured_index(**kw):
    idx = hotel_index(name="sec", permission_filter_option="enabled", fabric_sensitivity_label_field="label",
                      extra_fields=[SimpleField(name="userIds", type="Collection(Edm.String)", filterable=True,
                                                permission_filter="userIds"),
                                    SimpleField(name="groupIds", type="Collection(Edm.String)", filterable=True,
                                                permission_filter="groupIds"),
                                    SimpleField(name="label", type="Edm.String", filterable=True)], **kw)
    validate_index(idx)
    docs = hotel_docs(40)
    for i, d in enumerate(docs):
        d["userIds"] = [[GUID.format(1)], [GUID.format(2)], ["all"], []][i % 4]
        d["groupIds"] = [[], [], [], [GUID.format(10)]][i % 4]
        d["label"] = "secret" if i % 8 == 0 else None
    return idx, docs


try:
    import cryptography  # noqa: F401
    HAVE_CRYPTO = True
except ImportError:  # pragma: no cover
    HAVE_CRYPTO = False

LABELS = [FabricSensitivityLabel(label_id="secret", allowed_principals=[GUID.format(1)])]


class TestKeyVault(unittest.TestCase):
    def wrapper(self, sent):
        from fabric_vecsearch.preview.documents._crypto import KeyVaultKeyWrapper
        from fabric_vecsearch.preview.documents.credentials import StaticTokenCredential, wrap

        def transport(method, url, headers, body):
            sent.append(url)
            return Response(200, {}, json.dumps({"kid": "x", "value": "AAAA"}).encode())
        key = SearchResourceEncryptionKey(key_name="k", vault_uri="https://kv.vault.azure.net")
        return KeyVaultKeyWrapper(HttpPipeline(transport=transport), wrap(StaticTokenCredential("t")), key)

    def test_kid_must_name_the_configured_vault_and_key(self):
        sent = []
        w = self.wrapper(sent)
        for kid in ("https://evil.example.com/keys/k/1", "http://kv.vault.azure.net/keys/k/1",
                    "https://kv.vault.azure.net/keys/other/1", "https://kv.vault.azure.net/keys/k/1?x=1",
                    "https://kv.vault.azure.net:8443/keys/k/1", "https://kv.vault.azure.net.evil.com/keys/k/1",
                    "https://u@kv.vault.azure.net/keys/k/1", "https://kv.vault.azure.net/secrets/k/1"):
            with self.assertRaises(ValueError, msg=kid):
                w.unwrap({"kid": kid, "value": "AAAA"})
        self.assertEqual(sent, [])
        w.unwrap({"kid": "https://KV.vault.azure.net/keys/k/abc", "value": "AAAA"})
        self.assertTrue(sent[0].startswith("https://kv.vault.azure.net/keys/k/abc/unwrapkey?"))

    def test_vault_uri_must_be_https(self):
        from fabric_vecsearch.preview.documents._crypto import KeyVaultKeyWrapper
        with self.assertRaises(ValueError):
            KeyVaultKeyWrapper(None, None, SearchResourceEncryptionKey(key_name="k", vault_uri="http://kv"))


@unittest.skipUnless(HAVE_CRYPTO, "needs the cryptography package")
class TestDataKey(unittest.TestCase):
    class Wrap:
        def wrap(self, dek):
            return {"kid": "https://kv.vault.azure.net/keys/k/1", "value": dek.hex()}

        def unwrap(self, w):
            return bytes.fromhex(w["value"])

    def cipher(self, store, can_create):
        from fabric_vecsearch.preview.documents._crypto import FieldCipher
        idx = hotel_index(name="enc", encryption_key=SearchResourceEncryptionKey(key_name="k", vault_uri="https://kv.vault.azure.net"),
                          extra_fields=[SimpleField(name="secret_note", type="Edm.String")])
        return FieldCipher(idx, self.Wrap(), lambda: store.get("w"), lambda w: store.__setitem__("w", w),
                           can_create=can_create)

    def test_no_new_key_when_index_has_documents(self):
        from fabric_vecsearch.preview.documents._crypto import DataKeyMissing
        store = {}
        with self.assertRaises(DataKeyMissing):
            self.cipher(store, lambda: False).encrypt_doc({"id": "1", "secret_note": "x"})
        self.assertEqual(store, {})

    def test_decrypt_never_creates_a_key(self):
        from fabric_vecsearch.preview.documents._crypto import DataKeyMissing
        store = {}
        with self.assertRaises(DataKeyMissing):
            self.cipher(store, lambda: True).decrypt_doc({"id": "1", "secret_note": "fvsenc:v1:AAAA"}, "1")
        self.assertEqual(store, {})

    def test_concurrent_first_writer_adopts_stored_key(self):
        store = {}
        a, b = self.cipher(store, lambda: True), self.cipher(store, lambda: True)
        enc = a.encrypt_doc({"id": "1", "secret_note": "x"})
        self.assertEqual(b.decrypt_doc(enc, "1")["secret_note"], "x")

    def test_first_key_retry_does_not_generate_second_dek_after_pointer_failure(self):
        from fabric_vecsearch.preview.documents._crypto import DataKeyMissing
        from fabric_vecsearch.preview.documents._engine import EventhouseEngine
        from test_sdk import FakeKusto
        idx = hotel_index(name="enc", encryption_key=SearchResourceEncryptionKey(
            key_name="k", vault_uri="https://kv.vault.azure.net"),
            extra_fields=[SimpleField(name="secret_note", type="Edm.String")])
        doc = {"id": "1", "secret_note": "x"}
        result = [[{"Count": 0}]]
        conn = FakeKusto(lambda *_: result)
        wrapper = self.Wrap()
        mgmt = conn.mgmt

        def lose_pointer(csl):
            if 'kind = "dataKey"' in csl:
                raise OSError("active write did not land")
            return mgmt(csl)

        def cipher(*, allow=True):
            engine = EventhouseEngine(conn, key_wrapper=wrapper)
            engine._allow_key_initialization = allow
            return engine.cipher(idx)

        conn.mgmt = lose_pointer
        with self.assertRaises((OSError, DataKeyMissing)):
            cipher().encrypt_doc(doc)
        self.assertEqual(len(conn.registry), 1)
        first = conn.registry[0]["definition"].copy()
        conn.mgmt = mgmt
        with self.assertRaises(DataKeyMissing):
            cipher(allow=False).encrypt_doc(doc)
        for unavailable in ([[{"Count": 1}]], [[]]):
            result[:] = unavailable
            with self.assertRaises(DataKeyMissing):
                cipher().encrypt_doc(doc)
        self.assertEqual(len(conn.registry), 1)
        result[:] = [[{"Count": 0}]]
        enc = cipher().encrypt_doc(doc)
        self.assertEqual(len(conn.registry), 2)
        self.assertEqual(conn.registry[-1]["definition"], first)
        self.assertEqual(cipher().decrypt_doc(enc), doc)

    def test_eventhouse_first_key_refuses_tombstoned_records(self):
        from fabric_vecsearch.preview.documents._crypto import DataKeyMissing
        from fabric_vecsearch.preview.documents._engine import EventhouseEngine
        from test_sdk import FakeKusto
        idx = hotel_index(name="enc", encryption_key=SearchResourceEncryptionKey(
            key_name="k", vault_uri="https://kv.vault.azure.net"),
            extra_fields=[SimpleField(name="secret_note", type="Edm.String")])
        for kind, name in (("dataKey", "enc"), ("dataKeyVersion", "enc/k0")):
            with self.subTest(kind=kind):
                conn = FakeKusto(lambda *_: [[{"Count": 0}]])
                conn.registry.append(dict(kind=kind, name=name, definition={}, etag="deleted", deleted=True))
                eng = EventhouseEngine(conn, key_wrapper=self.Wrap())
                eng._allow_key_initialization = True
                with self.assertRaises(DataKeyMissing):
                    eng.cipher(idx).encrypt_doc({"id": "1", "secret_note": "x"})
                self.assertEqual(conn.cmds, [])


class TestDataKeyRotation(unittest.TestCase):
    """Round 3: data keys with ids, rotation without losing a key, re-encryption, retirement."""
    Wrap = TestDataKey.Wrap

    def make(self, active, keys):
        from fabric_vecsearch.preview.documents._crypto import FieldCipher
        idx = hotel_index(name="enc", encryption_key=SearchResourceEncryptionKey(key_name="k", vault_uri="https://kv.vault.azure.net"),
                          extra_fields=[SimpleField(name="secret_note", type="Edm.String")])
        return FieldCipher(idx, self.Wrap(), lambda: active.get("w"), lambda w: active.__setitem__("w", w),
                           load_keys=lambda: dict(keys),
                           save_key=lambda i, w: keys.pop(i, None) if w is None else keys.__setitem__(i, w))

    def legacy_v1(self, dek, value, doc_key="1"):
        import json as _j, os as _o
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from fabric_vecsearch.preview.documents._crypto import _b64u
        n = _o.urandom(12)
        ct = AESGCM(dek).encrypt(n, _j.dumps(value).encode(), f"enc\x1fsecret_note\x1f{doc_key}".encode())
        return "fvsenc:v1:" + _b64u(n + ct)

    def test_legacy_values_survive_rotation_and_reencrypt(self):
        import os as _o
        dek = _o.urandom(32)
        active = {"w": self.Wrap().wrap(dek)}                    # a pre-0.9 registry: no keyId, no key rows
        keys = {}
        c = self.make(active, keys)
        old = {"id": "1", "secret_note": self.legacy_v1(dek, "pin 1")}
        self.assertEqual(c.decrypt_doc(old)["secret_note"], "pin 1")
        new_id = c.add_data_key()
        self.assertNotEqual(new_id, "k0")
        self.assertEqual(set(keys), {"k0", new_id}, "the old key is kept under its own id")
        self.assertTrue(c.needs_reencrypt(old))
        moved = c.reencrypt_doc(old)
        self.assertTrue(moved["secret_note"].startswith(f"fvsenc:v2:{new_id}:"))
        self.assertFalse(c.needs_reencrypt(moved))
        fresh = self.make(active, keys)                          # another process
        self.assertEqual(fresh.decrypt_doc(old)["secret_note"], "pin 1")
        self.assertEqual(fresh.decrypt_doc(moved)["secret_note"], "pin 1")
        self.assertEqual(c.retire_data_keys(), ["k0"])
        from fabric_vecsearch.preview.documents._crypto import DataKeyMissing
        with self.assertRaises(DataKeyMissing):
            self.make(active, keys).decrypt_doc(old)
        self.assertEqual(self.make(active, keys).decrypt_doc(moved)["secret_note"], "pin 1")

    def test_concurrent_rotations_lose_no_key(self):
        active, keys = {}, {}
        a, b = self.make(active, keys), self.make(active, keys)
        first = a.encrypt_doc({"id": "1", "secret_note": "x"})
        ka = a.add_data_key()
        va = a.encrypt_doc({"id": "2", "secret_note": "y"})      # written with a's key before b rotates
        kb = b.add_data_key()
        self.assertNotEqual(ka, kb)
        self.assertEqual(b.active_key_id(), kb)
        reader = self.make(active, keys)
        self.assertEqual(reader.decrypt_doc(first)["secret_note"], "x")
        self.assertEqual(reader.decrypt_doc(va)["secret_note"], "y")
        self.assertEqual(set(keys), {"k0", ka, kb})

    def test_writers_pick_up_rotation_on_next_write(self):
        active, keys = {}, {}
        w = self.make(active, keys)
        w.encrypt_doc({"id": "1", "secret_note": "x"})
        new_id = self.make(active, keys).add_data_key()
        self.assertTrue(w.encrypt_doc({"id": "2", "secret_note": "y"})["secret_note"].startswith(f"fvsenc:v2:{new_id}:"))

    def test_rewrap_rewraps_every_key(self):
        active, keys = {}, {}
        c = self.make(active, keys)
        v = c.encrypt_doc({"id": "1", "secret_note": "x"})
        c.add_data_key()
        calls = []
        orig = c.wrapper.wrap
        c.wrapper.wrap = lambda d: calls.append(1) or orig(d)
        c.rewrap()
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(self.make(active, keys).decrypt_doc(v)["secret_note"], "x")

    def test_partial_rewrap_recovers_same_key_ids_without_retirement(self):
        from unittest.mock import Mock
        from fabric_vecsearch.preview.documents._crypto import DataKeyMissing
        active, keys = {}, {}
        c = self.make(active, keys)
        v1 = c.encrypt_doc({"id": "1", "secret_note": "one"})
        key_id = c.add_data_key()
        v2 = c.encrypt_doc({"id": "2", "secret_note": "two"})
        c.wrapper = Mock(wraps=c.wrapper)
        c.wrapper.wrap.side_effect = lambda d: {"kid": "https://kv.vault.azure.net/keys/k/2", "value": d.hex()}
        save = c._save
        c._save = lambda _: None  # lost active publication
        with self.assertRaises(DataKeyMissing):
            c.rewrap()
        self.assertEqual(set(keys), {"k0", key_id})
        self.assertEqual(c.decrypt_doc(v1)["secret_note"], "one")
        self.assertEqual(c.decrypt_doc(v2)["secret_note"], "two")
        c._save = save
        c.rewrap()
        self.assertEqual((c.active_key_id(), set(keys)), (key_id, {"k0", key_id}))
        self.assertEqual(c.decrypt_doc(v1)["secret_note"], "one")
        self.assertEqual(c.decrypt_doc(v2)["secret_note"], "two")

        for invalid in ({**keys["k0"], "keyId": "wrong"}, {"keyId": "k0", "value": "not-valid"}):
            keys["k0"] = invalid
            snapshot = dict(keys)
            with self.assertRaises((DataKeyMissing, ValueError)):
                c.rewrap()
            self.assertEqual(keys, snapshot)
        keys["k0"] = {**keys[key_id], "keyId": "k0"}
        c.wrapper.unwrap.side_effect = PermissionError("wrapper denied this key")
        snapshot = dict(keys)
        with self.assertRaises(PermissionError):
            c.rewrap()
        self.assertEqual(keys, snapshot)

    def test_eventhouse_rewrap_refuses_missing_expected_historical_record(self):
        from fabric_vecsearch.preview.documents._crypto import DataKeyMissing
        from fabric_vecsearch.preview.documents._kql import registry_put
        from fabric_vecsearch.preview.documents.indexes import SearchIndexClient
        from test_sdk import FakeKusto
        from unittest.mock import Mock

        conn = FakeKusto()
        client = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=conn)
        index = hotel_index(name="enc", encryption_key=SearchResourceEncryptionKey(
            key_name="k", vault_uri="https://kv.vault.azure.net"),
            extra_fields=[SimpleField(name="secret_note", type="Edm.String")])
        conn.mgmt(registry_put("index", "enc", index.to_json(), "idx"))
        wrapper = Mock(wraps=self.Wrap())
        active = dict(self.Wrap().wrap(bytes(32)), keyId="k1")
        conn.mgmt(registry_put("dataKey", "enc", active, "active"))
        conn.mgmt(registry_put("dataKeyVersion", "enc/k1", active, "version"))
        baseline = len(conn.cmds)
        for kw in ({}, {"expected_key_ids": ["k0", "k1"]}):
            with self.subTest(arguments=kw), self.assertRaises(DataKeyMissing):
                client.fabric_rotate_encryption_key("enc", key_wrapper=wrapper, **kw)
            self.assertEqual(len(conn.cmds), baseline)
            self.assertEqual(wrapper.mock_calls, [])

        conn.mgmt(registry_put("dataKeyVersion", "enc/k0", dict(self.Wrap().wrap(bytes([1]) * 32), keyId="k0"),
                               "restored-from-fixture-backup"))
        client.fabric_rotate_encryption_key("enc", key_wrapper=wrapper, expected_key_ids=["k0", "k1"])
        self.assertEqual([r["name"] for r in conn.registry[-3:]], ["enc/k1", "enc/k0", "enc"])

    def test_eventhouse_data_key_rotation_only_appends_and_keeps_legacy_values_readable(self):
        from test_sdk import FakeKusto, PREVIEW_ENV, sdk_profile
        from fabric_vecsearch.preview.documents.indexes import SearchIndexClient
        from fabric_vecsearch.preview.documents._errors import HttpResponseError

        def handler(csl, p):
            if "getschema" in csl:
                raise HttpResponseError(f"Failed to resolve table {csl.split()[0]!r}", status_code=400)
            return None
        conn = FakeKusto(handler)
        ic = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=conn)
        idx = hotel_index(name="enc", encryption_key=SearchResourceEncryptionKey(key_name="k", vault_uri="https://kv.vault.azure.net"),
                          extra_fields=[SimpleField(name="secret_note", type="Edm.String")])
        ic.create_or_update_index(idx)
        import os as _o
        dek = _o.urandom(32)
        conn.mgmt(".set-or-append FvsRegistry <| print kind = \"dataKey\", name = \"enc\", definition = parse_json(@'"
                  + json.dumps(self.Wrap().wrap(dek)) + "'), etag = \"e1\", updated_at = now(), deleted = false")
        from unittest.mock import Mock
        wrapper = Mock(wraps=self.Wrap())
        n, reads = len(conn.cmds), len(conn.queries)
        for profile in (None, "1"):
            with sdk_profile(profile):
                guard = SearchIndexClient("https://x.kusto.fabric.microsoft.com", None, fabric_connection=conn)
            for options in ({}, {"retire_old_keys": True}, {"reencrypt": False, "retire_old_keys": True}):
                with self.subTest(options=options, profile=profile), self.assertRaises(NotImplementedError) as denied:
                    guard.fabric_rotate_data_key("enc", key_wrapper=wrapper, **options)
                self.assertNotIn(PREVIEW_ENV, str(denied.exception))
            self.assertEqual((len(conn.cmds), len(conn.queries), wrapper.mock_calls), (n, reads, []))

        out = ic.fabric_rotate_data_key("enc", key_wrapper=wrapper, reencrypt=False)
        self.assertEqual(out, {"active": out["active"], "reencrypted": 0, "retired": [], "remaining": None})
        self.assertNotEqual(out["active"], "k0")
        self.assertTrue(all('kind = "dataKey' in c and "deleted = false" in c for c in conn.cmds[n:]))
        self.assertFalse(any("startswith" in c for c, _ in conn.queries[reads:] if not c.startswith("FvsRegistry")),
                         "append-only rotation must not scan document ciphertext")
        _, reader = ic._engine_cipher(idx, self.Wrap())
        self.assertEqual(set(reader.key_ids()), {"k0", out["active"]})
        n = len(conn.cmds)
        with self.assertRaises(NotImplementedError):
            reader.retire_data_keys()
        self.assertEqual(len(conn.cmds), n)
        old = {"id": "1", "secret_note": self.legacy_v1(dek, "old")}
        self.assertEqual(reader.decrypt_doc(old)["secret_note"], "old")
        fresh = reader.encrypt_doc({"id": "2", "secret_note": "new"})
        self.assertTrue(fresh["secret_note"].startswith(f"fvsenc:v2:{out['active']}:"))

    def test_key_id_parsing_rejects_odd_ids(self):
        from fabric_vecsearch.preview.documents._crypto import key_id_of
        self.assertEqual(key_id_of("fvsenc:v1:AAAA"), "k0")
        self.assertEqual(key_id_of("fvsenc:v2:kab12:AAAA"), "kab12")
        self.assertIsNone(key_id_of("fvsenc:v2:../x:AAAA"))
        self.assertIsNone(key_id_of("plain"))


class TestRound3Where(unittest.TestCase):
    def test_scalar_predicate_allowlist(self):
        from fabric_vecsearch.preview.documents._where import check_where
        for expr in ("CreatedAt > ago(730d) and not(isempty(Category))",
                     "['display name'] startswith_cs \"Open\"",
                     "tolower(Status) in ('open', 'new')",
                     "Price >= real(2.5) and Archived == false"):
            self.assertEqual(check_where(expr), expr)
        for expr in ("custom_status(Status) == 'open'", "isnotnull()", "now(1) > CreatedAt",
                     "Status in (tolower('open'))", "Status == 'open' Category == 'new'",
                     "not(Status == 'open'", "Status =="):
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, "source.where"):
                check_where(expr)

    def test_list_operators_take_literals_only(self):
        from fabric_vecsearch.preview.documents._where import check_where
        for ok in ['status in ("open", "new")', "x !in (1, 2.5, -3)", 'x has_any ("a", "b")', "t in (datetime(2026-01-01))",
                   "d in (1d, 2h)", "min_of(a, b) > 3", 'x in~ ("A")', "flag in (true, false)"]:
            self.assertEqual(check_where(ok), ok)
        for bad in ["id in (OtherTable)", "id !in (Secrets)", "x has_any (Other)", 'x in ("a", Secret)',
                    "x in (T | project id)", "x has_all (cluster('c').database('d').T)"]:
            with self.assertRaises(ValueError, msg=bad):
                check_where(bad)

    def test_indexer_eventhouse_query_is_checked(self):
        from fabric_vecsearch.preview.documents.indexes._indexer import Reader
        from fabric_vecsearch.preview.documents.indexes.models import (SearchIndexerDataContainer,
                                                                       SearchIndexerDataSourceConnection)
        seen = []

        class Conn:
            def query(self, csl, **kwargs):
                seen.append(csl)
                if "| getschema" in csl:
                    return [[{"ColumnName": "status"}]]
                return [[]]

        def reader(query):
            ds = SearchIndexerDataSourceConnection(
                name="d", type="fabricEventhouseTable", connection_string="https://e.kusto.fabric.microsoft.com;database=db",
                container=SearchIndexerDataContainer(name="Docs", query=query))
            return Reader(ds, None, None, kusto_factory=lambda u, d: Conn())
        list(reader('status == "open"')._eventhouse(None))
        self.assertIn('| where status == "open"', seen[-1])
        for bad in ["true | union Secrets", "id in (Secrets)"]:
            with self.assertRaises(ValueError):
                list(reader(bad)._eventhouse(None))
        self.assertEqual(len(seen), 2, "a syntactically refused predicate sends no query")
        with self.assertRaisesRegex(ValueError, "source table schema"):
            list(reader('missing == "open"')._eventhouse(None))
        self.assertTrue(seen[-1].endswith("| getschema | project ColumnName"))

    def test_registry_history_orders_ties_by_etag(self):
        from fabric_vecsearch.preview.documents._kql import registry_history
        self.assertIn("order by _it asc, etag asc", registry_history("searchTableBuild", "x"))

    def test_wrapped_keys_are_scoped_before_latest_and_tombstones_after(self):
        from fabric_vecsearch.preview.documents._crypto import DataKeyMissing
        from fabric_vecsearch.preview.documents._engine import EventhouseEngine
        from test_sdk import FakeKusto
        conn = FakeKusto()
        for path, deleted in (("docs/k0", False), ("docs2/k0", False), ("DOCS/k0", False),
                              ("docs/k1", False), ("docs/k1", True)):
            conn.registry.append(dict(kind="dataKeyVersion", name=path, definition={"value": "fixture", "keyId": path[-2:]},
                                      etag="fixture", deleted=deleted))
        eng = EventhouseEngine(conn)
        with self.assertRaises(DataKeyMissing):
            eng.data_keys("docs")
        conn.registry = conn.registry[:3]
        self.assertEqual(eng.data_keys("docs"), {"k0": {"value": "fixture", "keyId": "k0"}})
        conn.registry.append(dict(kind="dataKeyVersion", name="docs/nested/k0", definition={}, etag="nested", deleted=False))
        with self.assertRaises(DataKeyMissing):
            eng.data_keys("docs")
        csl = conn.queries[0][0]
        self.assertLess(csl.index('name startswith_cs "docs/"'), csl.index("max(updated_at)"))
        self.assertIn("project name, definition, etag, deleted", csl)


class TestReferenceServer(unittest.TestCase):
    def app(self, **kw):
        from fabric_vecsearch.preview.documents._engine import LocalEngine
        from fabric_vecsearch.preview.documents.server import SearchApp
        from test_sdk import hashing_vectorizer
        idx, docs = secured_index()
        eng = LocalEngine(idx, docs, labels=LABELS)
        return SearchApp({"sec": eng}, vectorizer=hashing_vectorizer, fabric_identity_resolver=lambda t: USERS[t], **kw)

    def call(self, app, method, path, body=None, **headers):
        data = json.dumps(body).encode() if body is not None else b""
        env = {"REQUEST_METHOD": method, "PATH_INFO": path, "QUERY_STRING": "", "CONTENT_LENGTH": str(len(data)),
               "wsgi.input": io.BytesIO(data)}
        env.update({"HTTP_" + k.upper(): v for k, v in headers.items()})
        out = {}

        def start(status, hdrs):
            out["status"] = int(status.split()[0])
        out["body"] = b"".join(app(env, start))
        return out["status"], out["body"]

    def test_authorize_is_required(self):
        with self.assertRaises(ValueError):
            self.app()
        with self.assertRaises(ValueError):
            self.app(allow_anonymous=True)
        with self.assertRaises(ValueError):
            self.app(authorize=lambda _: True)
        self.app(isolated_trusted=True, allow_anonymous=True)

    def test_auth_origin_size_and_writes(self):
        app = self.app(isolated_trusted=True,
                       authorize=lambda e: e.get("HTTP_API_KEY") in ("q", "a"), authorize_write=lambda e: e.get("HTTP_API_KEY") == "a",
                       max_body_bytes=1000, allowed_origins=["https://ok.example.com"])
        self.assertEqual(self.call(app, "POST", "/indexes/sec/docs/search", {"search": "*"})[0], 401)
        self.assertEqual(self.call(app, "POST", "/indexes/sec/docs/search", {"search": "*"}, api_key="q",
                                   origin="https://evil.example.com")[0], 403)
        self.assertEqual(self.call(app, "POST", "/indexes/sec/docs/search", {"search": "*"}, api_key="q",
                                   origin="https://ok.example.com")[0], 200)
        self.assertEqual(self.call(app, "POST", "/indexes/sec/docs/search", {"search": "x" * 2000}, api_key="q")[0], 413)
        self.assertEqual(self.call(app, "GET", "/indexes/sec", api_key="q")[0], 403)
        self.assertEqual(self.call(app, "GET", "/indexes/sec", api_key="a")[0], 200)
        up = {"value": [{"@search.action": "upload", "id": "new1"}]}
        self.assertEqual(self.call(app, "POST", "/indexes/sec/docs/index", up, api_key="q")[0], 403)

    def test_count_is_trimmed(self):
        app = self.app(isolated_trusted=True, allow_anonymous=True)
        st, alice = self.call(app, "GET", "/indexes/sec/docs/$count", x_ms_query_source_authorization="tok-alice")
        st2, bob = self.call(app, "GET", "/indexes/sec/docs/$count", x_ms_query_source_authorization="tok-bob")
        self.assertEqual((st, st2), (200, 200))
        self.assertEqual(int(alice), 30)        # owners 0, 2, 3 of 4
        self.assertEqual(int(bob), 20)          # owners 1, 2 ('secret' labels fall on owner 0)

    def test_debug_is_ignored_unless_allowed(self):
        app = self.app(isolated_trusted=True, allow_anonymous=True)
        _, body = self.call(app, "POST", "/indexes/sec/docs/search", {"search": "hotel", "debug": "all"},
                            x_ms_query_source_authorization="tok-alice")
        self.assertNotIn("@search.debug", json.loads(body))


class TestLabelsAndScores(unittest.TestCase):
    def visible(self, c, tok):
        return {r["id"] for r in c.search(None, top=100, select="id", query_source_authorization=tok)}

    def test_unlabeled_deny(self):
        idx, docs = secured_index(fabric_sensitivity_label_unlabeled="deny")
        c, _ = local(idx, docs, labels=LABELS, fabric_identity_resolver=lambda t: USERS[t])
        alice = self.visible(c, "tok-alice")
        self.assertTrue(alice)
        self.assertTrue(all(int(k[1:]) % 8 == 0 for k in alice))     # only labelled documents
        self.assertEqual(self.visible(c, "tok-bob"), set())
        with self.assertRaises(ValueError):
            hotel_index(name="x", fabric_sensitivity_label_unlabeled="maybe")

    def test_bm25_statistics_ignore_hidden_documents(self):
        idx, docs = secured_index()
        c, _ = local(idx, docs, labels=LABELS, fabric_identity_resolver=lambda t: USERS[t])
        got = {r["id"]: r["@search.score"] for r in c.search("hotel wifi", top=100, select="id",
                                                              query_source_authorization="tok-bob")}
        visible = {r["id"] for r in c.search(None, top=100, select="id", query_source_authorization="tok-bob")}
        plain, _ = local(hotel_index(name="plain"), [d for d in hotel_docs(40) if d["id"] in visible])
        want = {r["id"]: r["@search.score"] for r in plain.search("hotel wifi", top=100, select="id")}
        self.assertEqual(set(got), set(want))
        for k in got:
            self.assertAlmostEqual(got[k], want[k], places=9, msg=k)


class TestOutboundChecks(unittest.TestCase):
    def test_no_credentials_over_http(self):
        with self.assertRaises(ValueError):
            check_secure("http://search.example.com/x", {"api-key": "k"})
        with self.assertRaises(ValueError):
            check_secure("http://search.example.com/x", {"Authorization": "Bearer t"})
        check_secure("http://127.0.0.1:8080/x", {"api-key": "k"})
        check_secure("http://search.example.com/x", {"Accept": "json"})
        check_secure("https://search.example.com/x", {"api-key": "k"})

    def test_custom_web_api_target(self):
        from fabric_vecsearch.preview.documents._ai import check_webapi_target
        ok = [("https://emb.example.com/embed", "api://emb"),
              ("https://emb.example.com/embed", "11111111-2222-3333-4444-555555555555"),
              ("https://emb.example.com/embed", "https://emb.example.com/.default"),
              ("https://emb.example.com/embed", None)]
        for url, res in ok:
            check_webapi_target(url, res)
        bad = [("http://emb.example.com/embed", "api://emb"),
               ("https://emb.example.com/embed", "https://graph.microsoft.com"),
               ("https://emb.example.com/embed", "https://vault.azure.net"),
               ("https://emb.example.com/embed", "https://management.azure.com/.default"),
               ("https://emb.example.com/embed", "https://storage.azure.com")]
        for url, res in bad:
            with self.assertRaises(ValueError, msg=(url, res)):
                check_webapi_target(url, res)
        with self.assertRaises(ValueError):
            check_webapi_target("https://other.example.com/e", "api://emb", ["emb.example.com"])


class TestKqlIdentifiers(unittest.TestCase):
    def test_q_rejects_backslash_and_control_characters(self):
        from fabric_vecsearch.preview.documents._kql import q
        self.assertEqual(q("my field"), "['my field']")
        for bad in ("a\\b", "a'b", "a]b", "a\nb", "a\x00b"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                q(bad)


if __name__ == "__main__":
    unittest.main(verbosity=1)
