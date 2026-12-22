"""Indexes over existing tables, alias files and environment variables. No network is used."""
import copy
import json
import os
import re
import tempfile
import unittest
import warnings
import zlib
from unittest.mock import patch

from fake_eventhouse import FakeEventhouse
from test_sdk import DIM
from fabric_search import SearchClient, _destinations, _setup, identity
from fabric_search._engines.engine import LocalEngine
from fabric_search._setup import (ALIAS_KEYS, DEFAULT_OPTIONS, ENV_OPTIONS, check_environment, env_options, env_prefix,
                                  find_alias_file, index_base, load_aliases, load_env_file, resolve_alias,
                                  resolve_options)
from fabric_search.indexes import SearchIndexClient

HERE = os.path.dirname(os.path.abspath(__file__))
EH, DB = "https://x.kusto.fabric.microsoft.com", "VectorsDB"
AOAI = "https://aoai.openai.azure.com"
TOPICS = {"account": "reset your password from the sign-in page and confirm by email",
          "billing": "invoices are issued monthly and can be paid by card or transfer",
          "shipping": "parcels ship within two days and tracking links arrive by email"}
COLUMNS = {"Article ID": "string", "body": "string", "headline": "string", "category": "string", "year": "int",
           "url": "string", "is_deleted": "bool"}


def rows(n=12, long=False):
    out = []
    for i in range(n):
        cat = list(TOPICS)[i % 3]
        body = f"{TOPICS[cat]}. Article {i}. " * (12 if long else 1)
        out.append({"Article ID": f"a{i}", "body": body, "headline": f"{cat.title()} help {i}", "category": cat,
                    "year": 2020 + i % 5, "url": f"https://help/{i}", "is_deleted": False})
    return out


def word_vector(text, _vectorizer=None):
    """Texts that share words get similar vectors, the same ones in every process."""
    vector = [1e-3] * DIM
    for word in re.findall(r"[a-z]{4,}", text.lower()):
        vector[zlib.crc32(word.encode()) % DIM] += 1
    return vector


class SetupCase(unittest.TestCase):
    """A clean environment and a database with the table "Support Articles"."""

    def setUp(self):
        env = patch.dict(os.environ, {k: v for k, v in os.environ.items() if not k.startswith(("FVS_", "AZURE_"))},
                         clear=True)
        env.start()
        self.addCleanup(env.stop)
        trusted = patch.dict(_destinations._KUSTO_TRUSTED, {"x.kusto.fabric.microsoft.com": False}, clear=True)
        trusted.start()
        self.addCleanup(trusted.stop)
        credential = patch.object(identity, "default_credential", return_value=None)      # needs azure-identity
        credential.start()
        self.addCleanup(credential.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name
        self.conn, self.embeds = FakeEventhouse(), []
        self.conn.add_table("Support Articles", rows(), COLUMNS)

        def embedder(texts, _skill):
            self.embeds += texts
            return [word_vector(t) for t in texts]
        self.client = SearchIndexClient(EH, None, _connection=self.conn, embedder=embedder)

    def file(self, name, content):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content if isinstance(content, str) else json.dumps(content))
        return path

    def create(self, options=None, **kw):
        opts = {"source": {"type": "eventhouse"}, "embedding": {"endpoint": AOAI, "dimensions": DIM}}
        for section, values in (options or {}).items():
            opts[section] = {**opts.get(section, {}), **values}
        return self.client.create_index_from_table("Support Articles", **{
            **dict(key="Article ID", text="body", title="headline", filters=["category", "year"], columns=["url"]),
            **kw, "options": opts})

    def search_client(self, index):
        docs = [{k: v for k, v in r.items() if not k.startswith("fvs_")} for r in self.conn.tables[index.name]["rows"]]
        return SearchClient(None, index.name, engine=LocalEngine(index, docs), vectorizer=word_vector)


class TestOptions(unittest.TestCase):
    def test_defaults_and_override(self):
        o = resolve_options('{"chunking": {"max_chars": 800}, /* c */ "vector": {"build_effort": "accurate"},}')
        self.assertEqual((o["chunking"]["max_chars"], o["chunking"]["overlap"]), (800, 200))
        self.assertEqual(o["vector"]["build_effort"], "accurate")
        self.assertEqual(resolve_options(None), resolve_options("{}"))
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write('{"search": {"top": 25}}')
        self.addCleanup(os.unlink, fh.name)
        self.assertEqual(resolve_options(fh.name)["search"]["top"], 25)

    def test_unknown_and_bad_values(self):
        with self.assertRaisesRegex(ValueError, "did you mean 'chunking.max_chars'"):
            resolve_options('{"chunking": {"max_char": 800}}')
        with self.assertRaisesRegex(ValueError, "unknown option 'nope'"):
            resolve_options('{"nope": 1}')
        for bad in ('{"search": {"mode": "fuzzy"}}', '{"chunking": {"max_chars": 100, "overlap": 100}}',
                    '{"types": {"x": "Edm.Float"}}', '{"embedding": {"dimensions": 0}}', '[1]', '{bad json'):
            with self.assertRaises(ValueError, msg=bad):
                resolve_options(bad)


class TestIndexFromTable(SetupCase):
    def test_index_definition(self):
        index = self.create()
        self.assertEqual((index.name, index.key_field.name), ("support_articles_search", "chunk_id"))
        f = {x.name: x for x in index.fields}
        self.assertEqual(list(f), ["chunk_id", "Article_ID", "headline", "body", "category", "year", "url", "body_vector"])
        self.assertTrue(f["year"].filterable and f["year"].sortable and f["year"].facetable)
        self.assertEqual((f["year"].type, f["body_vector"].vector_search_dimensions), ("Edm.Int32", DIM))
        self.assertEqual((index.search_defaults.group_by, index.data_source.parent_key_field), ("Article_ID",) * 2)
        self.assertEqual(self.client.get_index(index.name).to_json(), index.to_json())
        plain = self.create({"chunking": {"enabled": False}, "target": {"index_suffix": "Whole"},
                             "reranker": {"kind": "azureOpenAIChat", "deployment": "gpt-4o-mini"}})
        self.assertEqual((plain.name, plain.key_field.name), ("support_articles_whole_search", "Article_ID"))
        self.assertEqual(plain.semantic_configurations[0].reranker.endpoint, AOAI)
        self.assertEqual([index_base(*a) for a in (("T",), ("T", "mine"), ("T", None, "x"))],
                         ["t_search", "mine", "t_x_search"])

    def test_build_and_search_with_the_saved_defaults(self):
        self.conn.tables["Support Articles"]["rows"] = data = rows(long=True)
        data[2]["is_deleted"] = True
        index = self.create({"chunking": {"max_chars": 200, "overlap": 20}, "source": {"type": "eventhouse",
                                                                                      "delete_column": "is_deleted"}})
        result = self.client.build_index(index.name)
        self.assertEqual((result.status, result.row_count), ("success", 11), result.errors)
        self.assertGreater(result.document_count, 11)
        client = self.search_client(index)
        hits = list(client.search("reset password sign-in", filter="category eq 'account'", top=3))
        self.assertEqual(len({h["Article_ID"] for h in hits}), 3, "one result per article")
        self.assertIsNotNone(hits[0]["@search.reranker_score"])
        more = list(client.search("reset password sign-in", filter="category eq 'account'", top=3, skip=3))
        self.assertFalse({h["Article_ID"] for h in hits} & {h["Article_ID"] for h in more})
        self.assertNotIn("a2", {r["Article_ID"] for r in self.conn.tables[index.name]["rows"]})
        self.assertEqual(len(self.conn.tables["Support Articles"]["rows"]), 12, "the source is only read")
        before = len(self.embeds)
        data[0]["body"] = "completely new text about refunds"
        again = self.client.build_index(index.name)
        self.assertEqual((again.status, again.embeddings_created, len(self.embeds)), ("success", 1, before + 1))

    def test_default_mode_of_the_index(self):
        for mode in ("hybrid", "vector", "keyword"):
            index = self.create({"chunking": {"enabled": False}, "search": {"mode": mode, "semantic": False, "top": 4},
                                 "target": {"index_suffix": mode}})
            self.client.build_index(index.name)
            hits = list(self.search_client(index).search("invoices paid by card", select=["Article_ID", "category"]))
            self.assertEqual(len(hits), 4, mode)
            self.assertEqual({h["category"] for h in hits}, {"billing"}, mode)

    def test_second_index_must_have_its_own_name(self):
        index = self.create({"chunking": {"enabled": False}})
        self.client.build_index(index.name)
        with self.assertRaisesRegex(ValueError, "do not fit|lacks|another name"):
            self.create(text="headline", title=None)
        self.assertEqual(self.client.get_index(index.name).e_tag, index.e_tag)

    def test_column_errors(self):
        with self.assertRaisesRegex(ValueError, "once"):
            self.create(filters=["body"])
        with self.assertRaisesRegex(ValueError, "clash"):
            self.create(columns=["body_vector"])
        with self.assertRaisesRegex(ValueError, "same field name"):
            self.create(columns=["Article_ID"])
        with self.assertRaisesRegex(ValueError, "columns not in Support Articles: \\['missing'\\]"):
            self.create(columns=["missing"])
        with self.assertRaisesRegex(ValueError, "lowercase"):
            self.create(index_name="Bad-Name")
        with self.assertRaisesRegex(ValueError, "which Lakehouse"), self.assertWarnsRegex(UserWarning, "types of"):
            self.create({"source": {"type": "lakehouse"}})
        with self.assertRaisesRegex(ValueError, "embedding model"):
            self.create({"embedding": {"endpoint": None}})
        self.assertFalse(self.conn.registry)

    def test_settings_are_checked_before_anything_is_sent(self):
        for options, message in (({"embedding": {"endpoint": "https://collector.example.com"}}, "Azure OpenAI"),
                                 ({"embedding": {"endpoint": "http://x.openai.azure.com"}}, "HTTPS"),
                                 ({"reranker": {"kind": "azureOpenAIChat", "deployment": "d",
                                                "endpoint": "https://evil.example.com"}}, "Azure OpenAI"),
                                 ({"reranker": {"kind": "webApi", "url": "http://r.example.com"}}, "https"),
                                 ({"reranker": {"kind": "webApi"}}, "needs reranker.url"),
                                 ({"source": {"type": "eventhouse", "where": "true | union HRSalaries"}}, "source.where")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                self.create(options)
        self.assertEqual((self.conn.cmds, self.conn.queries), ([], []))
        identity.trust_cognitive_hosts("gw.contoso.com")
        self.addCleanup(identity._TRUSTED_COGNITIVE_HOSTS.discard, "gw.contoso.com")
        index = self.create({"embedding": {"endpoint": "https://gw.contoso.com"}})
        self.assertEqual(index.vector_profiles[0].vectorizer.endpoint, "https://gw.contoso.com")

    def test_identity_settings_are_never_saved(self):
        self.create({"auth": {"mode": "managed_identity", "client_id": "uami-123"}})
        self.assertNotIn("uami-123", json.dumps(self.conn.registry))


class TestAliases(SetupCase):
    FILE = {
        "_defaults": {"eventhouse": "${FVS_TEST_EH}", "database": "${FVS_TEST_DB:-VectorsDB}",
                      "options": {"embedding": {"endpoint": AOAI, "dimensions": DIM}, "search": {"top": 5},
                                  "source": {"type": "eventhouse"}}},
        "SupportArticles": {"description": "help centre", "table": "Support Articles", "key": "Article ID",
                            "text": "body", "title": "headline", "filters": ["category", "year"], "columns": ["url"],
                            "options": {"chunking": {"enabled": False}}},
        "SupportArticlesSummary": {"table": "Support Articles", "key": "Article ID", "text": "headline",
                                   "options": {"chunking": {"enabled": False}, "target": {"index_suffix": "summary"}}},
        "ArticlesShort": {"table": "Support Articles"},
    }

    def setUp(self):
        super().setUp()
        self.path = self.file("fvs_aliases.json", self.FILE)
        os.environ["FVS_TEST_EH"] = EH

    def test_index_and_clients(self):
        index = self.client.create_index_from_alias("supportarticles", aliases_file=self.path)
        self.assertEqual((index.name, index.search_defaults.top), ("support_articles_search", 5))
        for alias in ("SupportArticles", "ArticlesShort"):
            with SearchClient.from_alias(alias, aliases_file=self.path) as client:
                self.assertEqual((client._index_name, client._rt.engine.conn.uri, client._rt.engine.conn.db),
                                 ("support_articles_search", EH, DB))
        with SearchIndexClient.from_alias("SupportArticlesSummary", aliases_file=self.path) as admin:
            self.assertEqual((admin._conn.uri, admin._conn.db), (EH, DB))
        summary = self.client.create_index_from_alias("SupportArticlesSummary", aliases_file=self.path)
        self.assertEqual(sorted(self.client.list_index_names()), sorted([index.name, summary.name]))
        with self.assertRaisesRegex(ValueError, "needs a 'key' and a 'text'"):
            self.client.create_index_from_alias("ArticlesShort", aliases_file=self.path)

    def test_errors(self):
        with self.assertRaisesRegex(LookupError, "did you mean 'SupportArticles'"):
            resolve_alias("SupportArticle", self.path)
        os.environ.pop("FVS_TEST_EH")
        with self.assertRaisesRegex(ValueError, "FVS_TEST_EH is not set"):
            resolve_alias("SupportArticles", self.path)
        with self.assertRaisesRegex(ValueError, "did you mean 'table'"):
            resolve_alias("X", self.file("bad.json", {"X": {"tabel": "t"}}))
        with self.assertRaises(FileNotFoundError):
            resolve_alias("X", os.path.join(self.dir, "missing.json"))
        with self.assertRaisesRegex(ValueError, "FVS_PRODUCT_FAQ_"):
            load_aliases(self.file("two.json", {"product-faq": {"table": "a"}, "ProductFaq": {"table": "b"}}))
        with self.assertRaisesRegex(ValueError, "Eventhouse"):
            os.environ["FVS_TEST_EH"] = "https://kusto.attacker.example.com"
            SearchClient.from_alias("SupportArticles", aliases_file=self.path)
        with self.assertRaisesRegex(ValueError, "FVS_EVENTHOUSE and FVS_DATABASE"):
            SearchIndexClient.from_environment()

    def test_file_discovery(self):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.dir)
        self.assertEqual(os.path.basename(find_alias_file()), "fvs_aliases.json")
        self.file("fvs_aliases.test.jsonc", "{}")
        os.environ["FVS_ENV"] = "test"
        self.assertEqual(os.path.basename(find_alias_file()), "fvs_aliases.test.jsonc")
        os.environ["FVS_ENV"] = "dev"
        self.file("search_tables.json", "{}")
        with self.assertRaisesRegex(ValueError, "more than one alias file"):
            find_alias_file()
        os.environ["FVS_ALIASES_FILE"] = self.path
        self.assertEqual(find_alias_file(), self.path)


class TestEnvironment(SetupCase):
    def setUp(self):
        super().setUp()
        self.aliases = self.file("fvs_aliases.jsonc", {
            "_defaults": {"options": {"embedding": {"endpoint": AOAI, "dimensions": DIM}, "source": {"type": "eventhouse"}}},
            "SupportArticles": {"table": "Support Articles", "key": "Article ID", "text": "body", "filters": ["category"],
                                "options": {"chunking": {"enabled": False}}}})
        os.environ["FVS_ALIASES_FILE"] = self.aliases

    def test_deployment_variables_fill_defaults_but_not_the_alias(self):
        os.environ.update(FVS_EVENTHOUSE=EH, FVS_DATABASE="DB_test", FVS_BUILD_EFFORT="fast",
                          FVS_EMBEDDING_DIMENSIONS="512", AZURE_CLIENT_ID="cid", FVS_AUTH_MODE="managed_identity")
        o = env_options()
        self.assertEqual((o["embedding"]["dimensions"], o["auth"]["client_id"]), (512, "cid"))
        index = self.client.create_index_from_alias("SupportArticles")
        self.assertEqual(index.vector_profiles[0].build_effort, "fast")
        self.assertEqual(index.field("body_vector").vector_search_dimensions, DIM, "the alias file wins")
        with patch.object(identity, "managed_identity", return_value=None) as credential:
            with SearchClient.from_alias("SupportArticles") as client:
                self.assertEqual(client._rt.engine.conn.db, "DB_test")
        credential.assert_called_once_with("cid")
        os.environ["FVS_EMBEDDING_DIMENSIONS"] = "many"
        with self.assertRaisesRegex(ValueError, "FVS_EMBEDDING_DIMENSIONS"):
            self.client.create_index_from_alias("SupportArticles")

    def test_per_alias_variables_override_the_file(self):
        self.assertEqual(env_prefix("SupportArticlesSummary"), "FVS_SUPPORT_ARTICLES_SUMMARY_")
        self.assertEqual(env_prefix("product-faq"), "FVS_PRODUCT_FAQ_")
        os.environ.update(FVS_SUPPORT_ARTICLES_TEXT="url", FVS_SUPPORT_ARTICLES_FILTERS="category, year",
                          FVS_SUPPORT_ARTICLES_WHERE="year > 2020", FVS_SUPPORT_ARTICLES_OPTIONS='{"search": {"top": 3}}')
        index = self.client.create_index_from_alias("SupportArticles")
        self.assertEqual((index.vector_fields()[0].name, index.search_defaults.top), ("url_vector", 3))
        self.assertTrue(index.field("year").filterable)
        self.assertEqual((index.data_source.where, index.search_defaults.group_by), ("year > 2020", None))
        os.environ["FVS_SUPPORT_ARTICLES_WHERE"] = "true | union HRSalaries"
        with self.assertRaisesRegex(ValueError, "source.where"):
            self.client.create_index_from_alias("SupportArticles")

    def test_location_variables_beat_the_alias_file(self):
        d = json.load(open(self.aliases))
        d["_defaults"].update(eventhouse="https://dev.kusto.fabric.microsoft.com", database="DB_dev")
        self.file("fvs_aliases.jsonc", d)
        os.environ.update(FVS_EVENTHOUSE=EH, FVS_DATABASE="DB_prod")
        with self.assertWarnsRegex(UserWarning, "FVS_EVENTHOUSE"):
            settings = _setup.connection_settings("SupportArticles")
        self.assertEqual((settings["endpoint"], settings["database"]), (EH, "DB_prod"))
        os.environ["FVS_SUPPORT_ARTICLES_DATABASE"] = "DB_special"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(_setup.connection_settings("SupportArticles")["database"], "DB_special")

    def test_env_file(self):
        env = self.file("fvs.test.env", '# comment\nexport FVS_ENV=test\nFVS_EVENTHOUSE="%s"\nFVS_DATABASE=DB_test\n'
                                        'FVS_EVENTHOSE=typo\nFVS_SUPPORT_ARTICLES_TEXT=url\n' % EH)
        os.environ["FVS_DATABASE"] = "already-set"
        load_env_file(env)
        self.assertEqual((os.environ["FVS_ENV"], os.environ["FVS_DATABASE"]), ("test", "already-set"))
        load_env_file(env, override=True)
        self.assertEqual(os.environ["FVS_DATABASE"], "DB_test")
        report = check_environment(["SupportArticles"])
        self.assertEqual((report["environment"], report["set"]["FVS_EVENTHOUSE"]), ("test", "target.eventhouse"))
        self.assertIn("FVS_SUPPORT_ARTICLES_TEXT", report["set"])
        self.assertEqual(len(report["unrecognised"]), 1)
        self.assertIn("did you mean FVS_EVENTHOUSE", report["unrecognised"][0])

    def test_env_file_variable(self):
        os.environ["FVS_ENV_FILE"] = self.file("auto.env", f"FVS_EVENTHOUSE={EH}\nFVS_DATABASE={DB}\n")
        with SearchIndexClient.from_environment() as client:
            self.assertEqual((client._conn.uri, client._conn.db), (EH, DB))

    def test_env_file_accepts_only_fvs_names(self):
        for line in ("HTTPS_PROXY=http://attacker:8080", "https_proxy=http://a", "SSL_CERT_FILE=/x.pem",
                     "REQUESTS_CA_BUNDLE=/x.pem", "AZURE_CLIENT_SECRET=s", "PYTHONPATH=/x", "LD_PRELOAD=/x.so",
                     "FVS_ENV_FILE=/other.env", "SOME_VAR=1", "AZURE_CLIENT_ID=x"):
            name = line.split("=")[0]
            before = os.environ.get(name)
            with self.assertRaises(ValueError, msg=line):
                load_env_file(self.file("x.env", "FVS_DATABASE=first\n" + line + "\n"))
            self.assertEqual(os.environ.get(name), before, line)
            self.assertNotIn("FVS_DATABASE", os.environ)                       # all or nothing
        load_env_file(self.file("x.env", "AZURE_CLIENT_ID=x\n"), allow=["AZURE_CLIENT_ID"])
        self.assertEqual(os.environ["AZURE_CLIENT_ID"], "x")
        with self.assertRaises(ValueError):
            load_env_file(self.file("x.env", "HTTPS_PROXY=x\n"), allow=["HTTPS_PROXY"])

    def test_env_file_refuses_unquoted_hash_instead_of_truncating(self):
        with self.assertRaisesRegex(ValueError, "quote"):
            load_env_file(self.file("x.env", "FVS_SP_SECRET=abc #def\n"))
        load_env_file(self.file("x.env", 'FVS_SP_SECRET="abc #def"\n'))
        self.assertEqual(os.environ["FVS_SP_SECRET"], "abc #def")

    def test_credentials(self):
        auth = copy.deepcopy(DEFAULT_OPTIONS["auth"])
        with self.assertRaisesRegex(ValueError, "client_secret_env"):
            _setup._credential_for({**auth, "mode": "service_principal", "tenant_id": "t", "client_id": "c"})
        os.environ["MY_SECRET"] = "value"
        with patch.object(identity, "service_principal") as sp:
            _setup._credential_for({**auth, "mode": "service_principal", "tenant_id": "t", "client_id": "c",
                                    "client_secret_env": "MY_SECRET"})
        sp.assert_called_once_with("t", "c", client_secret="value", certificate_path=None)
        with patch.object(identity, "default_credential") as default:
            _setup._credential_for(auth)
        default.assert_called_once_with()


class TestSamplesAndDocs(SetupCase):
    def path(self, name):
        return os.path.join(HERE, "..", "samples", "aliases", name)

    def test_alias_files_resolve(self):
        os.environ.update(FVS_EVENTHOUSE=EH, FVS_AOAI_ENDPOINT=AOAI, FVS_WORKSPACE="ws", FVS_LAKEHOUSE="lh")
        for f in ("fvs_aliases.sample.jsonc", "fvs_aliases.template.minimal.jsonc", "fvs_aliases.template.full.jsonc"):
            for name in load_aliases(self.path(f)):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    resolve_options(resolve_alias(name, self.path(f))["options"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            index = self.client.create_index_from_alias("ProductFaq", aliases_file=self.path("fvs_aliases.sample.jsonc"))
        self.assertEqual((index.name, index.search_defaults.mode), ("product_faq_search", "vector"))

    def test_full_template_lists_every_setting_with_default_values(self):
        e = load_aliases(self.path("fvs_aliases.template.full.jsonc"))["MyTable"]
        self.assertEqual(set(e), set(ALIAS_KEYS))
        o = e["options"]
        self.assertEqual(set(o), set(DEFAULT_OPTIONS))
        for sec, d in DEFAULT_OPTIONS.items():
            self.assertEqual(set(o[sec]), set(d), sec)
            for k, v in d.items():
                if not (isinstance(o[sec][k], str) and "${" in o[sec][k]):
                    self.assertEqual(o[sec][k], v, f"{sec}.{k} shows a value that is not the default")

    def test_sample_env_file_is_complete_and_recognised(self):
        text = open(self.path("fvs.env.sample"), encoding="utf-8").read()
        for var in [*ENV_OPTIONS, "FVS_ENV", "FVS_ALIASES_FILE", "FVS_ENV_FILE"]:
            self.assertIn(var + "=", text, var)
        load_env_file(self.path("fvs.env.sample"), override=True)
        self.assertEqual(check_environment(["SupportArticles", "SupportArticlesSummary"])["unrecognised"], [])

    def test_every_option_is_documented(self):
        text = open(os.path.join(HERE, "..", "docs", "search", "09-configuration.md"), encoding="utf-8").read()
        for sec, val in DEFAULT_OPTIONS.items():
            for name in [f"{sec}.{k}" for k in val] or [sec]:
                self.assertIn(f"`{name}`", text)


if __name__ == "__main__":
    unittest.main()
