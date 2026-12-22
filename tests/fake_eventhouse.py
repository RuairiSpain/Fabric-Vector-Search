"""An in-memory Eventhouse that keeps the tables, policies and functions the index build works with."""
import re
import zlib

from test_sdk import FakeKusto
from fabric_search import HttpResponseError


def _name(text):
    return text[2:-2] if text.startswith("['") else text


T = r"(\['[^']+'\]|\w+)"


class FakeEventhouse(FakeKusto):
    """tables: name -> {"rows", "doc", "columns", "rls", "version"}. fail: {part of a command: exception, or
    a function that receives run() and may call it to apply the command before it raises}."""

    def __init__(self):
        super().__init__(self.answer)
        self.tables, self.functions, self.fail = {}, {}, {}
        self._version = 0

    def add_table(self, name, rows=(), columns=None, doc=""):
        rows = [dict(r) for r in rows]
        self._version += 1
        self.tables[name] = {"rows": rows, "doc": doc, "rls": None, "version": self._version,
                             "columns": dict(columns or {c: "string" for r in rows for c in r})}
        return self.tables[name]

    def query(self, csl, parameters=None, options=None, credential=None, request_id=None):
        if "FvsRegistry" in csl and "ingestion_time()" in csl:          # the history of one entry, oldest first
            self.queries.append((csl, parameters))
            kind, name = csl.split('kind == "')[1].split('"')[0], csl.split('name == "')[1].split('"')[0]
            return [[{"name": r["name"], "definition": r["definition"], "etag": r["etag"]}
                     for r in self.registry if r["kind"] == kind and r["name"] == name]]
        return super().query(csl, parameters, options, credential, request_id)

    # ------------------------------------------------------------------ queries
    def answer(self, csl, params):
        m = re.match(T + r"( \||$)", csl)
        name = _name(m.group(1)) if m else None
        if name is None or name in ("print", "let"):
            return None
        if name not in self.tables:
            raise HttpResponseError(f"Failed to resolve table '{name}'", status_code=400)
        t, rows = self.tables[name], self.tables[name]["rows"]
        if t["rls"] and t["rls"][1] != name:
            raise HttpResponseError("the row level security policy names a table that does not exist", status_code=400)
        if "getschema" in csl:
            return [[{"ColumnName": c, "ColumnType": k} for c, k in t["columns"].items()]]
        if "newest = " in csl:
            return [[{"rows": len(rows), "newest": str(t["version"])}]]
        if "summarize copies" in csl:
            key = _name(re.search(r"tostring\((.+?)\) \|", csl).group(1))
            return [[{"rows": len(rows), "keys": len({r[key] for r in rows})}]]
        if name.endswith("_embcache"):
            want = set(re.findall(r'"([0-9a-f]{64})"', csl))
            return [[{"h": h, "v": v} for h, v in {r["h"]: r["v"] for r in rows if r["h"] in want}.items()]]
        slices = re.search(r"hash\(tostring\((.+?)\), (\d+)\) == (\d+)", csl)
        if slices:
            key, n, i = _name(slices.group(1)), int(slices.group(2)), int(slices.group(3))
            rows = [r for r in rows if zlib.crc32(str(r[key]).encode()) % n == i]
        if csl.endswith("| take 1 | count"):
            return [[{"Count": min(1, len(rows))}]]
        if csl.endswith("| count"):
            return [[{"Count": len(rows)}]]
        return [[dict(r) for r in rows]]

    # ------------------------------------------------------------------ commands
    def mgmt(self, csl, credential=None):
        done = []

        def run():
            done.append(self._mgmt(csl, credential))
            return done[0]
        for part, error in list(self.fail.items()):
            if part in csl:
                if callable(error) and not isinstance(error, type):
                    return error(run)
                raise error
        return run()

    def _mgmt(self, csl, credential):
        out = super().mgmt(csl, credential)
        if m := re.match(r"\.create-merge table " + T + r" \((.*)\)$", csl):
            t = self.tables.get(_name(m.group(1))) or self.add_table(_name(m.group(1)))
            for c, k in re.findall(T + r":(\w+)", m.group(2)):
                t["columns"].setdefault(_name(c), k)
        elif m := re.match(r"\.alter table " + T + r" docstring \"(.*)\"$", csl):
            self.tables[_name(m.group(1))]["doc"] = m.group(2)
        elif csl.startswith(".show tables | where TableName == "):
            name = csl.split('== "')[1].split('"')[0]
            t = self.tables.get(name)
            return [[{"TableName": name, "DocString": t["doc"]}] if t else []]
        elif csl.startswith(".show tables | where TableName startswith "):
            prefix = csl.split('startswith "')[1].split('"')[0]
            return [[{"TableName": n} for n in self.tables if n.startswith(prefix)]]
        elif csl.startswith(".show functions | where Name == "):
            name = csl.split('== "')[1].split('"')[0]
            return [[{"Name": name}] if name in self.functions else []]
        elif m := re.match(r"\.create-or-alter function with \(.*?\) " + T, csl):
            self.functions[_name(m.group(1))] = csl
        elif m := re.match(r"\.drop function " + T, csl):
            self.functions.pop(_name(m.group(1)), None)
        elif m := re.match(r"\.alter table " + T + r" policy row_level_security enable \"" + T + r"\('(.+?)'\)\"$", csl):
            self.tables[_name(m.group(1))]["rls"] = (_name(m.group(2)), m.group(3))
        elif m := re.match(r"\.delete table " + T + " policy row_level_security", csl):
            self.tables[_name(m.group(1))]["rls"] = None
        elif csl.startswith(".rename tables "):
            old = dict(self.tables)
            for new, name in re.findall(T + " = " + T, csl):
                if _name(name) in old:
                    self.tables.pop(_name(name), None) if self.tables.get(_name(name)) is old[_name(name)] else None
                    self.tables[_name(new)] = old[_name(name)]
        elif m := re.match(r"\.drop table " + T, csl):
            self.tables.pop(_name(m.group(1)), None)
        return out

    def ingest_stream(self, table, records, mapping_name, credential=None):
        super().ingest_stream(table, records, mapping_name, credential)
        if table not in self.tables:
            raise HttpResponseError(f"table '{table}' does not exist", status_code=400)
        self._version += 1
        self.tables[table]["rows"] += [dict(r) for r in records]
        self.tables[table]["version"] = self._version
