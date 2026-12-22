"""Eventhouse backend (KQL) over the root package's EventhouseStore.

Every query is generated KQL sent through the store's Kusto client; nothing new is
created in the database (no tables, no functions), so it is a pure drop-in on top of
an existing index. Values are escaped by the filter compiler and vectors are numeric
literals, so user input cannot change the query shape.

Keyword side: KQL's term index makes `has` lookups cheap, so BM25 is computed at query
time - no extra index to maintain:
    * df(term)   one `has` count per term (term index lookups)
    * N          source row count (cached)
    * avg_len    sampled average token count (cached, `stats_sample_rows`)
    * tf, len    tokens extracted with extract_all() from rows that match has_any(terms)
KQL `has` tokenises slightly differently from Python (it indexes terms of 3+ characters
and splits on non-alphanumerics), so scores track the in-memory BM25 closely but not
bit-for-bit. See docs/04-hybrid-search.md.
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from ..._indexing.kql import _q, _score_expr as _core_score, s as _kstr

from ..._engines.generation import check_generation, current_source_rows, indexed_core
from ..._limits import MAX_VECTOR_CANDIDATES
from ..filters import Expr, to_kql
from ..text import BM25Params, bm25_idf
from .base import SearchBackend

KQL_WORD_REGEX = r"[\p{L}\p{N}]+(?:[-'][\p{L}\p{N}]+)*"


def _vec(q: np.ndarray) -> str:
    return "dynamic([" + ",".join(f"{float(v):.8g}" for v in np.asarray(q, dtype="float32")) + "])"


def _score_expr(metric, vector):
    if metric == "dotProduct":
        return f"series_dot_product(q, {vector})"
    if metric not in ("cosine", "euclidean"):
        raise ValueError("unsupported Eventhouse vector metric")
    return _core_score(metric, vector)


def _text_expr(fields: Sequence[str]) -> str:
    cols = [f"tostring({_q(f)})" for f in fields]
    sep = ', " ", '
    return cols[0] if len(cols) == 1 else "strcat(" + sep.join(cols) + ")"


def ivf_query(names, version: int, q: np.ndarray, k: int, nprobe: int, watermark_iso: Optional[str],
              filter_kql: Optional[str], metric: str = "cosine", *, fields=None) -> str:
    idc, vc = _q(names.id_column), _q(names.vector_column)
    if watermark_iso is None:
        return exact_query(names, q, k, filter_kql, metric, fields=fields)
    kql, _ = indexed_core()
    # Resolve revisions before evaluating the filter or vector values.
    lines, at = _vector_source(names, fields)
    lines.insert(0, f"let q = {_vec(q)};")
    fw = f" | where {filter_kql}" if filter_kql else ""
    lines.append(f"let eligible = fvs_source{fw} | where array_length(todynamic({vc})) == {len(q)}"
                 f" | project id = tostring({idc}), revision = {at}, embedding = todynamic({vc});")
    lines.append(f"let probes = materialize({_q(names.centroids(version))} | extend s = {_score_expr(metric, 'centroid')}"
                 f" | sort by s desc, cluster_id asc | take {int(nprobe)} | project cluster_id);")
    lines.append(f"let tail = eligible | where isnull(revision) or revision > datetime({watermark_iso})"
                 f" | extend score = {_score_expr(metric, 'embedding')} | where isnotnull(score)"
                 f" | sort by score desc, id asc | take {int(k)} | project id, score;")
    table = _q(names.index(version))
    current = f"eligible | where revision <= datetime({watermark_iso}) | project id, revision"
    lines.append(f"let indexed = {kql.current_assignments(table, 'probes', current)}"
                 f" | extend score = {_score_expr(metric, 'embedding')} | where isnotnull(score)"
                 f" | sort by score desc, id asc | take {int(k)} | project id, score;")
    lines.append(f"union indexed, tail | sort by score desc, id asc | take {int(k)} | project id, score")
    return "\n".join(lines)


def exact_query(names, q: np.ndarray, k: int, filter_kql: Optional[str], metric: str = "cosine", *, fields=None) -> str:
    idc, vc = _q(names.id_column), _q(names.vector_column)
    lines, _ = _vector_source(names, fields)
    fw = f" | where {filter_kql}" if filter_kql else ""
    return (f"let q = {_vec(q)};\n" + "\n".join(lines)
            + f"\nfvs_source{fw} | where array_length(todynamic({vc})) == {len(q)}"
            f" | project id = tostring({idc}), score = {_score_expr(metric, 'todynamic(' + vc + ')')}"
            f" | where isnotnull(score) | sort by score desc, id asc | take {int(k)}")


def _vector_source(names, fields):
    lines, at, _ = current_source_rows(_q(names.source_table), _q(names.id_column),
                                       (names.id_column, names.vector_column, *(fields or ())),
                                       project=fields is not None)
    return lines, at


def df_query(names, text_fields: Sequence[str], terms: Sequence[str]) -> str:
    lines = _source_for(names, text_fields)
    parts = []
    for t in terms:
        cond = " or ".join(f"{_q(f)} has {_kstr(t)}" for f in text_fields)
        parts.append(f"(fvs_source | where {cond} | count | extend term = {_kstr(t)})")
    return lines + "\nunion " + ", ".join(parts) + " | project term, df = Count"


def bm25_query(names, text_fields: Sequence[str], idf: dict, k: int, avg_len: float,
               filter_kql: Optional[str], params: BM25Params, *, fields=None) -> str:
    idc = _q(names.id_column)
    terms = list(idf)
    tlist = "dynamic([" + ", ".join(_kstr(t) for t in terms) + "])"
    table = ", ".join(f"{_kstr(t)}, real({idf[t]!r})" for t in terms)
    has = " or ".join(f"{_q(f)} has_any ({', '.join(_kstr(t) for t in terms)})" for f in text_fields)
    fw = f" | where {filter_kql}" if filter_kql else ""
    k1, b = float(params.k1), float(params.b)
    return f"""{_source_for(names, [*text_fields, *fields] if fields is not None else None)}
let terms = {tlist};
let idf = datatable(term:string, idf:real) [{table}];
fvs_source
| where {has}{fw}
| project id = tostring({idc}), toks = extract_all(@"({KQL_WORD_REGEX})", tolower({_text_expr(text_fields)}))
| extend dl = array_length(toks)
| mv-expand tok = toks to typeof(string)
| where tok in (terms)
| summarize tf = count() by id, tok, dl
| lookup kind=inner idf on $left.tok == $right.term
| extend s = idf * tf * {k1 + 1!r} / (tf + {k1!r} * (1.0 - {b!r} + {b!r} * dl / {max(avg_len, 1e-9)!r}))
| summarize score = sum(s) by id
| sort by score desc, id asc | take {int(k)}"""


def avg_len_query(names, text_fields: Sequence[str], sample_rows: int) -> str:
    return (f"{_source_for(names, text_fields)}\nfvs_source | sample {int(sample_rows)}"
            f" | extend dl = array_length(extract_all(@\"({KQL_WORD_REGEX})\", tolower({_text_expr(text_fields)})))"
            f" | summarize avg_len = avg(dl)")


def _id_literals(ids) -> str:
    return ", ".join(_kstr(i) for i in ids)


def _source_for(names, fields=None, ids=None):
    table, key = _q(names.source_table), _q(names.id_column)
    lines, _, _ = current_source_rows(table, key, (names.id_column, *(fields or ())),
                                      ids=ids, project=fields is not None)
    return "\n".join(lines)


class EventhouseSearchBackend(SearchBackend):
    max_post_filter_candidates = MAX_VECTOR_CANDIDATES

    def __init__(self, store, text_fields: Sequence[str] = (), bm25: Optional[BM25Params] = None,
                 stats_sample_rows: int = 20_000, stats_ttl_seconds: int = 3600, max_ids_per_query: int = 5000):
        self.store = store
        self.names = store.names
        self.metric = store.metric
        self.text_fields = list(text_fields)
        self.bm25 = bm25 or BM25Params()
        self.stats_sample_rows, self.stats_ttl = stats_sample_rows, stats_ttl_seconds
        self.max_ids = max_ids_per_query
        self._total = None
        self._avg = None

    def _state(self):
        indexed_core()
        return self.store.read_state()

    def index_info(self):
        st = self._state()
        if st is None:
            return {"dim": None, "nlist": 0, "nprobe": 0, "metric": self.metric, "index_version": None}
        return {"dim": st.dim, "nlist": st.nlist, "nprobe": st.nprobe, "metric": st.metric,
                "index_version": st.index_version}

    def query_dimension(self, index_info=None):
        # The generation only attests its own width; exact scoring reads current source rows.
        return None

    def check_indexed_query(self, index_info, query):
        if index_info.get("index_version") is not None or index_info.get("nlist"):
            check_generation(index_info.get("dim"), index_info.get("metric"),
                             query_dim=len(query), query_metric=self.metric)

    def total_rows(self):
        if self._total is None or time.time() - self._total[0] > self.stats_ttl:
            self._total = (time.time(), int(self.store.query(f"{_source_for(self.names, [])}\nfvs_source | count")[0]["Count"]))
        return self._total[1]

    def count(self, flt):
        if flt is None:
            return self.total_rows()
        return int(self.store.query(f"{_source_for(self.names, flt.fields())}\nfvs_source"
                                    f" | where {to_kql(flt)} | count")[0]["Count"])

    def _frame(self, rows) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame({"id": pd.Series(dtype=object), "score": pd.Series(dtype=float)})
        df = pd.DataFrame(rows)[["id", "score"]]
        df["id"] = df["id"].astype(str)
        df["score"] = df["score"].astype("float64")
        return df

    def vector_search(self, query, k, nprobe, flt, exact):
        fk = to_kql(flt) if flt is not None else None
        fields = sorted(flt.fields()) if flt is not None else ()
        if exact:
            return self._frame(self.store.query(exact_query(self.names, query, k, fk, self.metric, fields=fields))), {"path": "exact"}
        st = self._state()
        # A missing watermark does not excuse an incompatible published generation.
        if st is not None:
            check_generation(st.dim, st.metric, query_dim=len(query), query_metric=self.metric)
        from ..._indexing.stores.eventhouse import _iso
        wm = _iso(st.watermark) if st is not None and st.watermark else None
        if wm is None:
            return self._frame(self.store.query(exact_query(self.names, query, k, fk, self.metric, fields=fields))), {"path": "exact"}
        q = ivf_query(self.names, st.index_version, query, k, int(nprobe or st.nprobe), wm, fk, self.metric, fields=fields)
        return self._frame(self.store.query(q)), {"path": "ivf"}

    def _avg_len(self) -> float:
        if self._avg is None or time.time() - self._avg[0] > self.stats_ttl:
            r = self.store.query(avg_len_query(self.names, self.text_fields, self.stats_sample_rows))
            self._avg = (time.time(), float(r[0]["avg_len"] or 1.0) if r else 1.0)
        return self._avg[1]

    def keyword_search(self, terms, k, flt):
        if not self.text_fields:
            raise ValueError("no text_fields configured: keyword search unavailable")
        dfs = {r["term"]: int(r["df"]) for r in self.store.query(df_query(self.names, self.text_fields, terms))}
        n = self.total_rows()
        idf = {t: bm25_idf(n, d) for t, d in dfs.items() if d > 0}
        if not idf:
            return self._frame([])
        q = bm25_query(self.names, self.text_fields, idf, k, self._avg_len(),
                       to_kql(flt) if flt is not None else None, self.bm25,
                       fields=sorted(flt.fields()) if flt is not None else ())
        return self._frame(self.store.query(q))

    def _chunks(self, ids):
        ids = [str(i) for i in ids]
        for i in range(0, len(ids), self.max_ids):
            yield ids[i:i + self.max_ids]

    def filter_ids(self, ids, flt):
        idc = _q(self.names.id_column)
        out = set()
        for chunk in self._chunks(ids):
            source = _source_for(self.names, sorted(flt.fields()), _id_literals(chunk))
            rows = self.store.query(f"{source}\nfvs_source | where {to_kql(flt)}"
                                    f" | project id = tostring({idc})")
            out |= {r["id"] for r in rows}
        return out

    def fetch(self, ids, columns):
        idc = _q(self.names.id_column)
        cols = [c for c in dict.fromkeys(columns) if c != "id"]
        frames = []
        for chunk in self._chunks(dict.fromkeys(ids)):
            proj = ", ".join([f"id = tostring({idc})"] + [_q(c) for c in cols])
            source = _source_for(self.names, cols, _id_literals(chunk))
            rows = self.store.query(f"{source}\nfvs_source | project {proj}")
            frames.append(pd.DataFrame(rows, columns=["id"] + cols))
        out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["id"] + cols)
        return out.reset_index(drop=True)
