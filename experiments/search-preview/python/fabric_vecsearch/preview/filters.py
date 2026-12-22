"""Metadata filters: one expression, three targets (pandas, Spark SQL, KQL).

Two ways to write a filter, both produce the same expression tree:

1. An OData subset, like Azure AI Search ``$filter``::

       "category eq 'news' and year ge 2024 and not (status eq 'draft')"
       "search.in(region, 'emea,apac') or price lt 9.99"
       "published_at ge 2026-01-01T00:00:00Z and author ne null"

   Operators: eq ne gt ge lt le, and or not, parentheses, search.in(field, 'a,b[,c]'[, ',']).
   Literals: 'strings' ('' escapes a quote), numbers, true/false, null, ISO-8601 datetimes.

2. A Python builder::

       from fabric_vecsearch.preview.filters import field
       f = (field("category") == "news") & (field("year") >= 2024) & ~field("status").isin(["draft"])

Safety: values are never pasted into queries as raw text. Strings are escaped for the
target language and field names must match an allow-list (the profile's filterable fields)
and a strict identifier pattern, so a filter cannot inject SQL or KQL.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Optional, Sequence, Union

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_OPS = {"eq": "==", "ne": "!=", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}


class FilterError(ValueError):
    pass


# ----------------------------------------------------------------------------- tree
class Expr:
    def __and__(self, other: "Expr") -> "Expr":
        return And(self, _as_expr(other))

    def __or__(self, other: "Expr") -> "Expr":
        return Or(self, _as_expr(other))

    def __invert__(self) -> "Expr":
        return Not(self)

    def fields(self) -> set:
        raise NotImplementedError


@dataclass(frozen=True)
class Cmp(Expr):
    field: str
    op: str          # one of eq ne gt ge lt le
    value: Any

    def fields(self):
        return {self.field}


@dataclass(frozen=True)
class In(Expr):
    field: str
    values: tuple

    def fields(self):
        return {self.field}


@dataclass(frozen=True)
class And(Expr):
    left: Expr
    right: Expr

    def fields(self):
        return self.left.fields() | self.right.fields()


@dataclass(frozen=True)
class Or(Expr):
    left: Expr
    right: Expr

    def fields(self):
        return self.left.fields() | self.right.fields()


@dataclass(frozen=True)
class Not(Expr):
    inner: Expr

    def fields(self):
        return self.inner.fields()


def _as_expr(x) -> Expr:
    if not isinstance(x, Expr):
        raise FilterError(f"expected a filter expression, got {type(x).__name__}")
    return x


class field:  # noqa: N801  (reads like a keyword in filter code)
    """Builder: ``field("year") >= 2024``."""

    def __init__(self, name: str):
        _check_ident(name)
        self.name = name

    def __eq__(self, v): return Cmp(self.name, "eq", v)          # type: ignore[override]
    def __ne__(self, v): return Cmp(self.name, "ne", v)          # type: ignore[override]
    def __gt__(self, v): return Cmp(self.name, "gt", v)
    def __ge__(self, v): return Cmp(self.name, "ge", v)
    def __lt__(self, v): return Cmp(self.name, "lt", v)
    def __le__(self, v): return Cmp(self.name, "le", v)
    def isin(self, values: Iterable): return In(self.name, tuple(values))
    def is_null(self): return Cmp(self.name, "eq", None)
    def not_null(self): return Cmp(self.name, "ne", None)
    __hash__ = None  # type: ignore[assignment]


def _check_ident(name: str) -> None:
    if not isinstance(name, str) or not _IDENT.match(name):
        raise FilterError(f"invalid field name {name!r}: use letters, digits and _ only")


# ----------------------------------------------------------------------------- OData parser
_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<dt>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2}))
  | (?P<num>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
  | (?P<str>'(?:[^']|'')*')
  | (?P<lp>\() | (?P<rp>\)) | (?P<comma>,)
  | (?P<word>[A-Za-z_][A-Za-z0-9_.]*)
""", re.VERBOSE)


def _lex(text: str):
    pos, out = 0, []
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise FilterError(f"unexpected character at {pos}: {text[pos:pos + 12]!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        val = m.group(kind)
        if kind == "str":
            val = val[1:-1].replace("''", "'")
        elif kind == "num":
            val = float(val) if any(c in val for c in ".eE") else int(val)
        elif kind == "dt":
            val = datetime.fromisoformat(val.replace("Z", "+00:00"))
        out.append((kind, val))
    out.append(("eof", None))
    return out


class _Parser:
    def __init__(self, text: str):
        self.toks = _lex(text)
        self.i = 0

    def peek(self):
        return self.toks[self.i]

    def take(self, kind=None, word=None):
        k, v = self.toks[self.i]
        if kind and k != kind:
            raise FilterError(f"expected {kind}, found {v!r}")
        if word and (k != "word" or v.lower() != word):
            raise FilterError(f"expected '{word}', found {v!r}")
        self.i += 1
        return v

    def is_word(self, w):
        k, v = self.peek()
        return k == "word" and v.lower() == w

    def parse(self) -> Expr:
        e = self.or_()
        if self.peek()[0] != "eof":
            raise FilterError(f"unexpected {self.peek()[1]!r} after the expression")
        return e

    def or_(self):
        e = self.and_()
        while self.is_word("or"):
            self.take()
            e = Or(e, self.and_())
        return e

    def and_(self):
        e = self.not_()
        while self.is_word("and"):
            self.take()
            e = And(e, self.not_())
        return e

    def not_(self):
        if self.is_word("not"):
            self.take()
            return Not(self.not_())
        return self.atom()

    def atom(self):
        k, v = self.peek()
        if k == "lp":
            self.take()
            e = self.or_()
            self.take("rp")
            return e
        if k == "word" and v.lower() == "search.in":
            self.take()
            self.take("lp")
            name = self.take("word")
            _check_ident(name)
            self.take("comma")
            raw = self.take("str")
            sep = ","
            if self.peek()[0] == "comma":
                self.take()
                sep = self.take("str") or ","
            self.take("rp")
            return In(name, tuple(s.strip() if sep in (",", ", ") else s for s in raw.split(sep) if s != ""))
        if k == "word":
            name = self.take()
            _check_ident(name)
            opk, op = self.peek()
            if opk != "word" or op.lower() not in _OPS:
                raise FilterError(f"expected a comparison (eq ne gt ge lt le) after {name!r}")
            self.take()
            return Cmp(name, op.lower(), self.literal())
        raise FilterError(f"unexpected {v!r}")

    def literal(self):
        k, v = self.peek()
        if k in ("str", "num", "dt"):
            self.take()
            return v
        if k == "word" and v.lower() in ("true", "false", "null"):
            self.take()
            return {"true": True, "false": False, "null": None}[v.lower()]
        raise FilterError(f"expected a literal, found {v!r}")


def parse_filter(f: Union[str, Expr, None]) -> Optional[Expr]:
    if f is None or isinstance(f, Expr):
        return f
    if not isinstance(f, str):
        raise FilterError("filter must be an OData string or a filters.field(...) expression")
    if not f.strip():
        return None
    return _Parser(f).parse()


def check_fields(expr: Optional[Expr], allowed: Optional[Sequence[str]]) -> None:
    """Allow-list: only fields the admin marked filterable may appear."""
    if expr is None or allowed is None:
        return
    bad = sorted(expr.fields() - set(allowed))
    if bad:
        raise FilterError(f"fields not filterable in this profile: {bad}. Filterable: {sorted(allowed)}")


# ----------------------------------------------------------------------------- compilers
def _utc(d: datetime) -> datetime:
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def to_pandas_mask(expr: Optional[Expr], df):
    """Boolean Series over df (missing column -> FilterError)."""
    import numpy as np
    import pandas as pd
    if expr is None:
        return pd.Series(np.ones(len(df), dtype=bool), index=df.index)

    def col(name):
        if name not in df.columns:
            raise FilterError(f"unknown field {name!r}")
        return df[name]

    def lit(series, v):
        if isinstance(v, datetime):
            s = pd.to_datetime(series, utc=True)
            return s, pd.Timestamp(_utc(v))
        return series, v

    def ev(e):
        if isinstance(e, And):
            return ev(e.left) & ev(e.right)
        if isinstance(e, Or):
            return ev(e.left) | ev(e.right)
        if isinstance(e, Not):
            return ~ev(e.inner)
        if isinstance(e, In):
            s = col(e.field)
            return s.notna() & s.isin(list(e.values))
        s = col(e.field)
        if e.value is None:
            if e.op == "eq":
                return s.isna()
            if e.op == "ne":
                return s.notna()
            raise FilterError("null only supports eq / ne")
        s, v = lit(s, e.value)
        r = {"eq": s == v, "ne": s != v, "gt": s > v, "ge": s >= v, "lt": s < v, "le": s <= v}[e.op]
        # SQL / KQL semantics: a comparison with a null value is false, except "ne" which AI Search treats as true
        nulls = s.isna()
        return (r & ~nulls) | (nulls & (e.op == "ne"))

    return ev(expr).astype(bool)


def _sql_lit(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, datetime):
        return f"TIMESTAMP '{_utc(v).strftime('%Y-%m-%d %H:%M:%S.%f')}'"
    s = str(v).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{s}'"


def to_spark_sql(expr: Optional[Expr], column_map: Optional[dict] = None) -> Optional[str]:
    """Spark SQL boolean expression (for df.where(...))."""
    if expr is None:
        return None
    cm = column_map or {}

    def name(f):
        _check_ident(f)
        return f"`{cm.get(f, f)}`"

    sym = {"eq": "=", "ne": "<>", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}

    def ev(e):
        if isinstance(e, And):
            return f"({ev(e.left)} AND {ev(e.right)})"
        if isinstance(e, Or):
            return f"({ev(e.left)} OR {ev(e.right)})"
        if isinstance(e, Not):
            return f"(NOT {ev(e.inner)})"
        if isinstance(e, In):
            if not e.values:
                return "FALSE"
            return f"COALESCE(({name(e.field)} IN ({', '.join(_sql_lit(v) for v in e.values)})), FALSE)"
        if e.value is None:
            return f"({name(e.field)} IS {'NOT ' if e.op == 'ne' else ''}NULL)"
        c = f"({name(e.field)} {sym[e.op]} {_sql_lit(e.value)})"
        return f"COALESCE({c}, {'TRUE' if e.op == 'ne' else 'FALSE'})"

    return ev(expr)


def _kql_lit(v) -> str:
    if v is None:
        raise FilterError("null handled by the caller")
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return f"long({v})"
    if isinstance(v, float):
        return f"real({v!r})"
    if isinstance(v, datetime):
        return f"datetime({_utc(v).strftime('%Y-%m-%dT%H:%M:%S.%fZ')})"
    s = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def to_kql(expr: Optional[Expr], column_map: Optional[dict] = None) -> Optional[str]:
    """KQL predicate for `| where ...`. Uses case-sensitive == like OData eq."""
    if expr is None:
        return None
    cm = column_map or {}

    def name(f):
        _check_ident(f)
        n = cm.get(f, f)
        return n if _IDENT.match(n) else "['" + n.replace("'", "\\'") + "']"

    sym = {"eq": "==", "ne": "!=", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}

    def ev(e):
        if isinstance(e, And):
            return f"({ev(e.left)} and {ev(e.right)})"
        if isinstance(e, Or):
            return f"({ev(e.left)} or {ev(e.right)})"
        if isinstance(e, Not):
            return f"(not({ev(e.inner)}))"
        if isinstance(e, In):
            if not e.values:
                return "false"
            return f"coalesce(({name(e.field)} in ({', '.join(_kql_lit(v) for v in e.values)})), false)"
        if e.value is None:
            return f"({'isnotnull' if e.op == 'ne' else 'isnull'}({name(e.field)}))"
        c = f"({name(e.field)} {sym[e.op]} {_kql_lit(e.value)})"
        if e.op == "ne":
            return f"({c[1:-1]} or isnull({name(e.field)}))"
        return f"coalesce({c}, false)"

    return ev(expr)


def to_odata(expr: Optional[Expr]) -> Optional[str]:
    """Back to a canonical OData string (for logs and the debug output)."""
    if expr is None:
        return None

    def lit(v):
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, datetime):
            return _utc(v).strftime("%Y-%m-%dT%H:%M:%SZ")
        return "'" + str(v).replace("'", "''") + "'"

    def ev(e):
        if isinstance(e, And):
            return f"({ev(e.left)} and {ev(e.right)})"
        if isinstance(e, Or):
            return f"({ev(e.left)} or {ev(e.right)})"
        if isinstance(e, Not):
            return f"not {ev(e.inner)}"
        if isinstance(e, In):
            sep = "|" if any("," in str(v) for v in e.values) else ","
            tail = f", '{sep}'" if sep != "," else ""
            return f"search.in({e.field}, {lit(sep.join(str(v) for v in e.values))}{tail})"
        return f"{e.field} {e.op} {lit(e.value)}"

    return ev(expr)
