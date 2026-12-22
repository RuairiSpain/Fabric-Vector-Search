"""Full Azure AI Search OData $filter language for the SDK (tier 2: complex fields and
per-query filters build on it).

Supported, with the AI Search semantics:
    comparisons      eq ne gt ge lt le          (strings are case-sensitive, like AI Search)
    logic            and or not ( )
    paths            address/city               (complex fields, any depth)
    lambdas          tags/any(), tags/any(t: t eq 'x'), rooms/all(r: r/rate lt 100 and r/smoking eq false)
    functions        search.in(f, 'a,b'[, ',|']), search.ismatch('q'[, 'fields'[, 'simple|full'[, 'any|all']]]),
                     search.ismatchscoring(...) (filters like ismatch), geo.distance(f, geography'POINT(lon lat)') lt 10,
                     geo.intersects(f, geography'POLYGON((lon lat, ...))')
    bare booleans    isActive, not isActive, rooms/any(r: r/smoking)
    literals         'str' (''=quote), numbers, true false null, ISO-8601 datetimes, geography'...'

Three back ends:
    to_kql(ctx)   -> CompiledFilter: a KQL pipe segment (`where ...`, plus `mv-apply` steps for
                     lambdas that need per-element evaluation). Values are always escaped; field
                     names are checked against the index.
    to_spark_sql  -> a Spark SQL predicate over the source table of a Lakehouse index.
    matches(doc)  -> Python evaluation (LocalEngine, permission trimming, tests).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field as dc_field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .._time import parse_iso


class ODataError(ValueError):
    pass


# =========================================================================== AST
class Node:
    def paths(self) -> List[Tuple[str, ...]]:
        return []

    def __and__(self, o):
        return And(self, o)

    def __or__(self, o):
        return Or(self, o)


@dataclass
class Path(Node):
    parts: Tuple[str, ...]           # ("address", "city"); a lambda variable is parts[0]

    def __str__(self):
        return "/".join(self.parts)


@dataclass
class Cmp(Node):
    left: Any                        # Path | GeoDistance
    op: str
    value: Any

    def paths(self):
        return self.left.paths() if isinstance(self.left, Node) and not isinstance(self.left, Path) else [self.left.parts]


@dataclass
class BoolRef(Node):
    path: Path

    def paths(self):
        return [self.path.parts]


@dataclass
class In(Node):
    path: Path
    values: Tuple[str, ...]

    def paths(self):
        return [self.path.parts]


@dataclass
class And(Node):
    left: Node
    right: Node

    def paths(self):
        return self.left.paths() + self.right.paths()


@dataclass
class Or(Node):
    left: Node
    right: Node

    def paths(self):
        return self.left.paths() + self.right.paths()


@dataclass
class Not(Node):
    inner: Node

    def paths(self):
        return self.inner.paths()


@dataclass
class Lambda(Node):
    path: Path
    kind: str                        # any | all
    var: Optional[str]
    body: Optional[Node]

    def paths(self):
        out = [self.path.parts]
        if self.body is not None:
            for p in self.body.paths():
                if p and p[0] == self.var:
                    out.append(self.path.parts + p[1:])
        return out


@dataclass
class IsMatch(Node):
    query: str
    fields: Optional[List[str]]
    query_type: str = "simple"
    mode: str = "any"
    scoring: bool = False


@dataclass
class GeoDistance(Node):
    path: Path
    lon: float
    lat: float

    def paths(self):
        return [self.path.parts]


@dataclass
class GeoIntersects(Node):
    path: Path
    polygon: List[Tuple[float, float]]

    def paths(self):
        return [self.path.parts]


@dataclass
class Const(Node):
    value: bool


@dataclass
class Principals(Node):
    """Tier 4 permission trimming: true when any principal field intersects the caller's ids
    (or holds 'all'). Built by the SDK, never parsed from user text."""
    fields: Tuple[str, ...]
    ids: Tuple[str, ...]

    def paths(self):
        return [(f,) for f in self.fields]


# =========================================================================== lexer / parser
_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<geo>geography'(?:[^']|'')*')
  | (?P<dt>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2}))
  | (?P<num>-?(?:\d+\.?\d*(?:[eE][+-]?\d+)?|INF|NaN))
  | (?P<str>'(?:[^']|'')*')
  | (?P<lp>\() | (?P<rp>\)) | (?P<comma>,) | (?P<slash>/) | (?P<colon>:)
  | (?P<word>[A-Za-z_][A-Za-z0-9_.]*)
""", re.VERBOSE)
_OPS = ("eq", "ne", "gt", "ge", "lt", "le")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _lex(text: str):
    pos, out = 0, []
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise ODataError(f"unexpected character at {pos}: {text[pos:pos + 12]!r}")
        pos = m.end()
        k = m.lastgroup
        if k == "ws":
            continue
        v = m.group(k)
        if k == "str":
            v = v[1:-1].replace("''", "'")
        elif k == "geo":
            v = v[len("geography'"):-1].replace("''", "'")
        elif k == "num":
            v = float(v) if any(c in v for c in ".eEIN") else int(v)
        elif k == "dt":
            v = parse_iso(v)
        out.append((k, v))
    out.append(("eof", None))
    return out


def _parse_point(wkt: str) -> Tuple[float, float]:
    m = re.match(r"^\s*POINT\s*\(\s*(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s*\)\s*$", wkt, re.I)
    if not m:
        raise ODataError(f"expected geography'POINT(lon lat)', got {wkt!r}")
    return float(m.group(1)), float(m.group(2))


def _parse_polygon(wkt: str) -> List[Tuple[float, float]]:
    m = re.match(r"^\s*POLYGON\s*\(\(\s*(.+?)\s*\)\)\s*$", wkt, re.I)
    if not m:
        raise ODataError(f"expected geography'POLYGON((lon lat, ...))', got {wkt!r}")
    pts = []
    for pair in m.group(1).split(","):
        a = pair.split()
        if len(a) != 2:
            raise ODataError(f"bad polygon point {pair!r}")
        pts.append((float(a[0]), float(a[1])))
    if len(pts) < 4 or pts[0] != pts[-1]:
        raise ODataError("a polygon needs at least 4 points and must be closed (first == last)")
    return pts


class _Parser:
    def __init__(self, text: str):
        self.t, self.i, self.vars = _lex(text), 0, []

    def peek(self, o=0):
        return self.t[min(self.i + o, len(self.t) - 1)]

    def take(self, kind=None):
        k, v = self.t[self.i]
        if kind and k != kind:
            raise ODataError(f"expected {kind}, found {v!r}")
        self.i += 1
        return v

    def word(self, w, o=0):
        k, v = self.peek(o)
        return k == "word" and v.lower() == w

    def parse(self) -> Node:
        e = self.or_()
        if self.peek()[0] != "eof":
            raise ODataError(f"unexpected {self.peek()[1]!r}")
        return e

    def or_(self):
        e = self.and_()
        while self.word("or"):
            self.take()
            e = Or(e, self.and_())
        return e

    def and_(self):
        e = self.not_()
        while self.word("and"):
            self.take()
            e = And(e, self.not_())
        return e

    def not_(self):
        if self.word("not"):
            self.take()
            return Not(self.not_())
        return self.atom()

    def path(self) -> Path:
        parts = [self.take("word")]
        while self.peek()[0] == "slash" and self.peek(1)[0] == "word" and self.peek(1)[1] not in ("any", "all"):
            self.take()
            parts.append(self.take("word"))
        for p in parts:
            if not _IDENT.match(p):
                raise ODataError(f"invalid field name {p!r}")
        return Path(tuple(parts))

    def atom(self) -> Node:
        k, v = self.peek()
        if k == "lp":
            self.take()
            e = self.or_()
            self.take("rp")
            return self._maybe_cmp_bool(e)
        if k != "word":
            raise ODataError(f"unexpected {v!r}")
        lw = v.lower()
        if lw in ("true", "false"):
            self.take()
            return Const(lw == "true")
        if lw == "search.in":
            self.take(); self.take("lp")
            p = self.path(); self.take("comma")
            raw = self.take("str")
            seps = ", "
            if self.peek()[0] == "comma":
                self.take()
                seps = self.take("str") or ","
            self.take("rp")
            vals = [x for x in re.split("[" + re.escape(seps) + "]", raw) if x != ""]
            return In(p, tuple(vals))
        if lw in ("search.ismatch", "search.ismatchscoring"):
            self.take(); self.take("lp")
            args = [self.take("str")]
            while self.peek()[0] == "comma":
                self.take()
                args.append(self.take("str"))
            self.take("rp")
            fields = [f.strip() for f in args[1].split(",") if f.strip()] if len(args) > 1 and args[1] else None
            qt = (args[2] if len(args) > 2 else "simple").lower()
            md = (args[3] if len(args) > 3 else "any").lower()
            if qt not in ("simple", "full") or md not in ("any", "all"):
                raise ODataError("search.ismatch query type must be simple|full and mode any|all")
            return IsMatch(args[0], fields, qt, md, scoring=lw.endswith("scoring"))
        if lw == "geo.distance":
            self.take(); self.take("lp")
            p = self.path(); self.take("comma")
            lon, lat = _parse_point(self.take("geo"))
            self.take("rp")
            opk, op = self.peek()
            if opk != "word" or op.lower() not in ("lt", "le", "gt", "ge"):
                raise ODataError("geo.distance must be compared with lt, le, gt or ge")
            self.take()
            val = self.take("num")
            return Cmp(GeoDistance(p, lon, lat), op.lower(), float(val))
        if lw == "geo.intersects":
            self.take(); self.take("lp")
            p = self.path(); self.take("comma")
            poly = _parse_polygon(self.take("geo"))
            self.take("rp")
            return GeoIntersects(p, poly)
        p = self.path()
        if self.peek()[0] == "slash" and self.peek(1)[0] == "word" and self.peek(1)[1] in ("any", "all"):
            self.take()
            kind = self.take("word")
            self.take("lp")
            if self.peek()[0] == "rp":
                if kind == "all":
                    raise ODataError("all() needs a lambda: path/all(x: ...)")
                self.take()
                return Lambda(p, "any", None, None)
            var = self.take("word")
            self.take("colon")
            self.vars.append(var)
            body = self.or_()
            self.vars.pop()
            self.take("rp")
            return Lambda(p, kind, var, body)
        opk, op = self.peek()
        if opk == "word" and op.lower() in _OPS:
            self.take()
            return Cmp(p, op.lower(), self.literal())
        return BoolRef(p)

    def _maybe_cmp_bool(self, e):
        return e

    def literal(self):
        k, v = self.peek()
        if k in ("str", "num", "dt"):
            self.take()
            return v
        if k == "word" and v.lower() in ("true", "false", "null"):
            self.take()
            return {"true": True, "false": False, "null": None}[v.lower()]
        raise ODataError(f"expected a literal, found {v!r}")


def parse(text: Union[str, Node, None]) -> Optional[Node]:
    if text is None or isinstance(text, Node):
        return text
    if not isinstance(text, str):
        raise ODataError("filter must be an OData string")
    return _Parser(text).parse() if text.strip() else None


def conj(*nodes: Optional[Node]) -> Optional[Node]:
    out = None
    for n in nodes:
        if n is None:
            continue
        out = n if out is None else And(out, n)
    return out


def text_predicates(node: Optional[Node]):
    """Yield every text predicate occurrence without compiling the filter."""
    pending = [node]
    while pending:
        n = pending.pop()
        if isinstance(n, IsMatch):
            yield n
        elif isinstance(n, (And, Or)):
            pending.extend((n.right, n.left))
        elif isinstance(n, Not):
            pending.append(n.inner)
        elif isinstance(n, Lambda):
            pending.append(n.body)


# =========================================================================== schema helpers
def _edm(f) -> str:
    return f.type


def resolve(index, parts: Sequence[str], scope: Optional[Dict[str, Any]] = None):
    """Field object for a path. scope maps lambda variables to their collection field."""
    scope = scope or {}
    if parts[0] in scope:
        f = scope[parts[0]]
        rest = parts[1:]
    else:
        f = index.field(parts[0]) if hasattr(index, "field") else None
        rest = parts[1:]
    for p in rest:
        subs = f.fields or []
        nxt = next((x for x in subs if x.name == p), None)
        if nxt is None:
            raise ODataError(f"unknown sub-field {p!r} in {'/'.join(parts)}")
        f = nxt
    return f


def check(node: Optional[Node], index, allow: Callable[[Any], bool] = lambda f: bool(f.filterable)) -> None:
    """Every path must exist; leaves must be filterable (AI Search rule)."""
    if node is None:
        return

    def walk(n, scope):
        if isinstance(n, (And, Or)):
            walk(n.left, scope); walk(n.right, scope)
        elif isinstance(n, Not):
            walk(n.inner, scope)
        elif isinstance(n, Lambda):
            f = _field(n.path.parts, scope)
            if not f.type.startswith("Collection("):
                raise ODataError(f"{n.path} is not a collection; any/all need a collection")
            if n.body is not None:
                walk(n.body, dict(scope, **{n.var: f}))
            elif not allow(f) and not f.fields:
                raise ODataError(f"field {n.path} is not filterable")
        elif isinstance(n, (Cmp, BoolRef, In, GeoIntersects)):
            p = n.left.path.parts if isinstance(n, Cmp) and isinstance(n.left, GeoDistance) else \
                (n.left.parts if isinstance(n, Cmp) else n.path.parts)
            f = _field(p, scope)
            if p[0] in scope and len(p) == 1:
                return            # lambda variable of a simple collection: the collection was checked
            if not allow(f):
                raise ODataError(f"field {'/'.join(p)} is not filterable")

    def _field(parts, scope):
        try:
            return resolve(index, parts, scope)
        except KeyError:
            raise ODataError(f"unknown field {parts[0]!r}") from None

    walk(node, {})


# =========================================================================== KQL back end
def _ident(name: str) -> str:
    if _IDENT.match(name):
        return name
    raise ODataError(f"bad identifier {name!r}")


def kql_str(v: str) -> str:
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def _utc(d: datetime) -> datetime:
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def kql_lit(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return f"long({v})"
    if isinstance(v, float):
        if math.isinf(v):
            return "real(+inf)" if v > 0 else "real(-inf)"
        if math.isnan(v):
            return "real(nan)"
        return f"real({v!r})"
    if isinstance(v, datetime):
        return f"datetime({_utc(v).strftime('%Y-%m-%dT%H:%M:%S.%fZ')})"
    return kql_str(v)


_CAST = {"Edm.String": "tostring", "Edm.Int32": "tolong", "Edm.Int64": "tolong", "Edm.Int16": "tolong",
         "Edm.SByte": "tolong", "Edm.Byte": "tolong", "Edm.Double": "toreal", "Edm.Single": "toreal",
         "Edm.Half": "toreal", "Edm.Boolean": "tobool", "Edm.DateTimeOffset": "todatetime"}
_SYM = {"eq": "==", "ne": "!=", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}


def _elem_type(f) -> str:
    t = f.type
    return t[len("Collection("):-1] if t.startswith("Collection(") else t


@dataclass
class CompiledFilter:
    where: str
    pre: List[str] = dc_field(default_factory=list)
    post: List[str] = dc_field(default_factory=list)

    @property
    def pipe(self) -> str:
        """Pipe segment to append after a table: 'mv-apply ... | where ... | project-away ...'."""
        return " | ".join(self.pre + [f"where {self.where}"] + self.post)

    def __str__(self):
        return self.pipe


class KqlContext:
    """Compiles a filter against one index. text_predicate(query, fields, qtype, mode) -> KQL
    boolean is supplied by the text engine for search.ismatch."""

    def __init__(self, index, text_predicate: Optional[Callable[..., str]] = None, column=None):
        self.index = index
        self.text_predicate = text_predicate
        self.column = column or (lambda name: _q(name))
        self._n = 0

    def compile(self, node: Optional[Node]) -> Optional[CompiledFilter]:
        if node is None:
            return None
        pre: List[str] = []
        self._lambda_cols = []
        where = self._ev(node, {}, pre)
        post = [f"project-away {', '.join(v for v in self._lambda_cols)}"] if self._lambda_cols else []
        return CompiledFilter(where, pre, post)

    # ------------------------------------------------------------------ expressions
    _lambda_cols: List[str]

    def _ev(self, n, scope, pre) -> str:
        if isinstance(n, And):
            return f"({self._ev(n.left, scope, pre)} and {self._ev(n.right, scope, pre)})"
        if isinstance(n, Or):
            return f"({self._ev(n.left, scope, pre)} or {self._ev(n.right, scope, pre)})"
        if isinstance(n, Not):
            return f"(not({self._ev(n.inner, scope, pre)}))"
        if isinstance(n, Const):
            return "true" if n.value else "false"
        if isinstance(n, Principals):
            ids = "dynamic([" + ", ".join(kql_str(i) for i in n.ids + ("all",)) + "])"
            parts = [f"array_length(set_intersect(todynamic({self.column(f)}), {ids})) > 0" for f in n.fields]
            return "(" + " or ".join(parts) + ")"
        if isinstance(n, IsMatch):
            if self.text_predicate is None:
                raise ODataError("search.ismatch needs searchable fields")
            return "(" + self.text_predicate(n.query, n.fields, n.query_type, n.mode) + ")"
        if isinstance(n, GeoIntersects):
            lon, lat = self._geo(n.path, scope)
            ring = ", ".join(f"[{x!r}, {y!r}]" for x, y in n.polygon)
            return f"geo_point_in_polygon({lon}, {lat}, dynamic({{\"type\": \"Polygon\", \"coordinates\": [[{ring}]]}}))"
        if isinstance(n, Cmp) and isinstance(n.left, GeoDistance):
            g = n.left
            lon, lat = self._geo(g.path, scope)
            return f"(geo_distance_2points({lon}, {lat}, {g.lon!r}, {g.lat!r}) / 1000.0 {_SYM[n.op]} {float(n.value)!r})"
        if isinstance(n, Lambda):
            return self._lambda(n, scope, pre)
        if isinstance(n, In):
            expr, f = self._expr(n.path, scope)
            if not n.values:
                return "false"
            return f"({expr} in ({', '.join(kql_str(v) for v in n.values)}))"
        if isinstance(n, BoolRef):
            expr, f = self._expr(n.path, scope)
            return f"({expr} == true)"
        if isinstance(n, Cmp):
            expr, f = self._expr(n.left, scope)
            if n.value is None:
                return f"({'isnotnull' if n.op == 'ne' else 'isnull'}({expr}))" if _elem_type(f) != "Edm.String" else \
                    f"({'isnotempty' if n.op == 'ne' else 'isempty'}({expr}))"
            c = f"{expr} {_SYM[n.op]} {kql_lit(n.value)}"
            return f"({c} or isnull({expr}))" if n.op == "ne" and _elem_type(f) != "Edm.String" else f"({c})"
        raise ODataError(f"cannot compile {n!r}")

    def _geo(self, path, scope):
        expr, f = self._expr(path, scope, raw=True)
        if _elem_type(f) != "Edm.GeographyPoint":
            raise ODataError(f"{path} is not an Edm.GeographyPoint field")
        return f"toreal({expr}['coordinates'][0])", f"toreal({expr}['coordinates'][1])"

    def _expr(self, path: Path, scope, raw: bool = False) -> Tuple[str, Any]:
        parts = path.parts
        f = resolve(self.index, parts, {k: v[0] for k, v in scope.items()})
        if parts[0] in scope:
            base = scope[parts[0]][1]
            rest = parts[1:]
        else:
            base = self.column(parts[0])
            rest = parts[1:]
        if not rest and parts[0] not in scope:
            return base, f
        e = base
        for p in rest:
            e = f"{e}[{kql_str(p)}]"
        if raw:
            return e, f
        cast = _CAST.get(_elem_type(f), "todynamic") if not f.type.startswith("Collection(") else "todynamic"
        return f"{cast}({e})", f

    def _lambda(self, n: Lambda, scope, pre) -> str:
        coll_expr, f = self._expr(n.path, scope, raw=True)
        coll_expr = coll_expr if (n.path.parts[0] in scope or len(n.path.parts) > 1) else coll_expr
        et = _elem_type(f)
        if n.body is None:
            return f"(array_length(todynamic({coll_expr})) > 0)"
        fast = self._fast_lambda(n, coll_expr, et)
        if fast is not None:
            return fast
        if scope:
            raise ODataError("nested any/all over complex collections needs a simpler condition "
                             "(eq / search.in on the inner collection)")
        self._n += 1
        var = f"fvs_e{self._n}"
        col = f"fvs_l{self._n}"
        typed = var if f.fields else f"{_CAST.get(et, 'todynamic')}({var})"
        inner_scope = {n.var: (f, var if f.fields else None)}
        if not f.fields:
            inner_scope = {n.var: (f, var)}
        cond = self._ev_elem(n.body, inner_scope, typed, f)
        self._lambda_cols.append(col)
        agg = f"countif({cond}) > 0" if n.kind == "any" else f"countif(not({cond})) == 0"
        pre.append(f"mv-apply {var} = todynamic({coll_expr}) to typeof(dynamic) on (summarize {col} = {agg})")
        return f"({col})"

    def _ev_elem(self, body, scope, typed, f):
        # element-level evaluation: a bare variable of a simple collection is the typed element
        class _Ctx(KqlContext):
            pass
        sub = _Ctx(self.index, self.text_predicate, self.column)
        sub._n = self._n + 100
        sub._lambda_cols = []
        var_name = next(iter(scope))
        fld, var = scope[var_name]

        def ev(n):
            if isinstance(n, And):
                return f"({ev(n.left)} and {ev(n.right)})"
            if isinstance(n, Or):
                return f"({ev(n.left)} or {ev(n.right)})"
            if isinstance(n, Not):
                return f"(not({ev(n.inner)}))"
            if isinstance(n, (Cmp, In, BoolRef)) and not (isinstance(n, Cmp) and isinstance(n.left, GeoDistance)):
                p = n.left if isinstance(n, Cmp) else n.path
                if p.parts == (var_name,):
                    if isinstance(n, In):
                        return f"({typed} in ({', '.join(kql_str(v) for v in n.values)}))"
                    if isinstance(n, BoolRef):
                        return f"({typed} == true)"
                    if n.value is None:
                        return f"({'isnotnull' if n.op == 'ne' else 'isnull'}({typed}))"
                    return f"({typed} {_SYM[n.op]} {kql_lit(n.value)})"
            return sub._ev(n, {var_name: (fld, var)}, [])
        return ev(body)

    @staticmethod
    def _fast_lambda(n: Lambda, coll: str, et: str) -> Optional[str]:
        """Set functions for the common simple-collection patterns (no mv-apply)."""
        b, v = n.body, n.var
        coll = f"todynamic({coll})"

        def is_var(p):
            return isinstance(p, Path) and p.parts == (v,)
        neg = False
        if isinstance(b, Not):
            neg, b = True, b.inner
        if isinstance(b, Cmp) and is_var(b.left) and b.value is not None and not isinstance(b.value, datetime):
            lit = kql_lit(b.value) if not isinstance(b.value, str) else kql_str(b.value)
            if et == "Edm.String" or isinstance(b.value, bool):
                lit = kql_str(b.value) if isinstance(b.value, str) else lit
            op = b.op
            if neg:
                op = {"eq": "ne", "ne": "eq", "gt": "le", "ge": "lt", "lt": "ge", "le": "gt"}[op]
            if op == "eq":
                has = f"set_has_element({coll}, {lit})"
                return f"({has})" if n.kind == "any" else f"(array_length(set_difference({coll}, dynamic([{lit}]))) == 0)"
            if op == "ne":
                return f"(array_length(set_difference({coll}, dynamic([{lit}]))) > 0)" if n.kind == "any" \
                    else f"(not(set_has_element({coll}, {lit})))"
            if isinstance(b.value, (int, float)) and not isinstance(b.value, bool):
                stat = ("max" if op in ("gt", "ge") else "min") if n.kind == "any" else ("min" if op in ("gt", "ge") else "max")
                return f"(toreal(series_stats_dynamic({coll})['{stat}']) {_SYM[op]} {float(b.value)!r})"
        if isinstance(b, In) and is_var(b.path):
            lst = "dynamic([" + ", ".join(kql_str(x) for x in b.values) + "])"
            if (n.kind == "any") != neg:
                return f"(array_length(set_intersect({coll}, {lst}))" + (" > 0)" if n.kind == "any" else " == 0)")
            return f"(array_length(set_difference({coll}, {lst}))" + (" == 0)" if n.kind == "all" else " > 0)")
        return None


def _q(name: str) -> str:
    if _IDENT.match(name):
        return name
    if "'" in name or "]" in name:
        raise ODataError(f"identifier not allowed: {name!r}")
    return "['" + name + "']"


def to_kql(node: Optional[Node], index, text_predicate=None) -> Optional[CompiledFilter]:
    return KqlContext(index, text_predicate).compile(node)


# =========================================================================== Spark SQL back end
_SQL_OPS = {"eq": "=", "ne": "<>", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}
_NUMERIC = {"Edm.Int16", "Edm.Int32", "Edm.Int64", "Edm.SByte", "Edm.Byte", "Edm.Double", "Edm.Single", "Edm.Half"}


def _sql_str(v: str) -> str:
    return "'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _sql_lit(v, edm: str) -> str:
    """Literal for a column of the given type. A literal of another type is an error."""
    if isinstance(v, bool):
        ok, out = edm == "Edm.Boolean", "TRUE" if v else "FALSE"
    elif isinstance(v, (int, float)):
        ok = edm in _NUMERIC and (isinstance(v, float) or -2 ** 63 <= v < 2 ** 63)
        out = f"{v}L" if isinstance(v, int) else f"{v!r}D" if math.isfinite(v) else f"DOUBLE('{v!r}')"
    elif edm == "Edm.DateTimeOffset":
        try:
            d = _utc(v if isinstance(v, datetime) else parse_iso(v))
        except ValueError:
            raise ODataError(f"{v!r} is not a date and time") from None
        ok, out = True, f"TIMESTAMP '{d.strftime('%Y-%m-%d %H:%M:%S.%f')}+00:00'"
    else:
        ok, out = edm == "Edm.String" and isinstance(v, str), _sql_str(str(v))
    if not ok:
        raise ODataError(f"cannot compare a field of type {edm} with {v!r}")
    return out


def to_spark_sql(node: Optional[Node], index) -> Optional[str]:
    """Spark SQL predicate with the null rules of matches(): a comparison with a null value is false,
    except ne, which is true. Every term is therefore true or false, never null."""
    if node is None:
        return None

    def expr(path, scope):
        f = resolve(index, path.parts, {k: v[0] for k, v in scope.items()})
        parts = [_ident(p) for p in path.parts]
        first = scope[parts[0]][1] if parts[0] in scope else f"`{parts[0]}`"
        return ".".join([first] + [f"`{p}`" for p in parts[1:]]), f

    def ev(n, scope):
        if isinstance(n, (And, Or)):
            return f"({ev(n.left, scope)} {'AND' if isinstance(n, And) else 'OR'} {ev(n.right, scope)})"
        if isinstance(n, Not):
            return f"(NOT {ev(n.inner, scope)})"
        if isinstance(n, Const):
            return "TRUE" if n.value else "FALSE"
        if isinstance(n, Principals):
            ids = ", ".join(_sql_str(i) for i in n.ids + ("all",))
            return "(" + " OR ".join(f"COALESCE(arrays_overlap(`{_ident(f)}`, array({ids})), FALSE)"
                                     for f in n.fields) + ")"
        if isinstance(n, Lambda):
            e, f = expr(n.path, scope)
            if n.body is None:
                return f"COALESCE(size({e}) > 0, FALSE)"
            var = f"fvs_x{len(scope)}"
            body = ev(n.body, dict(scope, **{n.var: (f, var)}))
            fn, empty = ("exists", "FALSE") if n.kind == "any" else ("forall", "TRUE")
            return f"COALESCE({fn}({e}, {var} -> {body}), {empty})"
        if isinstance(n, In):
            e, f = expr(n.path, scope)
            if not n.values:
                return "FALSE"
            return f"COALESCE(CAST({e} AS STRING) IN ({', '.join(_sql_str(v) for v in n.values)}), FALSE)"
        if isinstance(n, BoolRef):
            return f"COALESCE({expr(n.path, scope)[0]} = TRUE, FALSE)"
        if isinstance(n, Cmp) and not isinstance(n.left, GeoDistance):
            e, f = expr(n.left, scope)
            if n.value is None:
                return f"({e} IS {'NULL' if n.op == 'eq' else 'NOT NULL'})"
            if isinstance(n.value, float) and math.isnan(n.value):
                return "TRUE" if n.op == "ne" else "FALSE"
            c = f"{e} {_SQL_OPS[n.op]} {_sql_lit(n.value, _elem_type(f))}"
            if n.op in ("gt", "ge") and _elem_type(f) in ("Edm.Double", "Edm.Single", "Edm.Half"):
                c += f" AND NOT isnan({e})"          # Spark sorts NaN above every number
            return f"COALESCE({c}, {'TRUE' if n.op == 'ne' else 'FALSE'})"
        raise ODataError("search.ismatch and geo functions are not supported in a Lakehouse filter")
    return ev(node, {})


# =========================================================================== Python back end
def _get(doc: Any, parts: Sequence[str]):
    v = doc
    for p in parts:
        if v is None:
            return None
        v = v.get(p) if isinstance(v, dict) else None
    return v


def _norm(v):
    if isinstance(v, str) and re.match(r"^\d{4}-\d{2}-\d{2}T", v):
        try:
            return _utc(parse_iso(v))
        except ValueError:
            return v
    if isinstance(v, datetime):
        return _utc(v)
    return v


def _cmp(a, op, b) -> bool:
    a, b = _norm(a), _norm(b)
    if b is None:
        return (a is None) if op == "eq" else (a is not None)
    if a is None:
        return op == "ne"
    try:
        if op == "eq":
            return a == b
        if op == "ne":
            return a != b
        return {"gt": a > b, "ge": a >= b, "lt": a < b, "le": a <= b}[op]
    except TypeError:
        return False


def haversine_km(lon1, lat1, lon2, lat2) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def point_of(v) -> Optional[Tuple[float, float]]:
    if isinstance(v, dict) and v.get("coordinates"):
        c = v["coordinates"]
        return float(c[0]), float(c[1])
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return float(v[0]), float(v[1])
    return None


def _in_polygon(x, y, poly) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-300) + x1:
            inside = not inside
    return inside


def matches(node: Optional[Node], doc: dict, text_match: Optional[Callable[..., bool]] = None) -> bool:
    if node is None:
        return True

    def ev(n, env):
        def val(p: Path):
            if p.parts[0] in env:
                return _get(env[p.parts[0]], p.parts[1:]) if len(p.parts) > 1 else env[p.parts[0]]
            return _get(doc, p.parts)
        if isinstance(n, And):
            return ev(n.left, env) and ev(n.right, env)
        if isinstance(n, Or):
            return ev(n.left, env) or ev(n.right, env)
        if isinstance(n, Not):
            return not ev(n.inner, env)
        if isinstance(n, Const):
            return n.value
        if isinstance(n, Principals):
            ids = set(n.ids) | {"all"}
            return any(bool(ids & set(doc.get(f) or [])) for f in n.fields)
        if isinstance(n, IsMatch):
            if text_match is None:
                raise ODataError("search.ismatch is not available here")
            return text_match(doc, n.query, n.fields, n.query_type, n.mode)
        if isinstance(n, GeoIntersects):
            pt = point_of(val(n.path))
            return pt is not None and _in_polygon(pt[0], pt[1], n.polygon)
        if isinstance(n, Cmp) and isinstance(n.left, GeoDistance):
            pt = point_of(val(n.left.path))
            if pt is None:
                return False
            return _cmp(haversine_km(pt[0], pt[1], n.left.lon, n.left.lat), n.op, float(n.value))
        if isinstance(n, Lambda):
            coll = val(n.path) or []
            if n.body is None:
                return len(coll) > 0
            res = [ev(n.body, dict(env, **{n.var: x})) for x in coll]
            return any(res) if n.kind == "any" else all(res)
        if isinstance(n, In):
            v = val(n.path)
            return v is not None and str(v) in n.values
        if isinstance(n, BoolRef):
            return val(n.path) is True
        if isinstance(n, Cmp):
            return _cmp(val(n.left), n.op, n.value)
        raise ODataError(f"cannot evaluate {n!r}")
    return bool(ev(node, {}))
