"""A small scalar KQL predicate grammar for source and indexer pushdown."""
from __future__ import annotations

import re
from typing import Collection, Optional

_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_DURATION = r"(?:\d+(?:\.\d+)?(?:microsecond|tick|ms|d|h|m|s)\b)"
_STRING = (r"""@'(?:[^']|'')*'|@"(?:[^"]|"")*"|"""
           r"""'(?:[^'\\]|\\['"\\nrt])*'|"(?:[^"\\]|\\['"\\nrt])*["]""")
_TYPED = (rf"(?:int|long|real|decimal)\( *[+-]?{_NUMBER} *\)|bool\( *(?:true|false) *\)|"
          r"datetime\( *\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)? *\)|"
          rf"timespan\( *(?:{_DURATION}|\d{{1,2}}:\d{{2}}:\d{{2}}(?:\.\d+)?) *\)|dynamic\( *null *\)")
_LIST = frozenset(("in", "!in", "in~", "!in~", "has_any", "has_all"))
_SCALAR = frozenset(("==", "!=", ">", "<", ">=", "<=", "=~", "!~", "has", "has_cs", "!has", "!has_cs",
                     "contains", "contains_cs", "!contains", "!contains_cs", "startswith", "startswith_cs",
                     "!startswith", "!startswith_cs", "endswith", "endswith_cs", "!endswith", "!endswith_cs",
                     "hasprefix", "hasprefix_cs", "!hasprefix", "!hasprefix_cs",
                     "hassuffix", "hassuffix_cs", "!hassuffix", "!hassuffix_cs"))
_OP = "|".join(re.escape(x) + (r"(?![A-Za-z_0-9])" if x[-1].isalpha() else "")
               for x in sorted(_LIST | _SCALAR, key=lambda x: (-len(x), x)))
_TOK = re.compile(rf"(?P<literal>{_TYPED}|{_STRING}|{_DURATION}|{_NUMBER}|true\b|false\b)"
                  rf"""|(?P<column>\[(?:'[^'\\]+'|"[^"\\]+")\])|(?P<operator>{_OP})"""
                  r"|(?P<name>[A-Za-z_][A-Za-z_0-9]*)|(?P<punct>[(),+-])", re.ASCII)
_FUNCTIONS = {name: (1, 1) for name in (
    "ago", "isnull", "isnotnull", "isempty", "isnotempty", "strlen", "tolower", "toupper",
    "tostring", "tobool", "toint", "tolong", "todouble", "todatetime", "totimespan")}
_FUNCTIONS.update({"now": (0, 0), "bin": (2, 2), "min_of": (2, 16), "max_of": (2, 16)})


class _Predicate:
    def __init__(self, source: str):
        self.tokens = []
        start = 0
        while start < len(source):
            if source[start] == " ":
                start += 1
                continue
            match = _TOK.match(source, start)
            if match is None:
                self.fail()
            self.tokens.append((match.lastgroup, match.group()))
            start = match.end()
            if len(self.tokens) > 512:
                self.fail()
        self.tokens.append(("end", ""))
        self.i = 0
        self.columns = set()

    @staticmethod
    def fail():
        raise ValueError("source.where must be a single supported predicate on the source table's columns")

    def accept(self, *values):
        if self.tokens[self.i][1] in values:
            self.i += 1
            return True
        return False

    def need(self, value):
        if not self.accept(value):
            self.fail()

    def expression(self, depth=0):
        if depth > 24:
            self.fail()
        self.comparison(depth)
        while self.accept("and", "or"):
            self.comparison(depth)

    def comparison(self, depth):
        self.value(depth)
        op = self.tokens[self.i][1]
        if op in _SCALAR:
            self.i += 1
            self.value(depth)
        elif op in _LIST:
            self.i += 1
            self.need("(")
            self.literal()
            while self.accept(","):
                self.literal()
            self.need(")")

    def literal(self):
        signed = self.accept("+", "-")
        typ, val = self.tokens[self.i]
        if typ != "literal" or signed and not re.fullmatch(_NUMBER, val, re.ASCII):
            self.fail()
        self.i += 1

    def value(self, depth):
        if self.accept("not"):
            self.need("(")
            self.expression(depth + 1)
            self.need(")")
        elif self.accept("("):
            self.expression(depth + 1)
            self.need(")")
        else:
            typ, name = self.tokens[self.i]
            if typ == "literal" or name in ("+", "-"):
                self.literal()
            elif typ in ("name", "column") and name not in ("and", "or"):
                self.i += 1
                if not self.accept("("):
                    self.columns.add(name[2:-2] if typ == "column" else name)
                    return
                if name not in _FUNCTIONS:
                    self.fail()
                lo, hi = _FUNCTIONS[name]
                n = 0
                if not self.accept(")"):
                    while True:
                        self.expression(depth + 1)
                        n += 1
                        if n > hi:
                            self.fail()
                        if not self.accept(","):
                            break
                    self.need(")")
                if n < lo:
                    self.fail()
            else:
                self.fail()


def check_where(predicate: Optional[str], *, columns: Optional[Collection[str]] = None) -> Optional[str]:
    """Check syntax, and when supplied, bind names to the source schema."""
    if predicate is None or isinstance(predicate, str) and predicate.strip(" ") == "":
        return None
    if not isinstance(predicate, str) or len(predicate) > 8192 or any(ord(c) < 32 or ord(c) == 127 for c in predicate):
        _Predicate.fail()
    parsed = _Predicate(predicate)
    parsed.expression()
    if parsed.tokens[parsed.i][0] != "end":
        parsed.fail()
    if columns is not None and not parsed.columns.issubset(columns):
        raise ValueError("source.where references a name not in the source table schema")
    return predicate
