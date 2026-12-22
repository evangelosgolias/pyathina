"""Parse Igor Pro command lines for the console's Igor Pro emulation.

The grammar follows Igor's command line (see "Working with Commands" in the
Igor Pro manual):

* several commands on one line, separated by ``;``; ``//`` starts a comment;
* assignments ``dest = expr`` (also ``+= -= *= /=``) where ``dest`` may
  carry Igor subranges: ``w[0,99;2]``, ``w[][3]``, ``w(1,10)``;
* operations with flags: ``Make/O/N=(10,20) img``;
* Igor operator precedence (highest first): ``^ << >>``; unary
  ``- ! ~``; ``* /``; ``+ -``; comparisons and ``& | %^`` (right to left);
  ``&& || ? :`` (left to right); ``$``;
* ``'liberal name'``, ``root:folder:wave`` paths, ``$"name"``,
  ``"text"`` with Igor escapes, ``U+2022``, ``0xFF``, ``{1,2,3}`` lists.

Extensions beyond Igor: ``#`` also starts a comment, ``**`` is a power and
``.name`` reads a Python attribute (``w1.xr``, ``np.mean(w1)``).

This module has no numpy or Qt dependency; :mod:`pyathina.igor_runtime`
executes the parsed statements.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


class IgorSyntaxError(Exception):
    """A command line that Igor would reject."""

    def __init__(self, message: str, position: int | None = None) -> None:
        super().__init__(message)
        self.position = position


# ----------------------------------------------------------------- tokens


@dataclass
class Token:
    kind: str  # name qname number string op end
    text: str
    value: Any
    start: int
    end: int
    space_before: bool = False

    def is_op(self, *texts: str) -> bool:
        return self.kind == "op" and self.text in texts

    def is_word(self, *words: str) -> bool:
        return self.kind == "name" and self.text.casefold() in words


_TOKEN = re.compile(
    r"""
    (?P<space>[ \t\r\f\n]+)
    |(?P<instance>(?<=[A-Za-z0-9_'")])\#(?=\d))
    |(?P<comment>//.*|\#.*)
    |(?P<string>"(?:\\.|[^"\\\n])*"?)
    |(?P<qname>'[^'\n]*'?)
    |(?P<unicode>U\+[0-9A-Fa-f]{4}(?![0-9A-Za-z_]))
    |(?P<number>0[xX][0-9A-Fa-f]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
    |(?P<name>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<op>:=|\+=|-=|\*=|/=|==|!=|<=|>=|<<|>>|&&|\|\||%\^|%&|%\||%~|\*\*
        |[-+*/^!~&|<>=?:;,()\[\]{}$.%@\\])
    |(?P<other>.)
    """,
    re.VERBOSE,
)

_COMPLETE_STRING = re.compile(r'"(?:\\.|[^"\\\n])*"')
_ESCAPES = {"t": "\t", "r": "\r", "n": "\n", "'": "'", '"': '"', "\\": "\\"}


def _unescape(body: str) -> str:
    """Igor string escapes: \\t \\r \\n \\' \\" \\\\ \\ddd \\xdd \\udddd \\Udddddddd."""
    out: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char != "\\" or index + 1 >= len(body):
            out.append(char)
            index += 1
            continue
        nxt = body[index + 1]
        if nxt in _ESCAPES:
            out.append(_ESCAPES[nxt])
            index += 2
        elif nxt in "01234567" and re.match(r"[0-7]{3}", body[index + 1 : index + 4]):
            out.append(chr(int(body[index + 1 : index + 4], 8)))
            index += 4
        elif nxt == "x" and re.match(r"[0-9A-Fa-f]{2}", body[index + 2 : index + 4]):
            out.append(chr(int(body[index + 2 : index + 4], 16)))
            index += 4
        elif nxt == "u" and re.match(r"[0-9A-Fa-f]{4}", body[index + 2 : index + 6]):
            out.append(chr(int(body[index + 2 : index + 6], 16)))
            index += 6
        elif nxt == "U" and re.match(r"[0-9A-Fa-f]{8}", body[index + 2 : index + 10]):
            out.append(chr(int(body[index + 2 : index + 10], 16)))
            index += 10
        else:
            out.append(char + nxt)
            index += 2
    return "".join(out)


def tokenize(text: str) -> list[Token]:
    """Split a command line into tokens (comments dropped)."""
    tokens: list[Token] = []
    space = False
    for match in _TOKEN.finditer(text):
        kind = match.lastgroup
        raw = match.group()
        start, end = match.span()
        if kind == "space":
            space = True
            continue
        if kind == "instance":
            # ModifyImage w#0, ModifyGraph cmplxMode(w#1): Igor's instance
            # numbers. Everywhere else # starts a comment.
            if tokens[-1].kind == "number" or not any(
                token.is_word("modifyimage", "modifygraph") for token in tokens
            ):
                break
            kind = "op"
        if kind == "comment":
            break
        if kind == "other":
            raise IgorSyntaxError(f"unexpected character {raw!r}", start)
        value: Any = raw
        if kind == "string":
            if not _COMPLETE_STRING.fullmatch(raw):
                raise IgorSyntaxError("missing closing double quote", start)
            value = _unescape(raw[1:-1])
        elif kind == "qname":
            if len(raw) < 2 or not raw.endswith("'"):
                raise IgorSyntaxError("missing closing single quote", start)
            value = raw[1:-1]
        elif kind == "unicode":
            kind = "string"
            value = chr(int(raw[2:], 16))
        elif kind == "number":
            value = float(int(raw, 16)) if raw[:2].lower() == "0x" else float(raw)
        tokens.append(Token(kind, raw, value, start, end, space))
        space = False
    tokens.append(Token("end", "", None, len(text), len(text), space))
    return tokens


# ------------------------------------------------------------------- AST


@dataclass
class Node:
    pos: int = field(default=0, kw_only=True)


@dataclass
class Num(Node):
    value: float


@dataclass
class Str(Node):
    value: str


@dataclass
class Ref(Node):
    """A name, optionally with a data folder path: ``w``, ``'a b'``,
    ``root:sub:w`` (``folder="root:sub:"``). ``literal`` is a quoted name
    with ``:`` in it as typed (``'file.h5:/entry/data'``): athina names may
    hold ``:``, so it names that object when one is called so, and is read
    as ``folder`` + ``name`` only otherwise."""

    name: str
    quoted: bool = False
    folder: str = ""
    literal: str = ""


@dataclass
class Dollar(Node):
    """``$strExpr``: the object whose name (or path) is the string."""

    expr: Node


@dataclass
class Group(Node):
    """A parenthesized expression."""

    expr: Node


@dataclass
class ListLit(Node):
    """``{1, 2, 3}`` or ``{{1,2},{3,4}}``."""

    items: list


@dataclass
class Unary(Node):
    op: str
    operand: Node


@dataclass
class Binary(Node):
    op: str
    left: Node
    right: Node


@dataclass
class Ternary(Node):
    cond: Node
    first: Node
    second: Node


STAR = "*"  # "to the end" in a subrange


@dataclass
class Span:
    """One dimension of an index: a point, or ``start,end;step``."""

    start: Any = None  # Node, None (omitted) or STAR
    end: Any = None
    step: Any = None
    is_range: bool = False
    empty: bool = False  # []


@dataclass
class Index(Node):
    """``base[...]`` (point numbers) or ``base(...)`` (scaled values or a
    function call), and ``base.name``."""

    base: Node
    kind: str  # "[" "(" "."
    spans: list = field(default_factory=list)  # list[Span] for [ and (
    attr: str = ""


@dataclass
class Statement:
    text: str
    pos: int = 0


@dataclass
class Assign(Statement):
    target: Node = None
    op: str = "="
    value: Node = None


@dataclass
class Operation(Statement):
    name: str = ""
    tokens: list = field(default_factory=list)


@dataclass
class ExprStatement(Statement):
    expr: Node = None


ASSIGN_OPS = ("=", "+=", "-=", "*=", "/=", ":=")
COMPARE_OPS = ("==", "!=", ">", "<", ">=", "<=", "&", "|", "%^", "%&", "%|")


# ----------------------------------------------------------------- parser


class Parser:
    """Recursive-descent parser over a token list."""

    def __init__(self, tokens: list[Token], source: str = "") -> None:
        self.tokens = tokens
        self.index = 0
        self.source = source

    # -- cursor -------------------------------------------------------------
    @property
    def tok(self) -> Token:
        return self.tokens[self.index]

    def peek(self, offset: int = 1) -> Token:
        position = min(self.index + offset, len(self.tokens) - 1)
        return self.tokens[position]

    def advance(self) -> Token:
        token = self.tokens[self.index]
        if token.kind != "end":
            self.index += 1
        return token

    def at_end(self) -> bool:
        return self.tok.kind == "end"

    def accept(self, *ops: str) -> Token | None:
        if self.tok.is_op(*ops):
            return self.advance()
        return None

    def expect(self, op: str, what: str | None = None) -> Token:
        if not self.tok.is_op(op):
            raise self.error(f"expected {what or repr(op)}")
        return self.advance()

    def error(self, message: str, token: Token | None = None) -> IgorSyntaxError:
        token = token or self.tok
        found = token.text or "end of line"
        return IgorSyntaxError(f"{message} (found {found!r})", token.start)

    # -- expressions ----------------------------------------------------------
    def expression(self) -> Node:
        """Lowest level: ``&&``, ``||`` and ``? :``, left to right."""
        left = self.comparison()
        while True:
            token = self.tok
            if token.is_op("&&", "||"):
                self.advance()
                left = Binary(token.text, left, self.comparison(), pos=token.start)
            elif token.is_op("?"):
                self.advance()
                first = self.expression()
                if not self.tok.is_op(":"):
                    raise self.error("expected ':' of the ? : operator")
                self.advance()
                second = self.comparison()
                left = Ternary(left, first, second, pos=token.start)
            else:
                return left

    def comparison(self) -> Node:
        """Comparisons and ``& | %^`` associate right to left."""
        left = self.additive()
        token = self.tok
        if token.is_op(*COMPARE_OPS):
            self.advance()
            return Binary(token.text, left, self.comparison(), pos=token.start)
        return left

    def additive(self) -> Node:
        left = self.multiplicative()
        while self.tok.is_op("+", "-"):
            token = self.advance()
            left = Binary(token.text, left, self.multiplicative(), pos=token.start)
        return left

    def multiplicative(self) -> Node:
        left = self.unary()
        while self.tok.is_op("*", "/"):
            token = self.advance()
            left = Binary(token.text, left, self.unary(), pos=token.start)
        return left

    def unary(self) -> Node:
        token = self.tok
        if token.is_op("-", "+", "!", "~", "%~"):
            self.advance()
            return Unary(token.text, self.unary(), pos=token.start)
        return self.power()

    def power(self) -> Node:
        """``^ << >>`` bind tightest and associate left to right."""
        left = self.postfix()
        while self.tok.is_op("^", "**", "<<", ">>"):
            token = self.advance()
            op = "^" if token.text == "**" else token.text
            left = Binary(op, left, self.power_operand(), pos=token.start)
        return left

    def power_operand(self) -> Node:
        token = self.tok
        if token.is_op("-", "+", "!", "~"):
            self.advance()
            return Unary(token.text, self.power_operand(), pos=token.start)
        return self.postfix()

    def postfix(self, node: Node | None = None) -> Node:
        node = self.primary() if node is None else node
        while True:
            token = self.tok
            if token.is_op("["):
                self.advance()
                node = Index(node, "[", self.spans("]"), pos=token.start)
            elif token.is_op("(") and _callable(node):
                self.advance()
                node = Index(node, "(", self.spans(")"), pos=token.start)
            elif token.is_op(".") and not token.space_before and self.peek().kind == "name":
                self.advance()
                name = self.advance()
                node = Index(node, ".", attr=name.text, pos=token.start)
            else:
                return node

    def spans(self, closer: str) -> list[Span]:
        """Contents of ``[...]`` (one dimension) or ``(...)`` (arguments,
        or a scaled range)."""
        if self.accept(closer):
            return [Span(empty=True)]
        items: list[Span] = []
        while True:
            span = Span(start=self.span_part())
            if self.accept(","):
                if closer == "]" or self._range_follows(closer):
                    span.is_range = True
                    span.end = self.span_part()
                    if self.accept(";"):
                        span.step = self.span_part()
                    items.append(span)
                    if closer == "]":
                        self.expect("]", "']'")
                        return items
                    if self.accept(closer):
                        return items
                    self.expect(",", "',' or ')'")
                    continue
                items.append(span)
                continue
            if self.accept(";"):
                span.step = self.span_part()
            items.append(span)
            self.expect(closer, repr(closer))
            return items

    def _range_follows(self, closer: str) -> bool:
        """In ``(a,b;c)`` the ``;`` marks a range; ``(a,b)`` stays two
        arguments until the runtime decides."""
        depth = 0
        for token in self.tokens[self.index :]:
            if token.kind == "end":
                return False
            if token.is_op("(", "[", "{"):
                depth += 1
            elif token.is_op(")", "]", "}"):
                if depth == 0:
                    return False
                depth -= 1
            elif depth == 0 and token.is_op(";"):
                return True
            elif depth == 0 and token.is_op(","):
                return False
        return False

    def span_part(self):
        token = self.tok
        if token.is_op(",", ";", "]", ")"):
            return None
        if token.is_op("*") and self.peek().is_op(",", ";", "]", ")"):
            self.advance()
            return STAR
        return self.expression()

    def primary(self) -> Node:
        token = self.tok
        if token.kind == "number":
            self.advance()
            return Num(token.value, pos=token.start)
        if token.kind == "string":
            self.advance()
            return Str(token.value, pos=token.start)
        if token.kind in ("name", "qname") or (
            token.is_op(":") and self._path_follows(self.index)
        ):
            return self.reference()
        if token.is_op("("):
            self.advance()
            inner = self.expression()
            self.expect(")", "')'")
            return Group(inner, pos=token.start)
        if token.is_op("{"):
            return self.list_literal()
        if token.is_op("$"):
            self.advance()
            return Dollar(self.dollar_operand(), pos=token.start)
        raise self.error("expected a number, name or expression")

    def list_literal(self) -> ListLit:
        start = self.expect("{")
        items: list = []
        if self.accept("}"):
            return ListLit(items, pos=start.start)
        while True:
            items.append(self.list_literal() if self.tok.is_op("{") else self.expression())
            if self.accept("}"):
                return ListLit(items, pos=start.start)
            self.expect(",", "',' or '}'")

    def dollar_operand(self) -> Node:
        """``$`` takes a string expression: ``$"w"``, ``$s``,
        ``$("w" + num2str(i))`` or ``$"w" + num2str(i)``. Brackets after
        it index the wave, not the string."""
        if self.tok.is_op("("):
            start = self.advance()
            inner = self.expression()
            self.expect(")", "')'")
            node: Node = Group(inner, pos=start.start)
        else:
            node = self.dollar_term()
        while self.tok.is_op("+") and self._dollar_term_follows():
            token = self.advance()
            node = Binary("+", node, self.dollar_term(), pos=token.start)
        return node

    def _dollar_term_follows(self) -> bool:
        nxt = self.peek()
        return nxt.kind in ("string", "name", "number") or nxt.is_op("(")

    def dollar_term(self) -> Node:
        token = self.tok
        if token.kind == "string":
            self.advance()
            return Str(token.value, pos=token.start)
        if token.kind == "number":
            self.advance()
            return Num(token.value, pos=token.start)
        if token.kind == "name":
            self.advance()
            node: Node = Ref(token.text, pos=token.start)
            if self.tok.is_op("("):
                paren = self.advance()
                node = Index(node, "(", self.spans(")"), pos=paren.start)
            return node
        if token.is_op("("):
            self.advance()
            inner = self.expression()
            self.expect(")", "')'")
            return Group(inner, pos=token.start)
        raise self.error("expected a string expression after $")

    def _path_follows(self, index: int) -> bool:
        """``:`` opens a relative path when a name or ``:`` touches it."""
        nxt = self.tokens[index + 1] if index + 1 < len(self.tokens) else None
        return nxt is not None and not nxt.space_before and (
            nxt.kind in ("name", "qname") or nxt.is_op(":")
        )

    def reference(self) -> Ref:
        """A name, a liberal name, or a data folder path to an object:
        ``w``, ``'a b'``, ``root:'my data':w``, ``:sub:w``, ``::w``."""
        start = self.tok.start
        folder = ""
        while self.tok.is_op(":") and self._path_follows(self.index):
            folder += ":"
            self.advance()
        while True:
            token = self.tok
            if token.kind not in ("name", "qname"):
                raise self.error("expected a name")
            self.advance()
            colon = self.tok
            # Igor reads "a:b" (no spaces) as a path; the ":" of "? :" needs
            # spaces around it.
            if colon.is_op(":") and not colon.space_before and self._path_follows(self.index):
                folder += _quote_component(token) + ":"
                self.advance()
                while self.tok.is_op(":") and self._path_follows(self.index):
                    folder += ":"
                    self.advance()
                continue
            if token.kind == "qname" and ":" in token.value and not folder:
                # 'root:sub:wave' typed as one quoted name (athina extension),
                # unless an object has that whole name (the runtime decides).
                path, _, leaf = token.value.rstrip(":").rpartition(":")
                return Ref(
                    leaf, quoted=True, folder=path + ":" if path else "",
                    literal=token.value, pos=start,
                )
            return Ref(
                token.value if token.kind == "qname" else token.text,
                quoted=token.kind == "qname",
                folder=folder,
                pos=start,
            )

    # -- names for operations ---------------------------------------------------
    def name_ref(self) -> Node:
        """A (possibly new) object name: ``w``, ``'a b'``, ``root:f:w``,
        ``$str``."""
        token = self.tok
        if token.is_op("$"):
            self.advance()
            return Dollar(self.dollar_operand(), pos=token.start)
        if token.kind in ("name", "qname") or (
            token.is_op(":") and self._path_follows(self.index)
        ):
            return self.reference()
        raise self.error("expected a name")

    def folder_spec(self) -> str | Node:
        """A data folder path as typed (``root:a``, ``:b:``, ``::``,
        ``..``), a string, or ``$str``."""
        if self.tok.is_op("$"):
            token = self.advance()
            return Dollar(self.dollar_operand(), pos=token.start)
        if self.tok.kind == "string":
            return Str(self.advance().value)
        parts: list[str] = []
        while not self.at_end():
            token = self.tok
            if token.is_op(",", ";") or (parts and token.space_before):
                break
            if token.kind == "qname":
                parts.append("'" + token.value + "'")
            elif token.kind in ("name", "number") or token.is_op(":", "."):
                parts.append(token.text)
            else:
                break
            self.advance()
        return "".join(parts)


def _quote_component(token: Token) -> str:
    return "'" + token.value + "'" if token.kind == "qname" else token.text


def _callable(node: Node) -> bool:
    """``(`` after these opens arguments or a scaled index."""
    return isinstance(node, (Ref, Dollar, Index))


# -------------------------------------------------------------- statements


def split_statements(tokens: list[Token]) -> list[list[Token]]:
    """Split on ``;`` outside brackets."""
    parts: list[list[Token]] = []
    current: list[Token] = []
    depth = 0
    for token in tokens:
        if token.kind == "end":
            break
        if token.is_op("(", "[", "{"):
            depth += 1
        elif token.is_op(")", "]", "}"):
            depth = max(0, depth - 1)
        if token.is_op(";") and depth == 0:
            parts.append(current)
            current = []
            continue
        current.append(token)
    parts.append(current)
    return [part for part in parts if part]


def _with_end(tokens: list[Token]) -> list[Token]:
    end = tokens[-1].end if tokens else 0
    return [*tokens, Token("end", "", None, end, end, False)]


def parse_statement(tokens: list[Token], source: str, operations: Iterable[str]) -> Statement:
    first = tokens[0]
    text = source[first.start : tokens[-1].end]
    names = {name.casefold() for name in operations}
    if first.kind == "name" and first.text.casefold() in names:
        nxt = tokens[1] if len(tokens) > 1 else None
        # wave[1] = 5, wave(700) = 5: the points of a dataset with an
        # operation's name. No operation's parameters begin with [.
        if nxt is None or not (
            nxt.is_op("[", *ASSIGN_OPS) or nxt.is_op("(") and _sets_points(tokens, source)
        ):
            return Operation(text, first.start, name=first.text, tokens=_with_end(tokens[1:]))
    parser = Parser(_with_end(tokens), source)
    try:
        target = parser.postfix()
    except IgorSyntaxError:
        target = None
    if target is not None and parser.tok.is_op(*ASSIGN_OPS):
        op = parser.advance().text
        if parser.at_end():
            raise parser.error("expected an expression after " + op)
        value = parser.expression()
        if not parser.at_end():
            raise parser.error("unexpected text after the expression")
        _check_target(target)
        return Assign(text, first.start, target=target, op=op, value=value)
    parser = Parser(_with_end(tokens), source)
    expr = parser.expression()
    if not parser.at_end():
        if parser.tok.is_op(*ASSIGN_OPS):
            raise parser.error("cannot assign to this expression")
        raise parser.error("unexpected text after the expression")
    return ExprStatement(text, first.start, expr=expr)


def _sets_points(tokens: list[Token], source: str) -> bool:
    """Whether the line is ``name(…) = …``."""
    parser = Parser(_with_end(tokens), source)
    try:
        parser.postfix()
    except IgorSyntaxError:
        return False
    return parser.tok.is_op(*ASSIGN_OPS)


def _check_target(target: Node) -> None:
    node = target
    while isinstance(node, Index):
        if node.kind == ".":
            raise IgorSyntaxError("cannot assign to an attribute", node.pos)
        node = node.base
    if not isinstance(node, (Ref, Dollar)):
        raise IgorSyntaxError("expected a wave, variable or string name before '='", node.pos)


def parse_line(source: str, operations: Iterable[str] = ()) -> list[Statement]:
    """Parse one command line into statements."""
    tokens = tokenize(source)
    operations = list(operations)
    return [
        parse_statement(part, source, operations) for part in split_statements(tokens)
    ]


def parse_expression(source: str) -> Node:
    parser = Parser(tokenize(source), source)
    node = parser.expression()
    if not parser.at_end():
        raise parser.error("unexpected text after the expression")
    return node
