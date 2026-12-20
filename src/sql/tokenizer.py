"""SQL tokenizer (pure stdlib).

Produces a flat list of :class:`Token` objects for the recursive-descent
parser in :mod:`src.sql.parser`.  Keywords are recognised
case-insensitively; identifiers keep their original spelling.
Supports ``--`` line comments, ``/* ... */`` block comments,
single-quoted strings (``''`` escapes a quote), double-quoted and
back-quoted identifiers, integer / float literals, ``?`` placeholders
and the usual comparison / arithmetic operators.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class TokenType(Enum):
    IDENT = auto()      # bare identifier
    QIDENT = auto()     # "quoted" or `quoted` identifier
    KEYWORD = auto()
    NUMBER = auto()     # int or float literal (value already converted)
    STRING = auto()     # 'string' literal (value already unescaped)
    OP = auto()         # = < > <= >= <> != + - * / %
    LPAREN = auto()
    RPAREN = auto()
    COMMA = auto()
    SEMI = auto()
    DOT = auto()
    STAR = auto()       # * when not multiplication context-free: kept as OP? see below
    PARAM = auto()      # ?
    EOF = auto()


KEYWORDS = frozenset({
    "CREATE", "TABLE", "INDEX", "UNIQUE", "PRIMARY", "KEY", "NOT", "NULL",
    "DEFAULT", "IF", "EXISTS", "INSERT", "INTO", "VALUES", "SELECT",
    "FROM", "WHERE", "ORDER", "BY", "ASC", "DESC", "LIMIT", "OFFSET",
    "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER", "CROSS", "ON",
    "GROUP", "HAVING", "UPDATE", "SET", "DELETE", "DROP", "AS",
    "AND", "OR", "IN", "IS", "BETWEEN", "LIKE", "DISTINCT", "TRUE",
    "FALSE", "COUNT", "SUM", "AVG", "MIN", "MAX",
})


@dataclass(frozen=True)
class Token:
    type: TokenType
    text: str            # raw source text
    value: object        # converted value (number / string / upper keyword)
    pos: int             # 0-based offset in source

    def is_keyword(self, word: str) -> bool:
        return self.type is TokenType.KEYWORD and self.value == word

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Token({self.type.name}, {self.text!r}, @{self.pos})"


class TokenizeError(Exception):
    """Raised for unterminated strings/comments or illegal characters."""

    def __init__(self, message: str, pos: int):
        super().__init__(f"{message} (at position {pos})")
        self.pos = pos


_TWO_CHAR_OPS = ("<=", ">=", "<>", "!=")
_ONE_CHAR_OPS = set("=<>+-/%")
_PUNCT = {
    "(": TokenType.LPAREN,
    ")": TokenType.RPAREN,
    ",": TokenType.COMMA,
    ";": TokenType.SEMI,
    ".": TokenType.DOT,
    "?": TokenType.PARAM,
}


def tokenize(sql: str) -> list[Token]:
    """Tokenize *sql*; the returned list always ends with an EOF token."""
    if not isinstance(sql, str):
        raise TypeError("sql must be a string")
    tokens: list[Token] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        start = i
        # -- whitespace -------------------------------------------------
        if ch.isspace():
            i += 1
            continue
        # -- comments ---------------------------------------------------
        if sql.startswith("--", i):
            nl = sql.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            if end == -1:
                raise TokenizeError("unterminated block comment", start)
            i = end + 2
            continue
        # -- string literal ---------------------------------------------
        if ch == "'":
            i += 1
            buf: list[str] = []
            while True:
                if i >= n:
                    raise TokenizeError("unterminated string literal", start)
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        buf.append("'")
                        i += 2
                        continue
                    i += 1
                    break
                buf.append(sql[i])
                i += 1
            value = "".join(buf)
            tokens.append(Token(TokenType.STRING, sql[start:i], value, start))
            continue
        # -- quoted identifier ------------------------------------------
        if ch in ('"', "`"):
            end = sql.find(ch, i + 1)
            if end == -1:
                raise TokenizeError("unterminated quoted identifier", start)
            name = sql[i + 1:end]
            if not name:
                raise TokenizeError("empty quoted identifier", start)
            tokens.append(Token(TokenType.QIDENT, sql[start:end + 1], name, start))
            i = end + 1
            continue
        # -- number ------------------------------------------------------
        if ch.isdigit() or (ch == "." and i + 1 < n and sql[i + 1].isdigit()):
            seen_dot = False
            seen_exp = False
            while i < n:
                c = sql[i]
                if c.isdigit():
                    i += 1
                elif c == "." and not seen_dot and not seen_exp:
                    # stop before ".." or a trailing dot that is a qualifier
                    if i + 1 < n and sql[i + 1].isdigit():
                        seen_dot = True
                        i += 1
                    else:
                        break
                elif c in "eE" and not seen_exp and i + 1 < n and (
                        sql[i + 1].isdigit() or sql[i + 1] in "+-"):
                    seen_exp = True
                    i += 2
                else:
                    break
            text = sql[start:i]
            value: object = float(text) if (seen_dot or seen_exp) else int(text)
            tokens.append(Token(TokenType.NUMBER, text, value, start))
            continue
        # -- identifier / keyword ---------------------------------------
        if ch.isalpha() or ch == "_":
            while i < n and (sql[i].isalnum() or sql[i] == "_"):
                i += 1
            text = sql[start:i]
            upper = text.upper()
            if upper in KEYWORDS:
                tokens.append(Token(TokenType.KEYWORD, text, upper, start))
            else:
                tokens.append(Token(TokenType.IDENT, text, text, start))
            continue
        # -- operators / punctuation ------------------------------------
        two = sql[i:i + 2]
        if two in _TWO_CHAR_OPS:
            tokens.append(Token(TokenType.OP, two, two, start))
            i += 2
            continue
        if ch == "*":
            tokens.append(Token(TokenType.STAR, ch, ch, start))
            i += 1
            continue
        if ch in _ONE_CHAR_OPS:
            tokens.append(Token(TokenType.OP, ch, ch, start))
            i += 1
            continue
        if ch in _PUNCT:
            tokens.append(Token(_PUNCT[ch], ch, ch, start))
            i += 1
            continue
        raise TokenizeError(f"illegal character {ch!r}", start)
    tokens.append(Token(TokenType.EOF, "", None, n))
    return tokens
