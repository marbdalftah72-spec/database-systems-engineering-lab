"""Recursive-descent parser for the SQL dialect.

Grammar (informal)::

    statement   := create_table | create_index | drop_table | insert
                 | select | update | delete
    create_table:= CREATE TABLE [IF NOT EXISTS] name '(' coldef
                   (',' coldef | ',' PRIMARY KEY '(' names ')'
                    | ',' UNIQUE '(' names ')')* ')'
    coldef      := name type ['(' n ')'] [PRIMARY KEY] [NOT NULL]
                   [UNIQUE] [DEFAULT expr]
    create_index:= CREATE [UNIQUE] INDEX [IF NOT EXISTS] name
                   ON name '(' names ')'
    insert      := INSERT INTO name ['(' names ')']
                   VALUES '(' exprs ')' (',' '(' exprs ')')*
    select      := SELECT [DISTINCT] items [FROM tableref join*]
                   [WHERE expr] [GROUP BY exprs] [HAVING expr]
                   [ORDER BY expr [ASC|DESC] (',' ...)*]
                   [LIMIT n [OFFSET m] | LIMIT m ',' n]
    join        := [INNER|LEFT|RIGHT|FULL [OUTER]|CROSS] JOIN tableref
                   [ON expr]
    update      := UPDATE name SET name '=' expr (',' ...)* [WHERE expr]
    delete      := DELETE FROM name [WHERE expr]
    expr        := or_expr
    or_expr     := and_expr (OR and_expr)*
    and_expr    := not_expr (AND not_expr)*
    not_expr    := NOT not_expr | comparison
    comparison  := additive ((=|<>|!=|<|<=|>|>=) additive
                   | IS [NOT] NULL | [NOT] IN '(' exprs ')'
                   | [NOT] BETWEEN additive AND additive
                   | [NOT] LIKE additive)?
    additive    := multiplicative ((+|-) multiplicative)*
    multiplicative := unary ((*|/|%) unary)*
    unary       := (-|+) unary | primary
    primary     := literal | ? | '(' expr ')' | aggregate | func
                   | [name '.'] (name | '*')

Aggregate calls (COUNT/SUM/AVG/MIN/MAX, incl. COUNT(*) and
COUNT(DISTINCT x)) and a small set of scalar functions
(UPPER/LOWER/LENGTH/ABS/COALESCE/ROUND) are recognised in primary.
"""
from __future__ import annotations

from . import ast_nodes as ast
from .tokenizer import Token, TokenType, tokenize

SCALAR_FUNCS = frozenset({"UPPER", "LOWER", "LENGTH", "ABS", "COALESCE", "ROUND"})
_TYPE_NAMES = frozenset({
    "INT", "INTEGER", "BIGINT", "SMALLINT", "REAL", "FLOAT", "DOUBLE",
    "TEXT", "VARCHAR", "CHAR", "BOOLEAN", "BOOL", "DATE", "DATETIME",
    "BLOB", "NUMERIC", "DECIMAL",
})
# Keywords that may still serve as a bare alias / column name.
_SOFT_KEYWORDS = frozenset({"COUNT", "SUM", "AVG", "MIN", "MAX"})


class ParseError(Exception):
    def __init__(self, message: str, token: Token):
        super().__init__(f"{message} (near {token.text!r} at position {token.pos})")
        self.token = token


class Parser:
    def __init__(self, sql: str):
        self.tokens = tokenize(sql)
        self.i = 0
        self.param_count = 0

    # -- token helpers ---------------------------------------------------
    @property
    def cur(self) -> Token:
        return self.tokens[self.i]

    def peek(self, ahead: int = 1) -> Token:
        j = min(self.i + ahead, len(self.tokens) - 1)
        return self.tokens[j]

    def advance(self) -> Token:
        tok = self.cur
        if tok.type is not TokenType.EOF:
            self.i += 1
        return tok

    def error(self, message: str) -> ParseError:
        return ParseError(message, self.cur)

    def accept_kw(self, word: str) -> bool:
        if self.cur.is_keyword(word):
            self.advance()
            return True
        return False

    def expect_kw(self, word: str) -> None:
        if not self.accept_kw(word):
            raise self.error(f"expected {word}")

    def accept(self, ttype: TokenType) -> bool:
        if self.cur.type is ttype:
            self.advance()
            return True
        return False

    def expect(self, ttype: TokenType, what: str) -> Token:
        if self.cur.type is not ttype:
            raise self.error(f"expected {what}")
        return self.advance()

    def accept_op(self, op: str) -> bool:
        if self.cur.type is TokenType.OP and self.cur.value == op:
            self.advance()
            return True
        return False

    # -- names -------------------------------------------------------------
    def parse_name(self, what: str = "identifier") -> str:
        tok = self.cur
        if tok.type in (TokenType.IDENT, TokenType.QIDENT):
            self.advance()
            return str(tok.value)
        if tok.type is TokenType.KEYWORD and tok.value in _SOFT_KEYWORDS:
            self.advance()
            return str(tok.value).lower()
        raise self.error(f"expected {what}")

    def parse_optional_alias(self) -> str | None:
        if self.accept_kw("AS"):
            return self.parse_name("alias")
        tok = self.cur
        if tok.type in (TokenType.IDENT, TokenType.QIDENT):
            self.advance()
            return str(tok.value)
        return None

    # -- entry points ------------------------------------------------------
    def parse_statement(self) -> ast.Statement:
        tok = self.cur
        if tok.is_keyword("CREATE"):
            stmt = self.parse_create()
        elif tok.is_keyword("INSERT"):
            stmt = self.parse_insert()
        elif tok.is_keyword("SELECT"):
            stmt = self.parse_select()
        elif tok.is_keyword("UPDATE"):
            stmt = self.parse_update()
        elif tok.is_keyword("DELETE"):
            stmt = self.parse_delete()
        elif tok.is_keyword("DROP"):
            stmt = self.parse_drop()
        else:
            raise self.error("expected a statement keyword "
                             "(CREATE/INSERT/SELECT/UPDATE/DELETE/DROP)")
        self.accept(TokenType.SEMI)
        return stmt

    def parse_all(self) -> list:
        stmts = []
        while self.cur.type is not TokenType.EOF:
            if self.accept(TokenType.SEMI):
                continue
            stmts.append(self.parse_statement())
        return stmts

    def expect_eof(self) -> None:
        if self.cur.type is not TokenType.EOF:
            raise self.error("unexpected trailing input")

    # -- CREATE / DROP -------------------------------------------------------
    def parse_create(self) -> ast.Statement:
        self.expect_kw("CREATE")
        unique = self.accept_kw("UNIQUE")
        if self.accept_kw("TABLE"):
            if unique:
                raise self.error("UNIQUE TABLE is not valid")
            return self.parse_create_table()
        if self.accept_kw("INDEX"):
            return self.parse_create_index(unique)
        raise self.error("expected TABLE or INDEX after CREATE")

    def _if_not_exists(self) -> bool:
        if self.accept_kw("IF"):
            self.expect_kw("NOT")
            self.expect_kw("EXISTS")
            return True
        return False

    def parse_create_table(self) -> ast.CreateTable:
        if_not_exists = self._if_not_exists()
        name = self.parse_name("table name")
        self.expect(TokenType.LPAREN, "'('")
        columns: list[ast.ColumnDef] = []
        composite_pk: list[str] = []
        while True:
            if self.accept_kw("PRIMARY"):
                self.expect_kw("KEY")
                composite_pk = self.parse_name_list_paren()
            elif self.accept_kw("UNIQUE"):
                # table-level UNIQUE(...) -> mark those columns unique
                for col_name in self.parse_name_list_paren():
                    for col in columns:
                        if col.name.lower() == col_name.lower():
                            col.unique = True
            else:
                columns.append(self.parse_column_def())
            if not self.accept(TokenType.COMMA):
                break
        self.expect(TokenType.RPAREN, "')'")
        if not columns:
            raise self.error("CREATE TABLE needs at least one column")
        seen = set()
        for col in columns:
            key = col.name.lower()
            if key in seen:
                raise self.error(f"duplicate column {col.name!r}")
            seen.add(key)
        return ast.CreateTable(name, columns, if_not_exists, composite_pk)

    def parse_name_list_paren(self) -> list:
        self.expect(TokenType.LPAREN, "'('")
        names = [self.parse_name()]
        while self.accept(TokenType.COMMA):
            names.append(self.parse_name())
        self.expect(TokenType.RPAREN, "')'")
        return names

    def parse_column_def(self) -> ast.ColumnDef:
        name = self.parse_name("column name")
        type_name = "TEXT"
        tok = self.cur
        if tok.type is TokenType.IDENT and str(tok.value).upper() in _TYPE_NAMES:
            type_name = str(tok.value).upper()
            self.advance()
            if self.accept(TokenType.LPAREN):  # VARCHAR(50) etc.
                self.expect(TokenType.NUMBER, "type length")
                self.expect(TokenType.RPAREN, "')'")
        col = ast.ColumnDef(name=name, type_name=type_name)
        while True:
            if self.accept_kw("PRIMARY"):
                self.expect_kw("KEY")
                col.primary_key = True
                col.not_null = True
            elif self.accept_kw("NOT"):
                self.expect_kw("NULL")
                col.not_null = True
            elif self.accept_kw("UNIQUE"):
                col.unique = True
            elif self.accept_kw("DEFAULT"):
                col.default = self.parse_unary()
            elif self.accept_kw("NULL"):
                pass  # explicit nullable
            else:
                break
        return col

    def parse_create_index(self, unique: bool) -> ast.CreateIndex:
        if_not_exists = self._if_not_exists()
        name = self.parse_name("index name")
        self.expect_kw("ON")
        table = self.parse_name("table name")
        columns = self.parse_name_list_paren()
        return ast.CreateIndex(name, table, columns, unique, if_not_exists)

    def parse_drop(self) -> ast.DropTable:
        self.expect_kw("DROP")
        self.expect_kw("TABLE")
        if_exists = False
        if self.accept_kw("IF"):
            self.expect_kw("EXISTS")
            if_exists = True
        return ast.DropTable(self.parse_name("table name"), if_exists)

    # -- INSERT --------------------------------------------------------------
    def parse_insert(self) -> ast.Insert:
        self.expect_kw("INSERT")
        self.expect_kw("INTO")
        table = self.parse_name("table name")
        columns = None
        if self.cur.type is TokenType.LPAREN:
            columns = self.parse_name_list_paren()
        self.expect_kw("VALUES")
        rows = []
        while True:
            self.expect(TokenType.LPAREN, "'('")
            row = [self.parse_expr()]
            while self.accept(TokenType.COMMA):
                row.append(self.parse_expr())
            self.expect(TokenType.RPAREN, "')'")
            rows.append(row)
            if not self.accept(TokenType.COMMA):
                break
        return ast.Insert(table, columns, rows)

    # -- SELECT ----------------------------------------------------------------
    def parse_table_ref(self) -> ast.TableRef:
        name = self.parse_name("table name")
        alias = self.parse_optional_alias()
        return ast.TableRef(name, alias)

    def parse_select(self) -> ast.Select:
        self.expect_kw("SELECT")
        distinct = self.accept_kw("DISTINCT")
        items = [self.parse_select_item()]
        while self.accept(TokenType.COMMA):
            items.append(self.parse_select_item())
        stmt = ast.Select(items=items, distinct=distinct)
        if self.accept_kw("FROM"):
            stmt.from_table = self.parse_table_ref()
            while True:
                join = self.try_parse_join()
                if join is None:
                    break
                stmt.joins.append(join)
        if self.accept_kw("WHERE"):
            stmt.where = self.parse_expr()
        if self.accept_kw("GROUP"):
            self.expect_kw("BY")
            stmt.group_by = self.parse_expr_list()
        if self.accept_kw("HAVING"):
            stmt.having = self.parse_expr()
        if self.accept_kw("ORDER"):
            self.expect_kw("BY")
            while True:
                expr = self.parse_expr()
                descending = False
                if self.accept_kw("DESC"):
                    descending = True
                else:
                    self.accept_kw("ASC")
                stmt.order_by.append(ast.OrderByItem(expr, descending))
                if not self.accept(TokenType.COMMA):
                    break
        if self.accept_kw("LIMIT"):
            first = self.parse_limit_value()
            if self.accept(TokenType.COMMA):      # LIMIT offset, count
                stmt.offset = first
                stmt.limit = self.parse_limit_value()
            else:
                stmt.limit = first
                if self.accept_kw("OFFSET"):
                    stmt.offset = self.parse_limit_value()
        elif self.accept_kw("OFFSET"):
            stmt.offset = self.parse_limit_value()
        return stmt

    def parse_limit_value(self) -> int:
        tok = self.cur
        if tok.type is TokenType.NUMBER and isinstance(tok.value, int) and tok.value >= 0:
            self.advance()
            return int(tok.value)
        raise self.error("LIMIT/OFFSET needs a non-negative integer")

    def parse_select_item(self) -> ast.SelectItem:
        if self.cur.type is TokenType.STAR:
            self.advance()
            return ast.SelectItem(ast.Star())
        # t.* lookahead
        if (self.cur.type in (TokenType.IDENT, TokenType.QIDENT)
                and self.peek().type is TokenType.DOT
                and self.peek(2).type is TokenType.STAR):
            table = str(self.advance().value)
            self.advance()  # dot
            self.advance()  # star
            return ast.SelectItem(ast.Star(table))
        expr = self.parse_expr()
        alias = self.parse_optional_alias()
        return ast.SelectItem(expr, alias)

    def try_parse_join(self) -> ast.JoinClause | None:
        kind = None
        if self.accept_kw("INNER"):
            kind = "INNER"
        elif self.accept_kw("LEFT"):
            self.accept_kw("OUTER")
            kind = "LEFT"
        elif self.accept_kw("RIGHT"):
            self.accept_kw("OUTER")
            kind = "RIGHT"
        elif self.accept_kw("FULL"):
            self.accept_kw("OUTER")
            kind = "FULL"
        elif self.accept_kw("CROSS"):
            kind = "CROSS"
        if kind is None and not self.cur.is_keyword("JOIN"):
            return None
        self.expect_kw("JOIN")
        table = self.parse_table_ref()
        on = None
        if kind != "CROSS" and self.accept_kw("ON"):
            on = self.parse_expr()
        if kind is None:
            kind = "INNER"
        if kind != "CROSS" and on is None:
            raise self.error(f"{kind} JOIN needs an ON condition")
        return ast.JoinClause(kind, table, on)

    # -- UPDATE / DELETE -------------------------------------------------------
    def parse_update(self) -> ast.Update:
        self.expect_kw("UPDATE")
        table = self.parse_name("table name")
        self.expect_kw("SET")
        assignments = []
        while True:
            col = self.parse_name("column name")
            if not self.accept_op("="):
                raise self.error("expected '=' in SET assignment")
            assignments.append((col, self.parse_expr()))
            if not self.accept(TokenType.COMMA):
                break
        where = self.parse_expr() if self.accept_kw("WHERE") else None
        return ast.Update(table, assignments, where)

    def parse_delete(self) -> ast.Delete:
        self.expect_kw("DELETE")
        self.expect_kw("FROM")
        table = self.parse_name("table name")
        where = self.parse_expr() if self.accept_kw("WHERE") else None
        return ast.Delete(table, where)

    # -- expressions -------------------------------------------------------------
    def parse_expr_list(self) -> list:
        exprs = [self.parse_expr()]
        while self.accept(TokenType.COMMA):
            exprs.append(self.parse_expr())
        return exprs

    def parse_expr(self) -> ast.Expr:
        return self.parse_or()

    def parse_or(self) -> ast.Expr:
        left = self.parse_and()
        while self.accept_kw("OR"):
            left = ast.BinaryOp("OR", left, self.parse_and())
        return left

    def parse_and(self) -> ast.Expr:
        left = self.parse_not()
        while self.accept_kw("AND"):
            left = ast.BinaryOp("AND", left, self.parse_not())
        return left

    def parse_not(self) -> ast.Expr:
        if self.accept_kw("NOT"):
            return ast.UnaryOp("NOT", self.parse_not())
        return self.parse_comparison()

    def parse_comparison(self) -> ast.Expr:
        left = self.parse_additive()
        if self.accept_kw("IS"):
            negated = self.accept_kw("NOT")
            self.expect_kw("NULL")
            return ast.IsNull(left, negated)
        negated = False
        if self.cur.is_keyword("NOT") and (
                self.peek().is_keyword("IN") or self.peek().is_keyword("BETWEEN")
                or self.peek().is_keyword("LIKE")):
            self.advance()
            negated = True
        if self.accept_kw("IN"):
            self.expect(TokenType.LPAREN, "'('")
            items = self.parse_expr_list()
            self.expect(TokenType.RPAREN, "')'")
            return ast.InList(left, items, negated)
        if self.accept_kw("BETWEEN"):
            low = self.parse_additive()
            self.expect_kw("AND")
            high = self.parse_additive()
            return ast.Between(left, low, high, negated)
        if self.accept_kw("LIKE"):
            return ast.Like(left, self.parse_additive(), negated)
        if negated:
            raise self.error("expected IN, BETWEEN or LIKE after NOT")
        tok = self.cur
        if tok.type is TokenType.OP and tok.value in ("=", "<>", "!=", "<", "<=", ">", ">="):
            self.advance()
            op = "<>" if tok.value == "!=" else str(tok.value)
            return ast.BinaryOp(op, left, self.parse_additive())
        return left

    def parse_additive(self) -> ast.Expr:
        left = self.parse_multiplicative()
        while self.cur.type is TokenType.OP and self.cur.value in ("+", "-"):
            op = str(self.advance().value)
            left = ast.BinaryOp(op, left, self.parse_multiplicative())
        return left

    def parse_multiplicative(self) -> ast.Expr:
        left = self.parse_unary()
        while True:
            if self.cur.type is TokenType.STAR:
                self.advance()
                left = ast.BinaryOp("*", left, self.parse_unary())
            elif self.cur.type is TokenType.OP and self.cur.value in ("/", "%"):
                op = str(self.advance().value)
                left = ast.BinaryOp(op, left, self.parse_unary())
            else:
                return left

    def parse_unary(self) -> ast.Expr:
        if self.accept_op("-"):
            return ast.UnaryOp("-", self.parse_unary())
        if self.accept_op("+"):
            return self.parse_unary()
        return self.parse_primary()

    def parse_primary(self) -> ast.Expr:
        tok = self.cur
        if tok.type is TokenType.NUMBER:
            self.advance()
            return ast.Literal(tok.value)
        if tok.type is TokenType.STRING:
            self.advance()
            return ast.Literal(tok.value)
        if tok.type is TokenType.PARAM:
            self.advance()
            idx = self.param_count
            self.param_count += 1
            return ast.Param(idx)
        if tok.is_keyword("NULL"):
            self.advance()
            return ast.Literal(None)
        if tok.is_keyword("TRUE"):
            self.advance()
            return ast.Literal(True)
        if tok.is_keyword("FALSE"):
            self.advance()
            return ast.Literal(False)
        if tok.type is TokenType.LPAREN:
            self.advance()
            expr = self.parse_expr()
            self.expect(TokenType.RPAREN, "')'")
            return expr
        # aggregate call: COUNT(...) etc. (keywords)
        if tok.type is TokenType.KEYWORD and tok.value in ast.AGGREGATE_FUNCS:
            func = str(tok.value)
            self.advance()
            self.expect(TokenType.LPAREN, "'(' after aggregate name")
            if self.cur.type is TokenType.STAR:
                if func != "COUNT":
                    raise self.error(f"{func}(*) is not valid")
                self.advance()
                self.expect(TokenType.RPAREN, "')'")
                return ast.Aggregate(func, None)
            distinct = self.accept_kw("DISTINCT")
            arg = self.parse_expr()
            self.expect(TokenType.RPAREN, "')'")
            return ast.Aggregate(func, arg, distinct)
        if tok.type in (TokenType.IDENT, TokenType.QIDENT):
            name = str(tok.value)
            nxt = self.peek()
            if nxt.type is TokenType.LPAREN:  # scalar function call
                upper = name.upper()
                if upper not in SCALAR_FUNCS:
                    raise self.error(f"unknown function {name!r}")
                self.advance()
                self.advance()
                args = []
                if self.cur.type is not TokenType.RPAREN:
                    args = self.parse_expr_list()
                self.expect(TokenType.RPAREN, "')'")
                return ast.ScalarFunc(upper, args)
            self.advance()
            if self.accept(TokenType.DOT):
                if self.cur.type is TokenType.STAR:
                    self.advance()
                    return ast.Star(name)
                col = self.parse_name("column name")
                return ast.ColumnRef(col, name)
            return ast.ColumnRef(name)
        raise self.error("expected an expression")


def parse(sql: str) -> ast.Statement:
    """Parse exactly one statement (trailing semicolon allowed)."""
    parser = Parser(sql)
    stmt = parser.parse_statement()
    parser.expect_eof()
    return stmt


def parse_many(sql: str) -> list:
    """Parse a script of semicolon-separated statements."""
    return Parser(sql).parse_all()
