"""Per-request PyMySQL connection to the DEPLOYMENT database (parameterised queries only)."""
from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal

import pymysql
import pymysql.cursors
from flask import current_app, g

from ml.config import settings


def get_db():
    if "db" not in g:
        g.db = pymysql.connect(
            host=settings.host, port=settings.port,
            user=current_app.config["DB_USER"], password=current_app.config["DB_PASSWORD"],
            database=current_app.config["DEPLOY_DB"], charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor, autocommit=False)
    return g.db


def close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        try:
            db.rollback()       # anything not explicitly committed is discarded
        finally:
            db.close()


def init_app(app):
    app.teardown_appcontext(close_db)


def _clean(row):
    if row is None:
        return None
    return {k: (float(v) if isinstance(v, Decimal) else v) for k, v in row.items()}


def query(sql: str, params=None, one: bool = False):
    with get_db().cursor() as cur:
        cur.execute(sql, params)
        if one:
            return _clean(cur.fetchone())
        return [_clean(r) for r in cur.fetchall()]


def execute(sql: str, params=None) -> int:
    with get_db().cursor() as cur:
        cur.execute(sql, params)
        return cur.lastrowid or cur.rowcount


@contextmanager
def transaction():
    """All statements inside run as ONE database transaction (commit or full rollback)."""
    db = get_db()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise


def paginate(sql: str, params: tuple, page: int, size: int):
    total = query(f"SELECT COUNT(*) AS n FROM ({sql}) AS t", params, one=True)["n"]
    page = max(1, page)
    rows = query(f"{sql} LIMIT %s OFFSET %s", (*params, size, (page - 1) * size))
    return rows, {"page": page, "pages": max(1, -(-total // size)), "total": total}
