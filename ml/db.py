"""MySQL helpers shared by the notebook, the training script and the web application."""
from contextlib import contextmanager

import pandas as pd
import pymysql
import pymysql.cursors

from .config import settings


def connect(database: str | None = None, dict_cursor: bool = False, autocommit: bool = False):
    """Open a PyMySQL connection to localhost using credentials from .env."""
    return pymysql.connect(
        host=settings.host,
        port=settings.port,
        user=settings.user,
        password=settings.password,
        database=database,
        charset="utf8mb4",
        autocommit=autocommit,
        cursorclass=pymysql.cursors.DictCursor if dict_cursor else pymysql.cursors.Cursor,
    )


@contextmanager
def train_conn():
    conn = connect(settings.train_db)
    try:
        yield conn
    finally:
        conn.close()


def read_sql(sql: str, conn, params=None) -> pd.DataFrame:
    """Read a query into a DataFrame without pandas' SQLAlchemy warning."""
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    return pd.DataFrame(list(rows), columns=cols)


def write_table(conn, table: str, df: pd.DataFrame, ddl: str) -> int:
    """(Re)create a DERIVED table and bulk insert a DataFrame. Never used on *_raw tables."""
    if table.endswith("_raw"):
        raise ValueError("Refusing to overwrite a raw source table")
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS `{table}`")
        cur.execute(ddl)
        if len(df):
            cols = ", ".join(f"`{c}`" for c in df.columns)
            ph = ", ".join(["%s"] * len(df.columns))
            data = [
                tuple(None if (isinstance(v, float) and pd.isna(v)) or v is pd.NaT or v is None
                      else (v.item() if hasattr(v, "item") else v) for v in row)
                for row in df.astype(object).where(pd.notna(df), None).itertuples(index=False)
            ]
            cur.executemany(f"INSERT INTO `{table}` ({cols}) VALUES ({ph})", data)
    conn.commit()
    return len(df)
