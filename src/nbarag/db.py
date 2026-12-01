import pandas as pd
import psycopg
from psycopg import sql

from .config import ROOT, database_url


def connect() -> psycopg.Connection:
    return psycopg.connect(database_url())


def migrate(conn: psycopg.Connection) -> None:
    for f in sorted((ROOT / "sql").glob("*.sql")):
        conn.execute(f.read_text(encoding="utf-8"))
    conn.commit()


def upsert(conn: psycopg.Connection, table: str, df: pd.DataFrame, keys: list[str]) -> int:
    """COPY into a temp table, then insert-or-update. Safe to re-run. Caller commits."""
    cols = list(df.columns)
    ident = sql.SQL(", ").join(map(sql.Identifier, cols))
    tmp = sql.Identifier(f"_tmp_{table}")
    tbl = sql.Identifier(table)
    updates = [c for c in cols if c not in keys]
    action = (
        sql.SQL("DO UPDATE SET ")
        + sql.SQL(", ").join(sql.SQL("{0}=EXCLUDED.{0}").format(sql.Identifier(c)) for c in updates)
        if updates
        else sql.SQL("DO NOTHING")
    )
    with conn.cursor() as cur:
        cur.execute(
            sql.SQL("CREATE TEMP TABLE {} ON COMMIT DROP AS SELECT {} FROM {} WITH NO DATA").format(
                tmp, ident, tbl
            )
        )
        rows = df.astype(object).where(df.notna(), None)
        with cur.copy(sql.SQL("COPY {} ({}) FROM STDIN").format(tmp, ident)) as cp:
            for r in rows.itertuples(index=False, name=None):
                cp.write_row(r)
        cur.execute(
            sql.SQL("INSERT INTO {} ({}) SELECT {} FROM {} ON CONFLICT ({}) ").format(
                tbl, ident, ident, tmp, sql.SQL(", ").join(map(sql.Identifier, keys))
            )
            + action
        )
        n = cur.rowcount
        cur.execute(sql.SQL("DROP TABLE {}").format(tmp))
    return n
