"""Create/migrate the DEPLOYMENT database non-destructively and set up a least-privilege app account.

    python scripts/init_deploy_db.py            # uses DEPLOY_DB from .env
    python scripts/init_deploy_db.py --db student_promotion_deployment_test

* Never drops anything: applies only migrations not yet recorded in `schema_migrations`.
* Creates MySQL account APP_DB_USER (default sp_app) that can read/write ONLY the deployment DB
  (audit/review/change-log tables are INSERT+SELECT only, i.e. append-only) and has NO access to the
  training database. A random password is generated into .env on first run (never printed).
"""
import argparse
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.config import settings  # noqa: E402
from ml.db import connect  # noqa: E402
import os  # noqa: E402

MIGRATIONS = ROOT / "deploy_db" / "migrations"
APPEND_ONLY = {"audit_logs", "result_changes", "reviews"}


def ensure_app_password() -> tuple[str, str]:
    user = os.environ.get("APP_DB_USER", "sp_app")
    pwd = os.environ.get("APP_DB_PASSWORD", "")
    if not pwd:
        pwd = secrets.token_urlsafe(24)
        env = ROOT / ".env"
        text = env.read_text(encoding="utf-8") if env.exists() else ""
        lines = [l for l in text.splitlines() if not l.startswith(("APP_DB_USER=", "APP_DB_PASSWORD="))]
        lines += [f"APP_DB_USER={user}", f"APP_DB_PASSWORD={pwd}"]
        env.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.environ["APP_DB_PASSWORD"] = pwd
        print(f"Generated a password for MySQL account '{user}' into .env")
    return user, pwd


def ensure_secret_key():
    """Generate FLASK_SECRET_KEY into .env if it is missing or still the template placeholder."""
    cur = os.environ.get("FLASK_SECRET_KEY", "")
    if cur and not cur.startswith("change-me"):
        return
    env = ROOT / ".env"
    text = env.read_text(encoding="utf-8") if env.exists() else ""
    lines = [l for l in text.splitlines() if not l.startswith("FLASK_SECRET_KEY=")]
    lines.append(f"FLASK_SECRET_KEY={secrets.token_hex(32)}")
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Generated FLASK_SECRET_KEY into .env")


def migrate(db: str) -> list[str]:
    if not re.fullmatch(r"[A-Za-z0-9_]+", db) or db == settings.train_db:
        raise SystemExit("Invalid deployment database name (must differ from the training DB)")
    conn = connect(None, autocommit=True)
    applied_now = []
    with conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{db}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        cur.execute(f"USE `{db}`")
        cur.execute("""CREATE TABLE IF NOT EXISTS schema_migrations (
                         version VARCHAR(60) PRIMARY KEY, applied_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        cur.execute("SELECT version FROM schema_migrations")
        done = {r[0] for r in cur.fetchall()}
        for f in sorted(MIGRATIONS.glob("*.sql")):
            if f.stem in done:
                continue
            sql = re.sub(r"--[^\n]*", "", f.read_text(encoding="utf-8"))
            for stmt in [s.strip() for s in sql.split(";") if s.strip()]:
                cur.execute(stmt)
            cur.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (f.stem,))
            applied_now.append(f.stem)
    conn.close()
    return applied_now


def grant_app_user(db: str):
    user, pwd = ensure_app_password()
    conn = connect(None, autocommit=True)
    with conn.cursor() as cur:
        cur.execute("CREATE USER IF NOT EXISTS %s@'localhost' IDENTIFIED BY %s", (user, pwd))
        cur.execute("ALTER USER %s@'localhost' IDENTIFIED BY %s", (user, pwd))
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s", (db,))
        for (t,) in cur.fetchall():
            privs = "SELECT, INSERT" if t in APPEND_ONLY else "SELECT, INSERT, UPDATE"
            if t == "schema_migrations":
                privs = "SELECT"
            cur.execute(f"GRANT {privs} ON `{db}`.`{t}` TO %s@'localhost'", (user,))
    conn.close()
    print(f"MySQL account '{user}'@localhost: least-privilege grants on `{db}` only (no training-DB access)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=settings.deploy_db)
    ap.add_argument("--no-app-user", action="store_true")
    a = ap.parse_args()
    ensure_secret_key()
    applied = migrate(a.db)
    print(f"`{a.db}`: applied migrations {applied or '(none pending - schema up to date)'}")
    if not a.no_app_user:
        grant_app_user(a.db)
