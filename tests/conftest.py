"""Test fixtures: a disposable deployment-schema database, seeded with synthetic users."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ml.config import settings  # noqa: E402
from ml.db import connect  # noqa: E402

TEST_DB = "student_promotion_deployment_test"
PASSWORD = "Synthetic-Test-Pass-2026"     # test-only value for synthetic test accounts


@pytest.fixture(scope="session")
def app():
    import init_deploy_db
    import seed_demo
    assert TEST_DB not in (settings.train_db, settings.deploy_db)
    c = connect(None, autocommit=True)
    with c.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS `{TEST_DB}`")       # disposable test schema only
    c.close()
    init_deploy_db.migrate(TEST_DB)
    init_deploy_db.grant_app_user(TEST_DB)
    seed_demo.seed(TEST_DB, with_marks=True, password_for=lambda u: PASSWORD)
    from webapp import create_app
    application = create_app({"DEPLOY_DB": TEST_DB, "TESTING": True, "LOCKOUT_MINUTES": 15})
    yield application


@pytest.fixture()
def client(app):
    return app.test_client()


def csrf_token(client, path="/login"):
    html = client.get(path, follow_redirects=True).get_data(as_text=True)
    m = re.search(r'name="csrf-token" content="([^"]+)"', html)
    assert m, "csrf meta tag missing"
    return m.group(1)


def login(client, username, password=PASSWORD):
    tok = csrf_token(client)
    r = client.post("/login", data={"username": username, "password": password, "csrf_token": tok})
    return r


def post(client, path, data=None, follow=False):
    data = dict(data or {})
    data["csrf_token"] = csrf_token(client, "/")
    return client.post(path, data=data, follow_redirects=follow)


def db_one(sql, params=None):
    c = connect(TEST_DB, dict_cursor=True)
    with c.cursor() as cur:
        cur.execute(sql, params)
        r = cur.fetchone()
    c.close()
    return r


def db_all(sql, params=None):
    c = connect(TEST_DB, dict_cursor=True)
    with c.cursor() as cur:
        cur.execute(sql, params)
        r = cur.fetchall()
    c.close()
    return r
