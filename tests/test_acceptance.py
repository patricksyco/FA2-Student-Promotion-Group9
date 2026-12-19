"""End-to-end acceptance tests mirroring sections 7, 12 and 14 of the assignment brief."""
import json
import shutil

import numpy as np
import pandas as pd
import pymysql
import pytest

from conftest import PASSWORD, TEST_DB, csrf_token, db_all, db_one, login, post
from ml.config import MODELS_DIR, settings
from ml.features import RAW_INPUTS
from ml.model_store import ModelArtifactError, load_model
from ml.predict import score_records, validate_record

STAFF = ["admin", "registrar", "hod_ict", "lect_ict1", "stu90001"]
HOME = {"admin": "/admin/", "registrar": "/registrar/", "hod_ict": "/hod/", "lect_ict1": "/lecturer/",
        "stu90001": "/student/"}


def as_user(app, username):
    c = app.test_client()
    r = login(c, username)
    assert r.status_code == 302, f"login failed for {username}"
    return c


# --------------------------------------------------------------------------- database separation & security
def test_two_distinct_databases_and_restricted_app_account(app):
    assert settings.train_db != TEST_DB and settings.train_db != settings.deploy_db
    c = pymysql.connect(host=settings.host, port=settings.port, user=settings.user, password=settings.password)
    with c.cursor() as cur:
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s", (settings.train_db,))
        train_tables = {r[0] for r in cur.fetchall()}
    assert "student_year_raw" in train_tables and "users" not in train_tables   # no app users in training DB
    import os
    with pytest.raises(pymysql.err.OperationalError):                          # app account cannot read training DB
        pymysql.connect(host=settings.host, port=settings.port, user=os.environ["APP_DB_USER"],
                        password=os.environ["APP_DB_PASSWORD"], database=settings.train_db)
    app_conn = pymysql.connect(host=settings.host, port=settings.port, user=os.environ["APP_DB_USER"],
                               password=os.environ["APP_DB_PASSWORD"], database=TEST_DB)
    with app_conn.cursor() as cur, pytest.raises(pymysql.err.OperationalError):
        cur.execute("DELETE FROM audit_logs")                                   # audit log is append-only
    app_conn.close()


def test_passwords_are_hashed(app):
    rows = db_all("SELECT password_hash FROM users")
    assert rows and all(r["password_hash"].startswith(("scrypt:", "pbkdf2:")) for r in rows)
    assert all(PASSWORD not in r["password_hash"] for r in rows)


def test_login_logout_and_bad_password(client):
    assert client.get("/admin/").status_code == 302                             # anonymous -> login
    assert login(client, "admin", "wrong-password-1").status_code == 401
    assert login(client, "admin").status_code == 302
    assert client.get("/admin/").status_code == 200
    r = post(client, "/logout")
    assert r.status_code == 302 and client.get("/admin/").status_code == 302


def test_lockout_after_repeated_failures(app):
    c = app.test_client()
    for _ in range(5):
        login(c, "lect_civil", "bad-pass-xyz-1")
    assert login(c, "lect_civil").status_code == 429                          # locked even with right password
    assert db_one("SELECT locked_until FROM users WHERE username='lect_civil'")["locked_until"] is not None


def test_csrf_is_enforced(app):
    c = as_user(app, "admin")
    r = c.post("/admin/users/create", data={"username": "x_no_csrf", "full_name": "x", "role": "ADMIN",
                                             "password": "Abcdefgh1234"})
    assert r.status_code == 400
    assert db_one("SELECT id FROM users WHERE username='x_no_csrf'") is None


def test_security_headers(client):
    r = client.get("/login")
    assert r.headers["X-Frame-Options"] == "DENY" and "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert "HttpOnly" in r.headers.get("Set-Cookie", "HttpOnly")


@pytest.mark.parametrize("user", STAFF)
def test_role_isolation_returns_403(app, user):
    c = as_user(app, user)
    assert c.get(HOME[user]).status_code == 200
    for other, path in HOME.items():
        if other != user:
            assert c.get(path).status_code == 403, f"{user} reached {path}"
    if user != "admin":
        assert c.get("/admin/audit").status_code == 403
    if user not in ("admin", "registrar"):
        assert c.get("/review/predictions").status_code == 403
        assert c.get("/review/forwarded").status_code == 403


def test_lecturer_cannot_create_modules(app):
    c = as_user(app, "lect_ict1")
    r = post(c, "/hod/modules/new", {"code": "ITXX999", "title": "Hack", "credits": 10, "level": 6,
                                      "academic_year": "2025/2026", "semester": 1})
    assert r.status_code == 403
    assert db_one("SELECT id FROM modules WHERE code='ITXX999'") is None
    assert db_one("SELECT id FROM audit_logs WHERE action='ACCESS_DENIED' AND entity_id='/hod/modules/new'")


def test_admin_creates_and_deactivates_user(app):
    c = as_user(app, "admin")
    post(c, "/admin/users/create", {"username": "lect_new", "full_name": "New Lecturer", "role": "LECTURER",
                                    "department_id": db_one("SELECT id FROM departments WHERE code='ICT'")["id"],
                                    "password": "Lecturer-Pass-2026"})
    u = db_one("SELECT * FROM users WHERE username='lect_new'")
    assert u and u["role"] == "LECTURER" and u["is_active"] == 1
    post(c, f"/admin/users/{u['id']}/toggle")
    assert db_one("SELECT is_active FROM users WHERE id=%s", (u["id"],))["is_active"] == 0
    assert login(app.test_client(), "lect_new", "Lecturer-Pass-2026").status_code == 401   # deactivated


# --------------------------------------------------------------------------- full end-to-end workflow
def test_end_to_end_workflow(app):
    hod, reg, adm = as_user(app, "hod_ict"), as_user(app, "registrar"), as_user(app, "admin")
    lec, lec2, hodc = as_user(app, "lect_ict1"), as_user(app, "lect_ict2"), as_user(app, "hod_civil")
    se = db_one("SELECT id FROM programmes WHERE name='Software Engineering'")["id"]
    l1 = db_one("SELECT id FROM users WHERE username='lect_ict1'")["id"]

    # 1. HoD creates the SE level-6 curriculum and assigns the lecturer
    for code, sem in (("SELSE701", 1), ("SELSE702", 2)):
        post(hod, "/hod/modules/new", {"code": code, "title": f"SE module {sem}", "credits": 15, "level": 6,
                                      "academic_year": "2025/2026", "semester": sem, "programme_id": se,
                                      "lecturer_id": l1, "is_core": "on", "is_compulsory": "on"})
    m1 = db_one("SELECT * FROM modules WHERE code='SELSE701'")
    m2 = db_one("SELECT * FROM modules WHERE code='SELSE702'")
    assert m1 and m2 and m1["lecturer_id"] == l1

    # 2. Registrar registers a new student with a login
    post(reg, "/registrar/students", {"student_no": "26RP91001", "full_name": "E2E Student", "programme_id": se,
                                      "level": 6, "academic_year": "2025/2026", "username": "stu91001",
                                      "password": PASSWORD})
    st = db_one("SELECT * FROM students WHERE student_no='26RP91001'")
    assert st
    stu = as_user(app, "stu91001")

    # 3. Student registration: eligible ok, ineligible + duplicate rejected
    post(stu, f"/student/modules/{m1['id']}/register")
    post(stu, f"/student/modules/{m1['id']}/register")
    it_mod = db_one("SELECT id FROM modules WHERE code='ITLDB701'")["id"]
    post(stu, f"/student/modules/{it_mod}/register")
    assert db_one("SELECT COUNT(*) n FROM enrollments WHERE student_id=%s", (st["id"],))["n"] == 1
    assert db_one("SELECT id FROM audit_logs WHERE action='REGISTRATION_REJECTED'")

    # 4. Prediction blocked: partial registration, no marks, no summary
    r = post(reg, "/review/predictions", {"student_ids": st["id"]}, follow=True).get_data(as_text=True)
    assert "not registered for compulsory module(s): SELSE702" in r and "NOT_SCORED" in r
    post(stu, f"/student/modules/{m2['id']}/register")

    # 5. Lecturer: ownership + roster + validation + draft + submit + read-only
    assert lec2.get(f"/lecturer/modules/{m1['id']}").status_code == 403
    page = lec.get(f"/lecturer/modules/{m1['id']}").get_data(as_text=True)
    assert "26RP91001" in page and "26RP90001" not in page                     # only registered students
    e1 = db_one("SELECT id FROM enrollments WHERE student_id=%s AND module_id=%s", (st["id"], m1["id"]))["id"]
    e2 = db_one("SELECT id FROM enrollments WHERE student_id=%s AND module_id=%s", (st["id"], m2["id"]))["id"]
    post(lec, f"/lecturer/modules/{m1['id']}/marks", {f"cat_{e1}": "45", f"exam_{e1}": "50", "action": "draft"})
    assert db_one("SELECT id FROM results WHERE enrollment_id=%s", (e1,)) is None   # CAT > 40 rejected
    post(lec, f"/lecturer/modules/{m1['id']}/marks", {f"cat_{e1}": "30", f"exam_{e1}": "41.5", "action": "draft"})
    r1 = db_one("SELECT * FROM results WHERE enrollment_id=%s", (e1,))
    assert r1["status"] == "DRAFT" and float(r1["final_score"]) == 71.5

    # HoD cannot forward a DRAFT; Registrar cannot predict on DRAFT
    post(hod, f"/hod/results/{r1['id']}/forward")
    assert db_one("SELECT status FROM results WHERE id=%s", (r1["id"],))["status"] == "DRAFT"
    post(lec, f"/lecturer/modules/{m1['id']}/marks", {f"cat_{e1}": "30", f"exam_{e1}": "41.5", "action": "submit"})
    post(lec, f"/lecturer/modules/{m2['id']}/marks", {f"cat_{e2}": "18", f"exam_{e2}": "20", "action": "submit"})
    assert db_one("SELECT status FROM results WHERE id=%s", (r1["id"],))["status"] == "SUBMITTED"
    post(lec, f"/lecturer/modules/{m1['id']}/marks", {f"cat_{e1}": "40", f"exam_{e1}": "60", "action": "draft"})
    assert float(db_one("SELECT cat_score FROM results WHERE id=%s", (r1["id"],))["cat_score"]) == 30.0  # read-only
    r = post(reg, "/review/predictions", {"student_ids": st["id"]}, follow=True).get_data(as_text=True)
    assert "marks are SUBMITTED" in r

    # 6. HoD of another department cannot forward; own HoD forwards to Registrar + Admin
    assert post(hodc, f"/hod/results/{r1['id']}/forward").status_code == 403
    r2 = db_one("SELECT * FROM results WHERE enrollment_id=%s", (e2,))
    for rid in (r1["id"], r2["id"]):
        post(hod, f"/hod/results/{rid}/forward")
    assert {x["status"] for x in db_all("SELECT status FROM results WHERE id IN (%s,%s)", (r1["id"], r2["id"]))} == {"FORWARDED"}
    fw = reg.get("/review/forwarded?q=26RP91001").get_data(as_text=True)
    assert "71.5" in fw and "41.5" in fw                                         # CAT, SA and final visible
    assert "26RP91001" in adm.get("/review/forwarded?q=26RP91001").get_data(as_text=True)

    # 7. Missing attendance -> meaningful error, no recommendation
    r = post(adm, "/review/predictions", {"student_ids": st["id"]}, follow=True).get_data(as_text=True)
    assert "attendance, reassessment count and previous repeats are missing" in r
    assert db_one("SELECT COUNT(*) n FROM predictions WHERE student_id=%s", (st["id"],))["n"] == 0
    post(reg, f"/registrar/students/{st['id']}/summary", {"attendance": "120", "reassessment_modules": "1",
                                                          "previous_repeats": "0", "evidence_note": "register"})
    assert db_one("SELECT id FROM year_summaries WHERE student_id=%s", (st["id"],)) is None   # invalid rejected
    post(reg, f"/registrar/students/{st['id']}/summary", {"attendance": "82.5", "reassessment_modules": "1",
                                                          "previous_repeats": "0", "evidence_note": "Attendance register p.12"})

    # 8. Admin runs the model; approval before Registrar confirmation is refused
    post(adm, "/review/predictions", {"student_ids": st["id"]})
    p = db_one("SELECT * FROM predictions WHERE student_id=%s ORDER BY id DESC", (st["id"],))
    assert p["status"] == "PENDING_CONFIRMATION" and len(p["input_hash"]) == 64
    snap = json.loads(p["input_snapshot"])
    assert snap["inputs"]["semester_1_avg"] == 71.5 and snap["inputs"]["failed_modules"] == 1
    assert all(np.isfinite(float(v)) for v in snap["engineered"].values())
    post(adm, f"/admin/approvals/{p['id']}", {"action": "approve", "official_outcome": "PROMOTED",
                                              "note": "Trying to bypass the Registrar"})
    assert db_one("SELECT status FROM predictions WHERE id=%s", (p["id"],))["status"] == "PENDING_CONFIRMATION"
    assert db_one("SELECT id FROM decisions WHERE student_id=%s", (st["id"],)) is None

    # 9. Student sees nothing before publication
    page = stu.get("/student/").get_data(as_text=True)
    assert "Results not yet published" in page and "71.5" not in page and p["predicted_label"] not in page

    # 10. Staleness: HoD returns marks -> prediction STALE; lecturer corrects; re-forward; re-run
    post(hod, f"/hod/results/{r2['id']}/return", {"reason": "SA total mis-added on mark sheet"})
    assert db_one("SELECT status FROM predictions WHERE id=%s", (p["id"],))["status"] == "STALE"
    post(lec, f"/lecturer/modules/{m2['id']}/marks", {f"cat_{e2}": "18", f"exam_{e2}": "35", "action": "submit"})
    post(hod, f"/hod/results/{r2['id']}/forward")
    post(reg, "/review/predictions", {"student_ids": st["id"]})
    p2 = db_one("SELECT * FROM predictions WHERE student_id=%s ORDER BY id DESC", (st["id"],))
    assert p2["id"] != p["id"] and p2["status"] == "PENDING_CONFIRMATION"

    # 11. Registrar confirms (identity + timestamp recorded); still not visible to student
    post(reg, f"/registrar/confirmations/{p2['id']}", {"action": "confirm",
                                                       "note": "Checked against regulations and mark sheets"})
    p2 = db_one("SELECT * FROM predictions WHERE id=%s", (p2["id"],))
    assert p2["status"] == "CONFIRMED" and p2["confirmed_by"] and p2["confirmed_at"]
    assert "Results not yet published" in stu.get("/student/").get_data(as_text=True)
    assert post(reg, f"/admin/approvals/{p2['id']}", {"action": "approve"}).status_code == 403  # registrar can't publish

    # 12. Administrator approves and publishes with justification
    post(adm, f"/admin/approvals/{p2['id']}", {"action": "approve", "official_outcome": p2["predicted_label"],
                                               "note": "Academic regulation 4.2 applied; Registrar evidence checked"})
    d = db_one("SELECT * FROM decisions WHERE student_id=%s", (st["id"],))
    assert d and d["is_published"] == 1 and db_one("SELECT status FROM predictions WHERE id=%s", (p2["id"],))["status"] == "APPROVED"
    page = stu.get("/student/").get_data(as_text=True)
    assert d["official_outcome"] in page and "71.5" in page and "53.0" in page

    # 13. Other students cannot see this student's data
    other = as_user(app, "stu90002")
    assert "26RP91001" not in other.get("/student/").get_data(as_text=True)

    # 14. Audit trail covers every transition with the responsible user
    actions = {r["action"] for r in db_all("SELECT action FROM audit_logs")}
    for a in ("MODULE_CREATED", "STUDENT_CREATED", "MODULE_REGISTERED", "MARKS_SAVED_DRAFT", "MARKS_SUBMITTED",
              "MARKS_FORWARDED", "MARKS_RETURNED", "PREDICTION_BLOCKED", "PREDICTION_RUN", "PREDICTION_INVALIDATED",
              "APPROVAL_REJECTED_NOT_CONFIRMED", "PREDICTION_CONFIRMED", "DECISION_APPROVED_PUBLISHED"):
        assert a in actions, a
    assert db_one("SELECT COUNT(*) n FROM result_changes WHERE result_id=%s", (r2["id"],))["n"] >= 4


def test_batch_prediction_reports_each_student(app):
    reg = as_user(app, "registrar")
    ids = {r["student_no"]: r["id"] for r in db_all("SELECT id, student_no FROM students WHERE student_no LIKE '26RP900%%'")}
    html = post(reg, "/review/predictions", {"student_ids": list(ids.values())}, follow=True).get_data(as_text=True)
    assert html.count("SUCCESS") >= 3                                         # 90001-90003 complete
    assert "26RP90004" in html and "no marks recorded" in html                # registered, no marks
    assert "not registered for compulsory module(s)" in html                  # 90005 registered nothing
    labels = {r["student_id"]: r["predicted_label"] for r in db_all(
        "SELECT student_id, predicted_label FROM predictions WHERE student_id IN (%s,%s)",
        (ids["26RP90001"], ids["26RP90002"]))}
    assert labels[ids["26RP90001"]] == "PROMOTED" and labels[ids["26RP90002"]] in ("REPEAT", "REVIEW")


def test_registration_change_invalidates_prediction(app):
    """A new compulsory module + registration change makes earlier predictions STALE."""
    reg, hod = as_user(app, "registrar"), as_user(app, "hod_ict")
    sid = db_one("SELECT id FROM students WHERE student_no='26RP90003'")["id"]
    if not db_one("SELECT id FROM predictions WHERE student_id=%s AND status='PENDING_CONFIRMATION'", (sid,)):
        post(reg, "/review/predictions", {"student_ids": sid})
    it = db_one("SELECT id FROM programmes WHERE name='Information Technology'")["id"]
    lec = db_one("SELECT id FROM users WHERE username='lect_ict2'")["id"]
    post(hod, "/hod/modules/new", {"code": "ITLPR702", "title": "Professional Practice", "credits": 10, "level": 6,
                                   "academic_year": "2025/2026", "semester": 2, "programme_id": it,
                                   "lecturer_id": lec, "is_compulsory": "on"})
    stu = as_user(app, "stu90003")
    post(stu, f"/student/modules/{db_one('SELECT id FROM modules WHERE code=%s', ('ITLPR702',))['id']}/register")
    assert db_one("""SELECT status FROM predictions WHERE student_id=%s ORDER BY id DESC""", (sid,))["status"] == "STALE"


# --------------------------------------------------------------------------- ML operations
def test_missing_model_blocks_prediction(app):
    from webapp.services.model_service import ModelService
    saved = app.extensions["model_service"]
    app.extensions["model_service"] = ModelService(error="Model artifact missing: promotion_pipeline.joblib")
    try:
        reg = as_user(app, "registrar")
        sid = db_one("SELECT id FROM students WHERE student_no='26RP90001'")["id"]
        html = post(reg, "/review/predictions", {"student_ids": sid}, follow=True).get_data(as_text=True)
        assert "Model unavailable" in html
    finally:
        app.extensions["model_service"] = saved


def test_model_artifact_validation(tmp_path):
    pipe, meta = load_model()
    assert meta["feature_schema"] == RAW_INPUTS and meta["model_version"]
    bad_meta = MODELS_DIR / "test_bad_meta.json"
    copy = MODELS_DIR / "test_copy.joblib"
    shutil.copy(MODELS_DIR / "promotion_pipeline.joblib", copy)
    try:
        m = dict(meta, feature_schema=RAW_INPUTS[:-1])
        bad_meta.write_text(json.dumps(m))
        with pytest.raises(ModelArtifactError, match="hash|schema"):
            load_model(copy, bad_meta)
        m = dict(meta, sha256=meta["sha256"], feature_schema=RAW_INPUTS, sklearn_version="0.0.1")
        bad_meta.write_text(json.dumps(m))
        with pytest.raises(ModelArtifactError):
            load_model(copy, bad_meta)
        with pytest.raises(ModelArtifactError, match="outside the trusted folder"):
            load_model(tmp_path / "x.joblib")
    finally:
        copy.unlink(missing_ok=True)
        bad_meta.unlink(missing_ok=True)


def test_invalid_inputs_not_scored_and_finite_outputs():
    pipe, _ = load_model()
    good = dict(programme="Software Engineering", level=6, semester_1_avg=70, semester_2_avg=65, attendance=88,
                registered_modules=10, passed_modules=9, failed_modules=1, registered_credits=120, earned_credits=108,
                core_modules_failed=0, reassessment_modules=1, previous_repeats=0)
    assert validate_record(good) == []
    cases = [dict(good, attendance=None), dict(good, semester_2_avg=105), dict(good, passed_modules=10),
             dict(good, programme="Agricultural Informatics"), dict(good, earned_credits=200)]
    for c in cases:
        assert validate_record(c)
    out = score_records(pipe, pd.DataFrame([good, *cases]))
    assert list(out.status) == ["SCORED"] + ["NOT_SCORED"] * 5
    assert out.loc[0, "predicted_label"] in ("PROMOTED", "REPEAT", "REVIEW")
    assert out.loc[1:, "predicted_label"].isna().all()
    Xt = pipe.named_steps["prep"].transform(pd.DataFrame([good])[RAW_INPUTS])
    assert np.isfinite(np.asarray(Xt, float)).all()
