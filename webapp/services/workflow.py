"""Academic workflow rules shared by the role blueprints.

Prediction eligibility (all must hold, otherwise NOT run - nothing is imputed):
  1. an approved compulsory curriculum exists for the student's programme/level/year;
  2. the student is registered for EVERY compulsory module of that curriculum;
  3. every registered module has CAT and SA marks with status FORWARDED by the HoD;
  4. a Registrar-validated year summary exists (attendance, reassessment count, previous repeats);
  5. both semesters have at least one module (semester averages computable);
  6. the derived record passes ml.predict.validate_record (ranges and cross-field consistency).
"""
from __future__ import annotations

import hashlib
import json

from flask import current_app, g

from ml.predict import validate_record
from .. import db
from ..audit import audit

PASS_MARK = 50.0
ACTIVE = ("PENDING_CONFIRMATION", "CONFIRMED")


def student_row(student_id: int):
    return db.query("""SELECT s.*, p.name AS programme, p.department_id, d.name AS department
                       FROM students s JOIN programmes p ON p.id = s.programme_id
                       JOIN departments d ON d.id = p.department_id WHERE s.id = %s""", (student_id,), one=True)


def invalidate_predictions(student_id: int, academic_year: str, reason: str) -> int:
    """Mark every un-approved prediction of the student-year STALE (needs re-run and re-review)."""
    n = db.execute("""UPDATE predictions SET status='STALE', stale_reason=%s, stale_at=NOW()
                      WHERE student_id=%s AND academic_year=%s
                        AND status IN ('PENDING_CONFIRMATION','CONFIRMED','RETURNED')""",
                   (reason[:255], student_id, academic_year))
    if n:
        audit("PREDICTION_INVALIDATED", "student", student_id, reason=reason, predictions=n)
    return n


def decision_exists(student_id: int, academic_year: str) -> bool:
    return db.query("SELECT 1 AS x FROM decisions WHERE student_id=%s AND academic_year=%s",
                    (student_id, academic_year), one=True) is not None


def build_inputs(student_id: int):
    """Return (record, snapshot, errors). record is None when errors are present."""
    st = student_row(student_id)
    if not st:
        return None, None, ["student not found"]
    errors = []
    curriculum = db.query("""SELECT id, code FROM modules WHERE programme_id=%s AND level=%s
                             AND academic_year=%s AND is_compulsory=1""",
                          (st["programme_id"], st["level"], st["academic_year"]))
    if not curriculum:
        errors.append("no approved compulsory curriculum exists for this programme/level/year")
    mods = db.query("""SELECT m.id, m.code, m.title, m.credits, m.semester, m.is_core, m.is_compulsory,
                              r.cat_score, r.exam_score, r.final_score, r.status
                       FROM enrollments e JOIN modules m ON m.id = e.module_id
                       LEFT JOIN results r ON r.enrollment_id = e.id
                       WHERE e.student_id=%s AND m.academic_year=%s ORDER BY m.semester, m.code""",
                    (student_id, st["academic_year"]))
    missing_reg = sorted({c["code"] for c in curriculum} - {m["code"] for m in mods})
    if missing_reg:
        errors.append("not registered for compulsory module(s): " + ", ".join(missing_reg)
                      + " (a partial registration list is not a completed curriculum)")
    for m in mods:
        if m["status"] is None:
            errors.append(f"{m['code']}: no marks recorded")
        elif m["status"] != "FORWARDED":
            errors.append(f"{m['code']}: marks are {m['status']} (only HoD-forwarded marks can be used)")
        elif m["cat_score"] is None or m["exam_score"] is None:
            errors.append(f"{m['code']}: CAT or SA mark missing")
    summ = db.query("SELECT * FROM year_summaries WHERE student_id=%s AND academic_year=%s",
                    (student_id, st["academic_year"]), one=True)
    if not summ:
        errors.append("attendance, reassessment count and previous repeats are missing: "
                      "the Registrar must record the validated year summary (never estimated)")
    for sem in (1, 2):
        if not [m for m in mods if m["semester"] == sem]:
            errors.append(f"semester_{sem}_avg is missing: no registered semester-{sem} modules")
    if errors:
        return None, None, errors

    def wavg(ms):
        return round(sum(m["final_score"] * m["credits"] for m in ms) / sum(m["credits"] for m in ms), 2)

    passed = [m for m in mods if m["final_score"] >= PASS_MARK]
    failed = [m for m in mods if m["final_score"] < PASS_MARK]
    record = {
        "programme": st["programme"], "level": int(st["level"]),
        "semester_1_avg": wavg([m for m in mods if m["semester"] == 1]),
        "semester_2_avg": wavg([m for m in mods if m["semester"] == 2]),
        "attendance": float(summ["attendance"]),
        "registered_modules": len(mods), "passed_modules": len(passed), "failed_modules": len(failed),
        "registered_credits": int(sum(m["credits"] for m in mods)),
        "earned_credits": int(sum(m["credits"] for m in passed)),
        "core_modules_failed": len([m for m in failed if m["is_core"]]),
        "reassessment_modules": int(summ["reassessment_modules"]),
        "previous_repeats": int(summ["previous_repeats"]),
    }
    errors = validate_record(record)
    snapshot = {"inputs": record,
                "modules": [{k: m[k] for k in ("code", "semester", "credits", "is_core", "cat_score",
                                               "exam_score", "final_score")} for m in mods],
                "year_summary": {"id": summ["id"], "verified_at": str(summ["verified_at"])}}
    return (None if errors else record), snapshot, errors


def snapshot_hash(snapshot: dict) -> str:
    core = {"inputs": snapshot["inputs"], "modules": snapshot["modules"]}
    return hashlib.sha256(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()


def run_prediction(student_id: int) -> dict:
    """Run the saved model for one student. Returns a per-student outcome dict (never raises for
    business-rule failures, so batch runs can report success/failure per student)."""
    svc = current_app.extensions["model_service"]
    st = student_row(student_id)
    if not st:
        return {"student_id": student_id, "student_no": "?", "ok": False, "message": "student not found"}
    base = {"student_id": student_id, "student_no": st["student_no"], "name": st["full_name"]}
    if not svc.ready:
        return {**base, "ok": False, "message": svc.status()["message"]}
    if decision_exists(student_id, st["academic_year"]):
        return {**base, "ok": False, "message": "official decision already published for this year"}
    active = db.query("""SELECT id, status FROM predictions WHERE student_id=%s AND academic_year=%s
                         AND status IN ('PENDING_CONFIRMATION','CONFIRMED')""",
                      (student_id, st["academic_year"]), one=True)
    if active:
        return {**base, "ok": False,
                "message": f"prediction #{active['id']} is already {active['status']} (no re-run needed)"}
    record, snapshot, errors = build_inputs(student_id)
    if errors:
        audit("PREDICTION_BLOCKED", "student", student_id, reasons=errors)
        db.get_db().commit()
        return {**base, "ok": False, "message": "NOT_SCORED - " + "; ".join(errors)}
    res = svc.score(record)
    if res["status"] != "SCORED":
        return {**base, "ok": False, "message": "NOT_SCORED - " + res["reason"]}
    snapshot["engineered"] = {k: res[k] for k in ("annual_avg_calc", "semester_change", "min_semester_avg",
                                                  "pass_rate", "credit_completion_rate", "failed_core_share",
                                                  "reassessment_rate", "attendance_risk", "has_previous_repeat")}
    snapshot["action"] = res["action"]
    meta = svc.meta
    with db.transaction():
        pid = db.execute("""INSERT INTO predictions (student_id, academic_year, model_version, model_algorithm,
                              model_sha256, input_snapshot, input_hash, predicted_label, score_promoted,
                              score_repeat, score_review, run_by)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                         (student_id, st["academic_year"], meta["model_version"], meta["algorithm"], meta["sha256"],
                          json.dumps(snapshot, default=str), snapshot_hash(snapshot), res["predicted_label"],
                          res["score_PROMOTED"], res["score_REPEAT"], res["score_REVIEW"], g.user["id"]))
        audit("PREDICTION_RUN", "prediction", pid, student=st["student_no"], label=res["predicted_label"],
              model_version=meta["model_version"])
    current_app.logger.info("prediction %s for %s by %s -> %s", pid, st["student_no"], g.user["username"],
                            res["predicted_label"])
    return {**base, "ok": True, "prediction_id": pid, "label": res["predicted_label"],
            "message": f"advisory {res['predicted_label']} (top score {max(res['score_PROMOTED'], res['score_REPEAT'], res['score_REVIEW']):.2f})"}


def still_current(pred: dict) -> tuple[bool, str]:
    """Re-derive inputs; if marks/registrations/summary changed since the run, mark STALE."""
    record, snapshot, errors = build_inputs(pred["student_id"])
    if errors:
        reason = "inputs no longer valid: " + "; ".join(errors)
    elif snapshot_hash(snapshot) != pred["input_hash"]:
        reason = "marks, registrations or year summary changed since the prediction was run"
    else:
        return True, ""
    invalidate_predictions(pred["student_id"], pred["academic_year"], reason)
    db.get_db().commit()
    return False, reason


def eligibility_overview(student_ids=None):
    """List students with their prediction eligibility, for the Registrar/Admin prediction screens."""
    rows = db.query("""SELECT s.id, s.student_no, s.full_name, s.level, s.academic_year, p.name AS programme,
                         (SELECT status FROM predictions pr WHERE pr.student_id=s.id AND pr.academic_year=s.academic_year
                          ORDER BY pr.id DESC LIMIT 1) AS last_prediction_status,
                         (SELECT official_outcome FROM decisions dd WHERE dd.student_id=s.id
                          AND dd.academic_year=s.academic_year) AS decision
                       FROM students s JOIN programmes p ON p.id=s.programme_id ORDER BY s.student_no""")
    for r in rows:
        _, _, errs = build_inputs(r["id"])
        r["eligible"] = not errs and r["decision"] is None and r["last_prediction_status"] not in ACTIVE
        r["issues"] = errs
    return rows
