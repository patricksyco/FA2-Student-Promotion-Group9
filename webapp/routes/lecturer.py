"""Lecturer / Module Trainer: assigned modules only; CAT (0-40) + SA (0-60) entry as DRAFT, then submit."""
from decimal import Decimal, InvalidOperation

from flask import Blueprint, abort, flash, g, redirect, render_template, request, url_for

from .. import db
from ..audit import audit
from ..auth import roles_required
from ..services import workflow

bp = Blueprint("lecturer", __name__, url_prefix="/lecturer")
EDITABLE = (None, "DRAFT", "RETURNED")


@bp.route("/")
@roles_required("LECTURER")
def dashboard():
    mods = db.query("""SELECT m.*, p.name AS programme,
                         (SELECT COUNT(*) FROM enrollments e WHERE e.module_id=m.id) AS registered,
                         (SELECT COUNT(*) FROM results r JOIN enrollments e ON e.id=r.enrollment_id
                           WHERE e.module_id=m.id AND r.status IN ('DRAFT','RETURNED')) AS open_marks,
                         (SELECT COUNT(*) FROM results r JOIN enrollments e ON e.id=r.enrollment_id
                           WHERE e.module_id=m.id AND r.status IN ('SUBMITTED','FORWARDED')) AS sent_marks
                       FROM modules m JOIN programmes p ON p.id=m.programme_id
                       WHERE m.lecturer_id=%s ORDER BY m.academic_year, m.semester, m.code""", (g.user["id"],))
    return render_template("lecturer/dashboard.html", mods=mods)


def _own_module(mid):
    mod = db.query("SELECT m.*, p.name AS programme FROM modules m JOIN programmes p ON p.id=m.programme_id WHERE m.id=%s",
                   (mid,), one=True)
    if not mod:
        abort(404)
    if mod["lecturer_id"] != g.user["id"]:           # ownership verified in the backend
        audit("ACCESS_DENIED", "module", mid, commit=True, reason="not the assigned lecturer")
        abort(403)
    return mod


@bp.route("/modules/<int:mid>")
@roles_required("LECTURER")
def module(mid):
    mod = _own_module(mid)
    roster = db.query("""SELECT e.id AS enrollment_id, s.student_no, s.full_name, r.id AS result_id, r.cat_score,
                                r.exam_score, r.final_score, r.status, r.return_reason
                         FROM enrollments e JOIN students s ON s.id=e.student_id
                         LEFT JOIN results r ON r.enrollment_id=e.id
                         WHERE e.module_id=%s ORDER BY s.student_no""", (mid,))
    return render_template("lecturer/module.html", mod=mod, roster=roster)


def _parse_mark(raw, hi):
    raw = (raw or "").strip()
    if raw == "":
        return None, None
    try:
        v = Decimal(raw)
    except InvalidOperation:
        return None, "not a number"
    if v != v.quantize(Decimal("0.1")):
        return None, "use at most one decimal place"
    if not 0 <= v <= hi:
        return None, f"must be between 0 and {hi}"
    return v, None


@bp.route("/modules/<int:mid>/marks", methods=["POST"])
@roles_required("LECTURER")
def save_marks(mid):
    mod = _own_module(mid)
    submit = request.form.get("action") == "submit"
    roster = {r["enrollment_id"]: r for r in db.query(
        """SELECT e.id AS enrollment_id, e.student_id, s.student_no, s.academic_year, r.id AS result_id,
                  r.cat_score, r.exam_score, r.status
           FROM enrollments e JOIN students s ON s.id=e.student_id LEFT JOIN results r ON r.enrollment_id=e.id
           WHERE e.module_id=%s""", (mid,))}
    errors, saved, submitted = [], 0, 0
    with db.transaction():
        for eid, row in roster.items():
            cat_raw, exam_raw = request.form.get(f"cat_{eid}"), request.form.get(f"exam_{eid}")
            if cat_raw is None and exam_raw is None:
                continue                                   # student not in this form post
            if row["status"] not in EDITABLE:
                if (cat_raw or "").strip() or (exam_raw or "").strip():
                    audit("MARK_EDIT_REFUSED", "result", row["result_id"], status=row["status"])
                    errors.append(f"{row['student_no']}: marks are {row['status']} and read-only until the HoD returns them")
                continue
            cat, e1 = _parse_mark(cat_raw, 40)
            exam, e2 = _parse_mark(exam_raw, 60)
            if e1 or e2:
                errors.append(f"{row['student_no']}: " + "; ".join(f"{n} {e}" for n, e in (("CAT", e1), ("SA", e2)) if e))
                continue
            if cat is None and exam is None and row["result_id"] is None:
                continue
            def _f(x):
                return None if x is None else float(x)
            changed = row["result_id"] is None or _f(cat) != row["cat_score"] or _f(exam) != row["exam_score"]
            new_status = "DRAFT"
            if submit:
                if cat is None or exam is None:
                    errors.append(f"{row['student_no']}: both CAT and SA are required before submission")
                else:
                    new_status = "SUBMITTED"
            if row["result_id"] is None:
                rid = db.execute("""INSERT INTO results (enrollment_id, cat_score, exam_score, status, entered_by, submitted_at)
                                    VALUES (%s,%s,%s,%s,%s,%s)""",
                                 (eid, cat, exam, new_status, g.user["id"], None))
                if new_status == "SUBMITTED":
                    db.execute("UPDATE results SET submitted_at=NOW() WHERE id=%s", (rid,))
            elif changed or new_status != row["status"]:
                rid = row["result_id"]
                db.execute("""UPDATE results SET cat_score=%s, exam_score=%s, status=%s, entered_by=%s,
                              submitted_at=IF(%s='SUBMITTED', NOW(), submitted_at) WHERE id=%s""",
                           (cat, exam, new_status, g.user["id"], new_status, rid))
            else:
                continue
            db.execute("""INSERT INTO result_changes (result_id, changed_by, old_cat, new_cat, old_exam, new_exam,
                            old_status, new_status, note) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                       (rid, g.user["id"], row["cat_score"], cat, row["exam_score"], exam, row["status"], new_status,
                        "lecturer submission" if new_status == "SUBMITTED" else "lecturer draft save"))
            if changed and row["result_id"] is not None:
                workflow.invalidate_predictions(row["student_id"], row["academic_year"],
                                                f"{mod['code']} marks changed by lecturer")
            saved += 1
            submitted += new_status == "SUBMITTED"
        if saved:
            audit("MARKS_SUBMITTED" if submit else "MARKS_SAVED_DRAFT", "module", mid, rows=saved,
                  submitted=submitted, module=mod["code"])
    if errors:
        flash("Some rows were not accepted: " + " | ".join(errors), "error")
    if saved:
        flash(f"{saved} row(s) saved" + (f", {submitted} submitted to the HoD (now read-only)." if submit else " as DRAFT."),
              "success")
    return redirect(url_for("lecturer.module", mid=mid))
