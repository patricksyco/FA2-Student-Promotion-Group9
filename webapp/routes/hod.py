"""Head of Department: departmental modules (create/assign lecturer) and verification of submitted marks."""
import re

from flask import Blueprint, abort, flash, g, redirect, render_template, request, url_for

from .. import db
from ..audit import audit
from ..auth import roles_required
from ..services import workflow

bp = Blueprint("hod", __name__, url_prefix="/hod")


def _dept():
    return g.user["department_id"]


@bp.route("/")
@roles_required("HOD")
def dashboard():
    stats = db.query("""SELECT
        (SELECT COUNT(*) FROM modules WHERE department_id=%s) AS modules,
        (SELECT COUNT(*) FROM results r JOIN enrollments e ON e.id=r.enrollment_id JOIN modules m ON m.id=e.module_id
          WHERE m.department_id=%s AND r.status='SUBMITTED') AS to_verify,
        (SELECT COUNT(*) FROM results r JOIN enrollments e ON e.id=r.enrollment_id JOIN modules m ON m.id=e.module_id
          WHERE m.department_id=%s AND r.status='FORWARDED') AS forwarded,
        (SELECT COUNT(*) FROM results r JOIN enrollments e ON e.id=r.enrollment_id JOIN modules m ON m.id=e.module_id
          WHERE m.department_id=%s AND r.status='RETURNED') AS returned""", (_dept(),) * 4, one=True)
    return render_template("hod/dashboard.html", stats=stats)


@bp.route("/modules")
@roles_required("HOD")
def modules():
    mods = db.query("""SELECT m.*, p.name AS programme, u.full_name AS lecturer,
                         (SELECT COUNT(*) FROM enrollments e WHERE e.module_id=m.id) AS registered
                       FROM modules m JOIN programmes p ON p.id=m.programme_id JOIN users u ON u.id=m.lecturer_id
                       WHERE m.department_id=%s ORDER BY m.academic_year, m.level, m.semester, m.code""", (_dept(),))
    return render_template("hod/modules.html", mods=mods, **_form_lists())


def _form_lists():
    return {"progs": db.query("SELECT * FROM programmes WHERE department_id=%s ORDER BY name", (_dept(),)),
            "lecturers": db.query("""SELECT id, full_name FROM users WHERE role='LECTURER' AND is_active=1
                                     AND department_id=%s ORDER BY full_name""", (_dept(),))}


def _validate_module(f, creating=True):
    errs, v = [], {}
    v["code"] = f.get("code", "").strip().upper()
    v["title"] = f.get("title", "").strip()
    if creating and not re.fullmatch(r"[A-Z]{3,6}\d{3}[A-Z0-9]{0,3}", v["code"]):
        errs.append("code must look like ITLDB701")
    if not v["title"]:
        errs.append("title required")
    for k, lo, hi in (("credits", 1, 60), ("level", 5, 7), ("semester", 1, 2)):
        x = f.get(k, type=int)
        if x is None or not lo <= x <= hi:
            errs.append(f"{k} must be between {lo} and {hi}")
        v[k] = x
    v["academic_year"] = f.get("academic_year", "").strip()
    m = re.fullmatch(r"(\d{4})/(\d{4})", v["academic_year"])
    if not m or int(m.group(2)) != int(m.group(1)) + 1:
        errs.append("academic year must be like 2025/2026")
    v["programme_id"] = f.get("programme_id", type=int)
    v["lecturer_id"] = f.get("lecturer_id", type=int)
    if not db.query("SELECT 1 AS x FROM programmes WHERE id=%s AND department_id=%s", (v["programme_id"], _dept()), one=True):
        errs.append("programme must belong to your department")
    if not db.query("""SELECT 1 AS x FROM users WHERE id=%s AND role='LECTURER' AND is_active=1 AND department_id=%s""",
                    (v["lecturer_id"], _dept()), one=True):
        errs.append("assigned lecturer must be an active lecturer of your department")
    v["is_core"] = 1 if f.get("is_core") else 0
    v["is_compulsory"] = 1 if f.get("is_compulsory") else 0
    return v, errs


@bp.route("/modules/new", methods=["POST"])
@roles_required("HOD")                       # lecturers/others receive 403: only HoD creates modules
def create_module():
    v, errs = _validate_module(request.form)
    if db.query("SELECT 1 AS x FROM modules WHERE code=%s AND academic_year=%s", (v["code"], v["academic_year"]), one=True):
        errs.append("module code already exists for that academic year")
    if errs:
        flash("Module not created: " + "; ".join(errs) + ".", "error")
        return redirect(url_for("hod.modules"))
    with db.transaction():
        mid = db.execute("""INSERT INTO modules (code, title, credits, level, academic_year, semester, programme_id,
                              department_id, is_core, is_compulsory, lecturer_id, created_by)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                         (v["code"], v["title"], v["credits"], v["level"], v["academic_year"], v["semester"],
                          v["programme_id"], _dept(), v["is_core"], v["is_compulsory"], v["lecturer_id"], g.user["id"]))
        audit("MODULE_CREATED", "module", mid, code=v["code"], lecturer_id=v["lecturer_id"])
    flash(f"Module {v['code']} created and assigned.", "success")
    return redirect(url_for("hod.modules"))


@bp.route("/modules/<int:mid>/edit", methods=["GET", "POST"])
@roles_required("HOD")
def edit_module(mid):
    mod = db.query("SELECT * FROM modules WHERE id=%s", (mid,), one=True)
    if not mod:
        abort(404)
    if mod["department_id"] != _dept():
        audit("ACCESS_DENIED", "module", mid, commit=True, reason="module of another department")
        abort(403)
    if request.method == "POST":
        f = request.form.copy()
        f["code"] = mod["code"]
        v, errs = _validate_module(f, creating=False)
        has_marks = db.query("""SELECT COUNT(*) AS n FROM results r JOIN enrollments e ON e.id=r.enrollment_id
                                WHERE e.module_id=%s""", (mid,), one=True)["n"]
        structural = any(v[k] != mod[k] for k in ("credits", "level", "academic_year", "semester", "programme_id",
                                                  "is_core", "is_compulsory"))
        if has_marks and structural:
            errs.append("credits/level/year/semester/programme/core flags cannot change after marks exist")
        if errs:
            flash("Module not updated: " + "; ".join(errs) + ".", "error")
        else:
            with db.transaction():
                db.execute("""UPDATE modules SET title=%s, credits=%s, level=%s, academic_year=%s, semester=%s,
                              programme_id=%s, is_core=%s, is_compulsory=%s, lecturer_id=%s WHERE id=%s""",
                           (v["title"], v["credits"], v["level"], v["academic_year"], v["semester"], v["programme_id"],
                            v["is_core"], v["is_compulsory"], v["lecturer_id"], mid))
                audit("MODULE_UPDATED", "module", mid, before={k: mod[k] for k in ("title", "credits", "lecturer_id")},
                      after={k: v[k] for k in ("title", "credits", "lecturer_id")})
                if structural:   # curriculum changed -> affected students' predictions are stale
                    for s in db.query("""SELECT DISTINCT s.id, s.academic_year FROM students s
                                         WHERE s.programme_id IN (%s,%s)""", (mod["programme_id"], v["programme_id"])):
                        workflow.invalidate_predictions(s["id"], s["academic_year"], f"curriculum module {mod['code']} changed")
            flash("Module updated.", "success")
            return redirect(url_for("hod.modules"))
    return render_template("hod/edit_module.html", mod=mod, **_form_lists())


@bp.route("/review")
@roles_required("HOD")
def review():
    status = request.args.get("status", "SUBMITTED")
    if status not in ("SUBMITTED", "FORWARDED", "RETURNED", "DRAFT"):
        status = "SUBMITTED"
    rows = db.query("""SELECT r.*, s.student_no, s.full_name, m.code, m.title, u.full_name AS lecturer
                       FROM results r JOIN enrollments e ON e.id=r.enrollment_id JOIN students s ON s.id=e.student_id
                       JOIN modules m ON m.id=e.module_id JOIN users u ON u.id=m.lecturer_id
                       WHERE m.department_id=%s AND r.status=%s ORDER BY m.code, s.student_no""", (_dept(), status))
    return render_template("hod/review.html", rows=rows, status=status)


def _dept_result(rid):
    r = db.query("""SELECT r.*, m.department_id, m.code, e.student_id, s.academic_year, s.student_no
                    FROM results r JOIN enrollments e ON e.id=r.enrollment_id JOIN modules m ON m.id=e.module_id
                    JOIN students s ON s.id=e.student_id WHERE r.id=%s""", (rid,), one=True)
    if not r:
        abort(404)
    if r["department_id"] != _dept():
        audit("ACCESS_DENIED", "result", rid, commit=True, reason="result outside HoD department")
        abort(403)
    return r


@bp.route("/results/<int:rid>/forward", methods=["POST"])
@roles_required("HOD")
def forward(rid):
    r = _dept_result(rid)
    if r["status"] != "SUBMITTED":
        audit("FORWARD_REFUSED", "result", rid, commit=True, status=r["status"])
        flash(f"Only SUBMITTED marks can be forwarded ({r['student_no']} {r['code']} is {r['status']}).", "error")
        return redirect(url_for("hod.review"))
    with db.transaction():
        db.execute("""UPDATE results SET status='FORWARDED', forwarded_by=%s, forwarded_at=NOW()
                      WHERE id=%s AND status='SUBMITTED'""", (g.user["id"], rid))
        db.execute("""INSERT INTO result_changes (result_id, changed_by, old_cat, new_cat, old_exam, new_exam,
                        old_status, new_status, note) VALUES (%s,%s,%s,%s,%s,%s,'SUBMITTED','FORWARDED',%s)""",
                   (rid, g.user["id"], r["cat_score"], r["cat_score"], r["exam_score"], r["exam_score"],
                    "verified against official mark sheet; forwarded to Registrar and Administrator"))
        audit("MARKS_FORWARDED", "result", rid, student=r["student_no"], module=r["code"],
              to=["REGISTRAR", "ADMIN"])
    flash(f"{r['student_no']} {r['code']} forwarded to the Registrar and the Administrator.", "success")
    return redirect(url_for("hod.review"))


@bp.route("/results/<int:rid>/return", methods=["POST"])
@roles_required("HOD")
def return_marks(rid):
    r = _dept_result(rid)
    reason = request.form.get("reason", "").strip()
    if r["status"] not in ("SUBMITTED", "FORWARDED"):
        flash("Only submitted or forwarded marks can be returned.", "error")
        return redirect(url_for("hod.review"))
    if workflow.decision_exists(r["student_id"], r["academic_year"]):
        flash("An official decision is already published; corrections require the appeal procedure.", "error")
        return redirect(url_for("hod.review"))
    if len(reason) < 5:
        flash("A correction reason is mandatory when returning marks.", "error")
        return redirect(url_for("hod.review", status=r["status"]))
    with db.transaction():
        db.execute("""UPDATE results SET status='RETURNED', returned_by=%s, returned_at=NOW(), return_reason=%s,
                      forwarded_by=NULL, forwarded_at=NULL WHERE id=%s""", (g.user["id"], reason, rid))
        db.execute("""INSERT INTO result_changes (result_id, changed_by, old_cat, new_cat, old_exam, new_exam,
                        old_status, new_status, note) VALUES (%s,%s,%s,%s,%s,%s,%s,'RETURNED',%s)""",
                   (rid, g.user["id"], r["cat_score"], r["cat_score"], r["exam_score"], r["exam_score"],
                    r["status"], reason))
        audit("MARKS_RETURNED", "result", rid, student=r["student_no"], module=r["code"], reason=reason)
        workflow.invalidate_predictions(r["student_id"], r["academic_year"], f"{r['code']} marks returned to lecturer")
    flash(f"{r['student_no']} {r['code']} returned to the lecturer for correction.", "success")
    return redirect(url_for("hod.review"))
