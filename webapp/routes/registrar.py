"""Registrar / Academic Officer: student records, validated year summaries, rosters, confirmation."""
import re

from flask import Blueprint, abort, flash, g, redirect, render_template, request, url_for

from .. import db
from ..audit import audit
from ..auth import hash_password, password_problems, roles_required
from ..services import workflow

bp = Blueprint("registrar", __name__, url_prefix="/registrar")
YEAR_RE = re.compile(r"^(\d{4})/(\d{4})$")


@bp.route("/")
@roles_required("REGISTRAR")
def dashboard():
    stats = db.query("""SELECT (SELECT COUNT(*) FROM students) AS students,
        (SELECT COUNT(*) FROM results WHERE status='FORWARDED') AS forwarded,
        (SELECT COUNT(*) FROM predictions WHERE status='PENDING_CONFIRMATION') AS to_confirm,
        (SELECT COUNT(*) FROM predictions WHERE status='RETURNED') AS returned,
        (SELECT COUNT(*) FROM year_summaries) AS summaries""", one=True)
    return render_template("registrar/dashboard.html", stats=stats)


@bp.route("/students", methods=["GET", "POST"])
@roles_required("REGISTRAR")
def students():
    if request.method == "POST":
        f = request.form
        sno, name = f.get("student_no", "").strip().upper(), f.get("full_name", "").strip()
        prog, level, year = f.get("programme_id", type=int), f.get("level", type=int), f.get("academic_year", "").strip()
        username, pw = f.get("username", "").strip(), f.get("password", "")
        errs = []
        if not re.fullmatch(r"\d{2}RP\d{5}", sno):
            errs.append("student number must look like 26RP90001")
        if not name:
            errs.append("full name required")
        if level not in (5, 6, 7):
            errs.append("level must be 5, 6 or 7")
        m = YEAR_RE.match(year)
        if not m or int(m.group(2)) != int(m.group(1)) + 1:
            errs.append("academic year must be like 2025/2026")
        if not db.query("SELECT 1 AS x FROM programmes WHERE id=%s", (prog,), one=True):
            errs.append("programme required")
        if not username.isidentifier():
            errs.append("valid login username required")
        if password_problems(pw):
            errs.append("initial password needs " + ", ".join(password_problems(pw)))
        if db.query("SELECT 1 AS x FROM students WHERE student_no=%s", (sno,), one=True):
            errs.append("student number already exists (identifiers are unique)")
        if db.query("SELECT 1 AS x FROM users WHERE username=%s", (username,), one=True):
            errs.append("username already exists")
        if errs:
            flash("Student not created: " + "; ".join(errs) + ".", "error")
        else:
            with db.transaction():
                uid = db.execute("""INSERT INTO users (username, full_name, role, password_hash, created_by)
                                    VALUES (%s,%s,'STUDENT',%s,%s)""", (username, name, hash_password(pw), g.user["id"]))
                sid = db.execute("""INSERT INTO students (student_no, user_id, full_name, programme_id, level,
                                     academic_year, created_by) VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                                 (sno, uid, name, prog, level, year, g.user["id"]))
                audit("STUDENT_CREATED", "student", sid, student_no=sno, login=username)
            flash(f"Student {sno} created with login '{username}'.", "success")
            return redirect(url_for("registrar.students"))
    q = request.args.get("q", "").strip()
    rows, pg = db.paginate("""SELECT s.*, p.name AS programme, u.username,
                                (SELECT COUNT(*) FROM enrollments e WHERE e.student_id=s.id) AS registrations,
                                ys.attendance, ys.reassessment_modules, ys.previous_repeats
                              FROM students s JOIN programmes p ON p.id=s.programme_id
                              LEFT JOIN users u ON u.id=s.user_id
                              LEFT JOIN year_summaries ys ON ys.student_id=s.id AND ys.academic_year=s.academic_year
                              WHERE s.student_no LIKE %s OR s.full_name LIKE %s ORDER BY s.student_no""",
                           (f"%{q}%", f"%{q}%"), request.args.get("page", 1, type=int), 15)
    progs = db.query("SELECT * FROM programmes ORDER BY name")
    return render_template("registrar/students.html", rows=rows, pg=pg, q=q, progs=progs)


@bp.route("/students/<int:sid>/summary", methods=["GET", "POST"])
@roles_required("REGISTRAR")
def summary(sid):
    st = workflow.student_row(sid)
    if not st:
        abort(404)
    cur = db.query("SELECT * FROM year_summaries WHERE student_id=%s AND academic_year=%s",
                   (sid, st["academic_year"]), one=True)
    if request.method == "POST":
        f = request.form
        errs = []
        try:
            att = float(f.get("attendance", ""))
            if not 0 <= att <= 100:
                errs.append("attendance must be within 0-100")
        except ValueError:
            errs.append("attendance is required (never estimated)")
        vals = {}
        for k in ("reassessment_modules", "previous_repeats"):
            v = f.get(k, "")
            if not v.isdigit():
                errs.append(f"{k.replace('_', ' ')} must be a whole number >= 0")
            else:
                vals[k] = int(v)
        note = f.get("evidence_note", "").strip()
        if len(note) < 5:
            errs.append("verification evidence (source document) is required")
        if decision_published := workflow.decision_exists(sid, st["academic_year"]):
            errs.append("an official decision is already published; corrections go through the appeal process")
        if errs:
            flash("Summary not saved: " + "; ".join(errs) + ".", "error")
        else:
            with db.transaction():
                db.execute("""INSERT INTO year_summaries (student_id, academic_year, attendance, reassessment_modules,
                                previous_repeats, evidence_note, verified_by) VALUES (%s,%s,%s,%s,%s,%s,%s)
                              ON DUPLICATE KEY UPDATE attendance=VALUES(attendance),
                                reassessment_modules=VALUES(reassessment_modules), previous_repeats=VALUES(previous_repeats),
                                evidence_note=VALUES(evidence_note), verified_by=VALUES(verified_by), verified_at=NOW()""",
                           (sid, st["academic_year"], att, vals["reassessment_modules"], vals["previous_repeats"],
                            note, g.user["id"]))
                audit("YEAR_SUMMARY_SAVED", "student", sid, attendance=att, **vals,
                      previous={k: cur[k] for k in ("attendance", "reassessment_modules", "previous_repeats")} if cur else None)
                if cur:
                    workflow.invalidate_predictions(sid, st["academic_year"], "Registrar changed the year summary")
            flash("Validated year summary saved.", "success")
            return redirect(url_for("registrar.students"))
    return render_template("registrar/summary.html", st=st, cur=cur)


@bp.route("/rosters")
@roles_required("REGISTRAR", "ADMIN")
def rosters():
    mods = db.query("""SELECT m.*, p.name AS programme, u.full_name AS lecturer,
                         (SELECT COUNT(*) FROM enrollments e WHERE e.module_id=m.id) AS registered
                       FROM modules m JOIN programmes p ON p.id=m.programme_id JOIN users u ON u.id=m.lecturer_id
                       ORDER BY m.academic_year, p.name, m.level, m.semester, m.code""")
    mid = request.args.get("module_id", type=int)
    roster = db.query("""SELECT s.student_no, s.full_name, e.registered_at, r.status, r.final_score
                         FROM enrollments e JOIN students s ON s.id=e.student_id
                         LEFT JOIN results r ON r.enrollment_id=e.id WHERE e.module_id=%s ORDER BY s.student_no""",
                      (mid,)) if mid else []
    return render_template("registrar/rosters.html", mods=mods, roster=roster, mid=mid)


@bp.route("/confirmations")
@roles_required("REGISTRAR")
def confirmations():
    rows = db.query("""SELECT pr.*, s.student_no, s.full_name, u.full_name AS run_by_name, u.role AS run_by_role
                       FROM predictions pr JOIN students s ON s.id=pr.student_id JOIN users u ON u.id=pr.run_by
                       WHERE pr.status IN ('PENDING_CONFIRMATION','RETURNED') ORDER BY pr.status, pr.id""")
    return render_template("registrar/confirmations.html", rows=rows)


@bp.route("/confirmations/<int:pid>", methods=["POST"])
@roles_required("REGISTRAR")
def confirm(pid):
    p = db.query("SELECT * FROM predictions WHERE id=%s", (pid,), one=True)
    if not p:
        abort(404)
    action, note = request.form.get("action"), request.form.get("note", "").strip()
    if p["status"] != "PENDING_CONFIRMATION":
        flash(f"Prediction #{pid} is {p['status']} and cannot be reviewed.", "error")
        return redirect(url_for("registrar.confirmations"))
    if len(note) < 10:
        flash("Verification evidence / reason (at least 10 characters) is required.", "error")
        return redirect(url_for("registrar.confirmations"))
    ok, reason = workflow.still_current(p)
    if not ok:
        flash(f"Prediction #{pid} became STALE ({reason}). Re-run it after the corrections.", "error")
        return redirect(url_for("registrar.confirmations"))
    with db.transaction():
        if action == "confirm":
            db.execute("""UPDATE predictions SET status='CONFIRMED', confirmed_by=%s, confirmed_at=NOW()
                          WHERE id=%s AND status='PENDING_CONFIRMATION'""", (g.user["id"], pid))
            db.execute("""INSERT INTO reviews (prediction_id, reviewer_id, reviewer_role, action, note)
                          VALUES (%s,%s,'REGISTRAR','CONFIRM',%s)""", (pid, g.user["id"], note))
            audit("PREDICTION_CONFIRMED", "prediction", pid, evidence=note)
            msg = f"Prediction #{pid} confirmed. It now awaits Administrator approval (not yet published)."
        elif action == "return":
            db.execute("UPDATE predictions SET status='RETURNED' WHERE id=%s", (pid,))
            db.execute("""INSERT INTO reviews (prediction_id, reviewer_id, reviewer_role, action, note)
                          VALUES (%s,%s,'REGISTRAR','RETURN',%s)""", (pid, g.user["id"], note))
            audit("PREDICTION_RETURNED_BY_REGISTRAR", "prediction", pid, reason=note)
            msg = f"Prediction #{pid} returned with reason."
        else:
            abort(400)
    flash(msg, "success")
    return redirect(url_for("registrar.confirmations"))
