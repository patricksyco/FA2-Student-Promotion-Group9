"""Student: register for eligible modules; see own marks + official status ONLY after publication."""
from flask import Blueprint, abort, flash, g, redirect, render_template, request, url_for

from .. import db
from ..audit import audit
from ..auth import roles_required
from ..services import workflow

bp = Blueprint("student", __name__, url_prefix="/student")


def _me():
    st = db.query("""SELECT s.*, p.name AS programme FROM students s JOIN programmes p ON p.id=s.programme_id
                     WHERE s.user_id=%s""", (g.user["id"],), one=True)
    if not st:
        abort(403)
    return st


@bp.route("/")
@roles_required("STUDENT")
def dashboard():
    st = _me()
    decision = db.query("""SELECT official_outcome, approved_at, justification FROM decisions
                           WHERE student_id=%s AND academic_year=%s AND is_published=1""",
                        (st["id"], st["academic_year"]), one=True)
    marks = []
    if decision:   # only after Registrar confirmation AND Administrator approval/publication
        marks = db.query("""SELECT m.code, m.title, m.semester, m.credits, r.cat_score, r.exam_score, r.final_score
                            FROM enrollments e JOIN modules m ON m.id=e.module_id JOIN results r ON r.enrollment_id=e.id
                            WHERE e.student_id=%s AND m.academic_year=%s AND r.status='FORWARDED'
                            ORDER BY m.semester, m.code""", (st["id"], st["academic_year"]))
    regs = db.query("""SELECT m.code, m.title, m.semester, m.credits, e.registered_at FROM enrollments e
                       JOIN modules m ON m.id=e.module_id WHERE e.student_id=%s ORDER BY m.semester, m.code""", (st["id"],))
    return render_template("student/dashboard.html", st=st, decision=decision, marks=marks, regs=regs)


@bp.route("/modules")
@roles_required("STUDENT")
def modules():
    st = _me()
    mods = db.query("""SELECT m.*, u.full_name AS lecturer,
                         EXISTS(SELECT 1 FROM enrollments e WHERE e.module_id=m.id AND e.student_id=%s) AS registered
                       FROM modules m JOIN users u ON u.id=m.lecturer_id
                       WHERE m.programme_id=%s AND m.level=%s AND m.academic_year=%s ORDER BY m.semester, m.code""",
                    (st["id"], st["programme_id"], st["level"], st["academic_year"]))
    return render_template("student/modules.html", st=st, mods=mods)


@bp.route("/modules/<int:mid>/register", methods=["POST"])
@roles_required("STUDENT")
def register(mid):
    st = _me()
    mod = db.query("SELECT * FROM modules WHERE id=%s", (mid,), one=True)
    if not mod:
        abort(404)
    if (mod["programme_id"], mod["level"], mod["academic_year"]) != (st["programme_id"], st["level"], st["academic_year"]):
        audit("REGISTRATION_REJECTED", "module", mid, commit=True, reason="ineligible programme/level/year")
        flash("You are not eligible for this module (programme, level or academic year differ).", "error")
        return redirect(url_for("student.modules"))
    if db.query("SELECT 1 AS x FROM enrollments WHERE student_id=%s AND module_id=%s", (st["id"], mid), one=True):
        flash("You are already registered for this module.", "warning")
        return redirect(url_for("student.modules"))
    if workflow.decision_exists(st["id"], st["academic_year"]):
        flash("Registration is closed: the decision for this academic year is already published.", "error")
        return redirect(url_for("student.modules"))
    with db.transaction():
        eid = db.execute("INSERT INTO enrollments (student_id, module_id) VALUES (%s,%s)", (st["id"], mid))
        audit("MODULE_REGISTERED", "enrollment", eid, module=mod["code"])
        workflow.invalidate_predictions(st["id"], st["academic_year"], f"registration changed ({mod['code']} added)")
    flash(f"Registered for {mod['code']} - {mod['title']}.", "success")
    return redirect(url_for("student.modules"))
