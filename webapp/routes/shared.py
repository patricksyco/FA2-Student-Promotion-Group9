"""Screens shared by Registrar and Administrator: forwarded marks, prediction runs, prediction detail."""
import json

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for

from .. import db
from ..auth import roles_required
from ..services import workflow

bp = Blueprint("shared", __name__, url_prefix="/review")


@bp.route("/forwarded")
@roles_required("REGISTRAR", "ADMIN")
def forwarded():
    q = request.args.get("q", "").strip()
    sql = """SELECT s.student_no, s.full_name, m.code, m.title, m.semester, m.credits, r.cat_score, r.exam_score,
                    r.final_score, r.forwarded_at, f.full_name AS forwarded_by, d.name AS department
             FROM results r JOIN enrollments e ON e.id=r.enrollment_id JOIN students s ON s.id=e.student_id
             JOIN modules m ON m.id=e.module_id JOIN departments d ON d.id=m.department_id
             JOIN users f ON f.id=r.forwarded_by
             WHERE r.status='FORWARDED' AND (s.student_no LIKE %s OR m.code LIKE %s OR s.full_name LIKE %s)
             ORDER BY s.student_no, m.semester, m.code"""
    like = f"%{q}%"
    rows, pg = db.paginate(sql, (like, like, like), request.args.get("page", 1, type=int), 25)
    return render_template("shared/forwarded.html", rows=rows, pg=pg, q=q)


@bp.route("/predictions", methods=["GET", "POST"])
@roles_required("REGISTRAR", "ADMIN")
def predictions():
    outcomes = None
    if request.method == "POST":
        ids = [int(i) for i in request.form.getlist("student_ids") if i.isdigit()]
        if not ids:
            flash("Select at least one student.", "warning")
        else:
            outcomes = [workflow.run_prediction(i) for i in ids]
            ok = sum(o["ok"] for o in outcomes)
            flash(f"Batch finished: {ok} prediction(s) created, {len(outcomes) - ok} skipped/blocked.",
                  "success" if ok else "warning")
    rows = workflow.eligibility_overview()
    preds = db.query("""SELECT pr.*, s.student_no, s.full_name, u.full_name AS run_by_name
                        FROM predictions pr JOIN students s ON s.id=pr.student_id JOIN users u ON u.id=pr.run_by
                        ORDER BY pr.id DESC LIMIT 50""")
    return render_template("shared/predictions.html", rows=rows, outcomes=outcomes, preds=preds)


@bp.route("/predictions/<int:pid>")
@roles_required("REGISTRAR", "ADMIN")
def prediction_detail(pid):
    p = db.query("""SELECT pr.*, s.student_no, s.full_name, u.full_name AS run_by_name,
                           c.full_name AS confirmed_by_name
                    FROM predictions pr JOIN students s ON s.id=pr.student_id JOIN users u ON u.id=pr.run_by
                    LEFT JOIN users c ON c.id=pr.confirmed_by WHERE pr.id=%s""", (pid,), one=True)
    if not p:
        abort(404)
    p["snapshot"] = json.loads(p["input_snapshot"])
    reviews = db.query("""SELECT rv.*, u.full_name FROM reviews rv JOIN users u ON u.id=rv.reviewer_id
                          WHERE rv.prediction_id=%s ORDER BY rv.id""", (pid,))
    decision = db.query("SELECT * FROM decisions WHERE prediction_id=%s", (pid,), one=True)
    return render_template("shared/prediction_detail.html", p=p, reviews=reviews, decision=decision)
