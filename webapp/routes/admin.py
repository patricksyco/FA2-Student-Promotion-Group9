"""System Administrator: users/roles, audit logs, approvals & publication, model monitoring."""
import json

from flask import Blueprint, abort, current_app, flash, g, redirect, render_template, request, url_for

from .. import db
from ..audit import audit
from ..auth import hash_password, password_problems, roles_required
from ..services import workflow

bp = Blueprint("admin", __name__, url_prefix="/admin")
STAFF_ROLES = ("ADMIN", "REGISTRAR", "HOD", "LECTURER")
OUTCOMES = ("PROMOTED", "REPEAT", "REVIEW")


@bp.route("/")
@roles_required("ADMIN")
def dashboard():
    stats = db.query("""SELECT
        (SELECT COUNT(*) FROM users WHERE is_active=1) AS active_users,
        (SELECT COUNT(*) FROM results WHERE status='FORWARDED') AS forwarded_marks,
        (SELECT COUNT(*) FROM predictions WHERE status='CONFIRMED') AS awaiting_approval,
        (SELECT COUNT(*) FROM decisions) AS published,
        (SELECT COUNT(*) FROM audit_logs WHERE action='ACCESS_DENIED') AS denied_attempts""", one=True)
    recent = db.query("SELECT * FROM audit_logs ORDER BY id DESC LIMIT 8")
    return render_template("admin/dashboard.html", stats=stats, recent=recent)


@bp.route("/users")
@roles_required("ADMIN")
def users():
    q = request.args.get("q", "").strip()
    role = request.args.get("role", "")
    sql = """SELECT u.id, u.username, u.full_name, u.role, u.is_active, u.last_login_at, d.name AS department
             FROM users u LEFT JOIN departments d ON d.id=u.department_id
             WHERE (u.username LIKE %s OR u.full_name LIKE %s) AND (%s = '' OR u.role = %s) ORDER BY u.role, u.username"""
    rows, pg = db.paginate(sql, (f"%{q}%", f"%{q}%", role, role), request.args.get("page", 1, type=int),
                           current_app.config["PAGE_SIZE"])
    depts = db.query("SELECT * FROM departments ORDER BY name")
    return render_template("admin/users.html", rows=rows, pg=pg, q=q, role=role, depts=depts, roles=STAFF_ROLES)


@bp.route("/users/create", methods=["POST"])
@roles_required("ADMIN")
def create_user():
    f = request.form
    username, full_name, role = f.get("username", "").strip(), f.get("full_name", "").strip(), f.get("role", "")
    dept = f.get("department_id", type=int)
    pw = f.get("password", "")
    errs = []
    if not username.isidentifier() or not 3 <= len(username) <= 40:
        errs.append("username must be 3-40 letters/digits/underscore")
    if not full_name:
        errs.append("full name is required")
    if role not in STAFF_ROLES:
        errs.append("staff role required (student accounts are created by the Registrar with the student record)")
    if role in ("HOD", "LECTURER") and not dept:
        errs.append("HoD and Lecturer accounts need a department")
    if password_problems(pw):
        errs.append("initial password needs " + ", ".join(password_problems(pw)))
    if db.query("SELECT 1 AS x FROM users WHERE username=%s", (username,), one=True):
        errs.append("username already exists")
    if errs:
        flash("User not created: " + "; ".join(errs) + ".", "error")
        return redirect(url_for("admin.users"))
    with db.transaction():
        uid = db.execute("""INSERT INTO users (username, full_name, role, department_id, password_hash, created_by)
                            VALUES (%s,%s,%s,%s,%s,%s)""",
                         (username, full_name, role, dept if role in ("HOD", "LECTURER") else None,
                          hash_password(pw), g.user["id"]))
        audit("USER_CREATED", "user", uid, username_created=username, role=role)
    flash(f"User '{username}' created with role {role}.", "success")
    return redirect(url_for("admin.users"))


@bp.route("/users/<int:uid>/toggle", methods=["POST"])
@roles_required("ADMIN")
def toggle_user(uid):
    u = db.query("SELECT * FROM users WHERE id=%s", (uid,), one=True)
    if not u:
        abort(404)
    if uid == g.user["id"]:
        flash("You cannot deactivate your own account.", "error")
        return redirect(url_for("admin.users"))
    new = 0 if u["is_active"] else 1
    with db.transaction():
        db.execute("UPDATE users SET is_active=%s WHERE id=%s", (new, uid))
        audit("USER_ACTIVATED" if new else "USER_DEACTIVATED", "user", uid, username_changed=u["username"])
    flash(f"User '{u['username']}' {'activated' if new else 'deactivated'}.", "success")
    return redirect(url_for("admin.users"))


@bp.route("/audit")
@roles_required("ADMIN")
def audit_logs():
    action, user = request.args.get("action", ""), request.args.get("user", "").strip()
    sql = """SELECT * FROM audit_logs WHERE (%s='' OR action=%s) AND (%s='' OR username LIKE %s) ORDER BY id DESC"""
    rows, pg = db.paginate(sql, (action, action, user, f"%{user}%"), request.args.get("page", 1, type=int), 25)
    actions = [r["action"] for r in db.query("SELECT DISTINCT action FROM audit_logs ORDER BY action")]
    return render_template("admin/audit.html", rows=rows, pg=pg, action=action, user=user, actions=actions)


@bp.route("/approvals")
@roles_required("ADMIN")
def approvals():
    rows = db.query("""SELECT pr.*, s.student_no, s.full_name, c.full_name AS confirmed_by_name,
                              (SELECT note FROM reviews WHERE prediction_id=pr.id AND action='CONFIRM'
                               ORDER BY id DESC LIMIT 1) AS registrar_note
                       FROM predictions pr JOIN students s ON s.id=pr.student_id
                       LEFT JOIN users c ON c.id=pr.confirmed_by
                       WHERE pr.status IN ('CONFIRMED','PENDING_CONFIRMATION') ORDER BY pr.status, pr.id""")
    decisions = db.query("""SELECT d.*, s.student_no, s.full_name, u.full_name AS approved_by_name
                            FROM decisions d JOIN students s ON s.id=d.student_id JOIN users u ON u.id=d.approved_by
                            ORDER BY d.id DESC""")
    return render_template("admin/approvals.html", rows=rows, decisions=decisions, outcomes=OUTCOMES)


@bp.route("/approvals/<int:pid>", methods=["POST"])
@roles_required("ADMIN")
def decide(pid):
    p = db.query("SELECT * FROM predictions WHERE id=%s", (pid,), one=True)
    if not p:
        abort(404)
    action = request.form.get("action")
    note = request.form.get("note", "").strip()
    outcome = request.form.get("official_outcome", "")
    if p["status"] != "CONFIRMED":
        audit("APPROVAL_REJECTED_NOT_CONFIRMED", "prediction", pid, status=p["status"], commit=True)
        flash(f"Refused: prediction #{pid} is {p['status']}. The Administrator can only act on "
              "Registrar-CONFIRMED predictions (no bypass, even for Admin-run predictions).", "error")
        return redirect(url_for("admin.approvals")), 303
    if len(note) < 10:
        flash("A documented regulation/decision justification (at least 10 characters) is required.", "error")
        return redirect(url_for("admin.approvals"))
    ok, reason = workflow.still_current(p)
    if not ok:
        flash(f"Prediction #{pid} is now STALE ({reason}). It must be re-run and re-confirmed.", "error")
        return redirect(url_for("admin.approvals"))
    if action == "approve":
        if outcome not in OUTCOMES:
            flash("Choose the official outcome.", "error")
            return redirect(url_for("admin.approvals"))
        with db.transaction():
            db.execute("UPDATE predictions SET status='APPROVED' WHERE id=%s AND status='CONFIRMED'", (pid,))
            db.execute("""INSERT INTO reviews (prediction_id, reviewer_id, reviewer_role, action, note)
                          VALUES (%s,%s,'ADMIN','APPROVE',%s)""", (pid, g.user["id"], note))
            did = db.execute("""INSERT INTO decisions (student_id, academic_year, prediction_id, official_outcome,
                                  justification, approved_by) VALUES (%s,%s,%s,%s,%s,%s)""",
                             (p["student_id"], p["academic_year"], pid, outcome, note, g.user["id"]))
            audit("DECISION_APPROVED_PUBLISHED", "decision", did, prediction=pid, outcome=outcome,
                  model_label=p["predicted_label"], overridden=outcome != p["predicted_label"])
        flash(f"Official decision {outcome} approved and published to the student.", "success")
    elif action == "return":
        with db.transaction():
            db.execute("UPDATE predictions SET status='RETURNED' WHERE id=%s", (pid,))
            db.execute("""INSERT INTO reviews (prediction_id, reviewer_id, reviewer_role, action, note)
                          VALUES (%s,%s,'ADMIN','RETURN_TO_REGISTRAR',%s)""", (pid, g.user["id"], note))
            audit("PREDICTION_RETURNED_BY_ADMIN", "prediction", pid, reason=note)
        flash(f"Prediction #{pid} returned to the Registrar.", "success")
    else:
        abort(400)
    return redirect(url_for("admin.approvals"))


@bp.route("/monitoring")
@roles_required("ADMIN")
def monitoring():
    svc = current_app.extensions["model_service"]
    preds = db.query("SELECT input_snapshot, predicted_label FROM predictions ORDER BY id DESC LIMIT 500")
    drift, dist = [], {}
    if svc.reference and preds:
        snaps = [json.loads(p["input_snapshot"]) for p in preds]
        for feat, ref in svc.reference["features"].items():
            vals = [s["inputs"].get(feat, s.get("engineered", {}).get(feat)) for s in snaps]
            vals = [float(v) for v in vals if v is not None]
            if vals:
                mean = sum(vals) / len(vals)
                z = abs(mean - ref["mean"]) / (ref["std"] or 1)
                drift.append({"feature": feat, "train_mean": ref["mean"], "live_mean": mean, "shift_sd": z,
                              "flag": z > 0.5})
        for p in preds:
            dist[p["predicted_label"]] = dist.get(p["predicted_label"], 0) + 1
    return render_template("admin/monitoring.html", meta=svc.meta, status=svc.status(), drift=drift,
                           dist=dist, n=len(preds), ref=svc.reference)
