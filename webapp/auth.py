"""Authentication (hashed passwords, lockout, session hardening) and role-based authorisation."""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from functools import wraps

from flask import (Blueprint, abort, current_app, flash, g, redirect, render_template, request, session,
                   url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from .audit import audit
from .db import execute, get_db, query

bp = Blueprint("auth", __name__)
ROLES = ("ADMIN", "REGISTRAR", "HOD", "LECTURER", "STUDENT")
_DUMMY_HASH = generate_password_hash("timing-equaliser")


def hash_password(pw: str) -> str:
    return generate_password_hash(pw)          # scrypt with per-password random salt


def password_problems(pw: str) -> list[str]:
    p = []
    if len(pw) < 10:
        p.append("at least 10 characters")
    if not any(c.isdigit() for c in pw) or not any(c.isalpha() for c in pw):
        p.append("letters and digits")
    return p


def load_user():
    """Runs before every request: reload the user from the DB (deactivation takes effect immediately)."""
    g.user = None
    uid = session.get("uid")
    if uid is None:
        return
    last = session.get("last_seen", 0)
    if time.time() - last > current_app.config["IDLE_TIMEOUT_MINUTES"] * 60:
        session.clear()
        flash("Your session expired. Please sign in again.", "warning")
        return
    user = query("""SELECT u.*, d.name AS department_name FROM users u
                    LEFT JOIN departments d ON d.id = u.department_id WHERE u.id = %s""", (uid,), one=True)
    if not user or not user["is_active"] or user["role"] != session.get("role"):
        session.clear()
        return
    session["last_seen"] = time.time()
    g.user = user


def login_required(view):
    @wraps(view)
    def wrapped(*a, **kw):
        if g.get("user") is None:
            return redirect(url_for("auth.login", next=request.path))
        return view(*a, **kw)
    return wrapped


def roles_required(*roles):
    """Backend RBAC check: unauthorised roles get HTTP 403 and an audit entry."""
    def deco(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if g.get("user") is None:
                return redirect(url_for("auth.login", next=request.path))
            if g.user["role"] not in roles:
                audit("ACCESS_DENIED", "route", request.path, commit=True, method=request.method,
                      required=list(roles))
                current_app.logger.warning("403 %s %s by %s", request.method, request.path, g.user["username"])
                abort(403)
            return view(*a, **kw)
        return wrapped
    return deco


@bp.route("/login", methods=["GET", "POST"])
def login():
    if g.get("user"):
        return redirect(url_for("main.index"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()[:40]
        password = request.form.get("password", "")
        user = query("SELECT * FROM users WHERE username = %s", (username,), one=True)
        now = datetime.now()
        if user and user["locked_until"] and user["locked_until"] > now:
            audit("LOGIN_BLOCKED_LOCKED", "user", user["id"], commit=True, username=username)
            flash("Account temporarily locked after repeated failed sign-ins. Try again later.", "error")
            return render_template("login.html"), 429
        ok = check_password_hash(user["password_hash"] if user else _DUMMY_HASH, password)
        if not user or not ok or not user["is_active"]:
            if user:
                fails = user["failed_logins"] + 1
                lock = now + timedelta(minutes=current_app.config["LOCKOUT_MINUTES"]) \
                    if fails >= current_app.config["MAX_FAILED_LOGINS"] else None
                execute("UPDATE users SET failed_logins=%s, locked_until=%s WHERE id=%s",
                        (0 if lock else fails, lock, user["id"]))
            audit("LOGIN_FAILED", "user", user["id"] if user else None, commit=True, username=username,
                  reason="inactive" if user and ok else "bad credentials")
            flash("Invalid username or password, or the account is inactive.", "error")
            return render_template("login.html"), 401
        session.clear()                                    # prevent session fixation
        session.permanent = True
        session["uid"], session["role"], session["last_seen"] = user["id"], user["role"], time.time()
        execute("UPDATE users SET failed_logins=0, locked_until=NULL, last_login_at=NOW() WHERE id=%s", (user["id"],))
        g.user = user
        audit("LOGIN_SUCCESS", "user", user["id"], commit=True)
        nxt = request.args.get("next", "")
        return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("main.index"))
    return render_template("login.html")


@bp.route("/logout", methods=["POST"])
def logout():
    if g.get("user"):
        audit("LOGOUT", "user", g.user["id"], commit=True)
    session.clear()
    flash("You have been signed out.", "success")
    return redirect(url_for("auth.login"))


@bp.route("/account/password", methods=["GET", "POST"])
@login_required
def change_password():
    if request.method == "POST":
        cur, new, rep = (request.form.get(k, "") for k in ("current", "new", "repeat"))
        if not check_password_hash(g.user["password_hash"], cur):
            flash("Current password is incorrect.", "error")
        elif new != rep:
            flash("The new passwords do not match.", "error")
        elif password_problems(new):
            flash("New password needs " + ", ".join(password_problems(new)) + ".", "error")
        else:
            execute("UPDATE users SET password_hash=%s WHERE id=%s", (hash_password(new), g.user["id"]))
            audit("PASSWORD_CHANGED", "user", g.user["id"])
            get_db().commit()
            flash("Password changed.", "success")
            return redirect(url_for("main.index"))
    return render_template("change_password.html")
