"""Student Promotion Decision-Support web application (Flask, MySQL deployment DB, five roles)."""
from __future__ import annotations

import logging
import os
from datetime import timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path

from flask import Flask, g, render_template, request
from flask_wtf.csrf import CSRFError, CSRFProtect

from ml.config import ROOT, settings

csrf = CSRFProtect()


def _configure_logging(app: Flask):
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    handler = RotatingFileHandler(log_dir / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.setLevel(logging.INFO)
    app.logger.addHandler(handler)
    app.logger.setLevel(logging.INFO)


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, instance_path=str(ROOT / "instance"))
    app.config.update(
        SECRET_KEY=settings.secret_key,
        DEPLOY_DB=settings.deploy_db,
        DB_USER=os.environ.get("APP_DB_USER", settings.user),
        DB_PASSWORD=os.environ.get("APP_DB_PASSWORD", settings.password),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "0") == "1",  # set 1 behind HTTPS
        SESSION_COOKIE_NAME="sp_session",
        PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
        IDLE_TIMEOUT_MINUTES=20,
        MAX_CONTENT_LENGTH=512 * 1024,
        WTF_CSRF_TIME_LIMIT=3600,
        MAX_FAILED_LOGINS=5,
        LOCKOUT_MINUTES=15,
        PAGE_SIZE=15,
    )
    if test_config:
        app.config.update(test_config)
    if not app.config["SECRET_KEY"] or app.config["SECRET_KEY"].startswith("change-me"):
        raise RuntimeError("FLASK_SECRET_KEY is not set in .env (use a long random value)")
    if app.config["DEPLOY_DB"] == settings.train_db:
        raise RuntimeError("The web application must never use the training database")

    _configure_logging(app)
    csrf.init_app(app)

    from . import db
    db.init_app(app)

    from .services.model_service import ModelService
    app.extensions["model_service"] = ModelService.load(app.logger)   # validated at start-up

    from .auth import bp as auth_bp, load_user
    from .routes.main import bp as main_bp
    from .routes.admin import bp as admin_bp
    from .routes.registrar import bp as registrar_bp
    from .routes.hod import bp as hod_bp
    from .routes.lecturer import bp as lecturer_bp
    from .routes.student import bp as student_bp
    from .routes.shared import bp as shared_bp
    for b in (auth_bp, main_bp, admin_bp, registrar_bp, hod_bp, lecturer_bp, student_bp, shared_bp):
        app.register_blueprint(b)
    app.before_request(load_user)

    @app.after_request
    def security_headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; style-src 'self'; "
                                                   "script-src 'self'; form-action 'self'; frame-ancestors 'none'")
        if request.endpoint and request.endpoint != "static":
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.errorhandler(CSRFError)
    def csrf_error(e):
        return render_template("errors/error.html", code=400, title="Security check failed",
                               message="The form expired or the CSRF token is missing. Reload the page and try again."), 400

    @app.errorhandler(403)
    def forbidden(e):
        return render_template("errors/error.html", code=403, title="Access denied",
                               message="Your role is not authorised to perform this action. The attempt was logged."), 403

    @app.errorhandler(404)
    def not_found(e):
        return render_template("errors/error.html", code=404, title="Not found",
                               message="The page or record does not exist."), 404

    @app.errorhandler(500)
    def server_error(e):
        app.logger.exception("server error")
        return render_template("errors/error.html", code=500, title="Server error",
                               message="Something went wrong. The error was logged."), 500

    @app.context_processor
    def inject():
        return {"current_user": g.get("user"), "model_status": app.extensions["model_service"].status()}

    return app
