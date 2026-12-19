from flask import Blueprint, g, redirect, url_for

from ..auth import login_required

bp = Blueprint("main", __name__)
HOME = {"ADMIN": "admin.dashboard", "REGISTRAR": "registrar.dashboard", "HOD": "hod.dashboard",
        "LECTURER": "lecturer.dashboard", "STUDENT": "student.dashboard"}


@bp.route("/")
@login_required
def index():
    return redirect(url_for(HOME[g.user["role"]]))
