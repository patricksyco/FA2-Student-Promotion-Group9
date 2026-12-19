"""Audit logging of every state transition, login event and denied access."""
import json

from flask import g, request

from .db import execute, get_db


def audit(action: str, entity: str | None = None, entity_id=None, commit: bool = False, **details):
    u = g.get("user")
    execute("""INSERT INTO audit_logs (user_id, username, role, action, entity, entity_id, details, ip_address)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
            (u["id"] if u else None, u["username"] if u else details.pop("username", None),
             u["role"] if u else None, action, entity, None if entity_id is None else str(entity_id),
             json.dumps(details, default=str) if details else None,
             request.remote_addr if request else None))
    if commit:
        get_db().commit()
