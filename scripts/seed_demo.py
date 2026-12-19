"""Seed SYNTHETIC demonstration data into the deployment database (idempotent, never deletes).

    python scripts/seed_demo.py                       # users, departments, programmes, students
    python scripts/seed_demo.py --with-sample-marks   # + IT level-6 curriculum, registrations, forwarded marks

Initial passwords are random and written ONLY to instance/demo_credentials.json (git-ignored).
No row of the (dirty) training database is copied here.
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from werkzeug.security import generate_password_hash  # noqa: E402

from ml.config import settings  # noqa: E402
from ml.db import connect  # noqa: E402

DEPARTMENTS = [("ICT", "Information & Communication Technology"), ("CIV", "Civil Engineering"),
               ("EME", "Electrical & Mechanical Engineering")]
PROGRAMMES = [("Information Technology", "ICT"), ("Software Engineering", "ICT"), ("Civil Engineering", "CIV"),
              ("Electrical Engineering", "EME"), ("Mechanical Engineering", "EME")]
STAFF = [("admin", "Alice Uwase (System Administrator)", "ADMIN", None),
         ("registrar", "Jean Habimana (Registrar)", "REGISTRAR", None),
         ("hod_ict", "Dr. Grace Mukamana (HoD ICT)", "HOD", "ICT"),
         ("hod_civil", "Eng. Paul Nkurunziza (HoD Civil)", "HOD", "CIV"),
         ("lect_ict1", "Eric Ndayisaba (Lecturer ICT)", "LECTURER", "ICT"),
         ("lect_ict2", "Diane Ingabire (Lecturer ICT)", "LECTURER", "ICT"),
         ("lect_civil", "Samuel Mugabo (Lecturer Civil)", "LECTURER", "CIV")]
STUDENTS = [("26RP90001", "Demo Student One", "Information Technology", "stu90001"),
            ("26RP90002", "Demo Student Two", "Information Technology", "stu90002"),
            ("26RP90003", "Demo Student Three", "Information Technology", "stu90003"),
            ("26RP90004", "Demo Student Four", "Information Technology", "stu90004"),
            ("26RP90005", "Demo Student Five", "Information Technology", "stu90005"),
            ("26RP90011", "Demo Civil Student", "Civil Engineering", "stu90011")]
CURRICULUM = [("ITLDB701", "Database Management", 1, 15, 1, "lect_ict1"),
              ("ITLMA701", "Mobile Application Development", 1, 15, 1, "lect_ict2"),
              ("ITLML801", "Machine Learning", 2, 15, 1, "lect_ict1"),
              ("ITLST702", "Software Testing", 2, 15, 0, "lect_ict2")]
# (student, [(cat, sa) per curriculum module], attendance, reassessment, previous_repeats)
SAMPLE_MARKS = [("26RP90001", [(34, 50), (31, 47), (35, 52), (30, 44)], 94, 0, 0),
                ("26RP90002", [(12, 20), (15, 24), (10, 22), (18, 29)], 61, 3, 1),
                ("26RP90003", [(22, 30), (25, 33), (16, 26), (24, 35)], 78, 1, 0)]
YEAR = "2025/2026"


def seed(db_name: str, with_marks: bool, password_for=None, creds_file: Path | None = None) -> dict:
    password_for = password_for or (lambda u: secrets.token_urlsafe(9) + "7a")
    conn = connect(db_name)
    created = {}
    with conn.cursor() as cur:
        for code, name in DEPARTMENTS:
            cur.execute("INSERT IGNORE INTO departments (code, name) VALUES (%s,%s)", (code, name))
        for pname, dcode in PROGRAMMES:
            cur.execute("""INSERT IGNORE INTO programmes (name, department_id)
                           SELECT %s, id FROM departments WHERE code=%s""", (pname, dcode))

        def user(username, full, role, dcode):
            cur.execute("SELECT id FROM users WHERE username=%s", (username,))
            r = cur.fetchone()
            if r:
                return r[0]
            pw = password_for(username)
            cur.execute("""INSERT INTO users (username, full_name, role, department_id, password_hash)
                           VALUES (%s,%s,%s,(SELECT id FROM departments WHERE code=%s),%s)""",
                        (username, full, role, dcode, generate_password_hash(pw)))
            created[username] = {"password": pw, "role": role}
            return cur.lastrowid

        ids = {u[0]: user(*u) for u in STAFF}
        sid = {}
        for sno, name, prog, login in STUDENTS:
            uid = user(login, name, "STUDENT", None)
            cur.execute("""INSERT IGNORE INTO students (student_no, user_id, full_name, programme_id, level, academic_year, created_by)
                           SELECT %s,%s,%s,id,6,%s,%s FROM programmes WHERE name=%s""",
                        (sno, uid, name, YEAR, ids["registrar"], prog))
            cur.execute("SELECT id FROM students WHERE student_no=%s", (sno,))
            sid[sno] = cur.fetchone()[0]
        cur.execute("""INSERT INTO audit_logs (username, role, action, entity, details)
                       VALUES ('seed_script', 'SYSTEM', 'DEMO_SEED', 'database', %s)""",
                    (json.dumps({"with_sample_marks": with_marks, "new_users": sorted(created)}),))
        if with_marks:
            mid = {}
            for code, title, sem, credits, core, lect in CURRICULUM:
                cur.execute("""INSERT IGNORE INTO modules (code, title, credits, level, academic_year, semester, programme_id,
                                 department_id, is_core, is_compulsory, lecturer_id, created_by)
                               SELECT %s,%s,%s,6,%s,%s,p.id,p.department_id,%s,1,%s,%s FROM programmes p
                               WHERE p.name='Information Technology'""",
                            (code, title, credits, YEAR, sem, core, ids[lect], ids["hod_ict"]))
                cur.execute("SELECT id FROM modules WHERE code=%s AND academic_year=%s", (code, YEAR))
                mid[code] = cur.fetchone()[0]
            for sno in ("26RP90001", "26RP90002", "26RP90003", "26RP90004"):
                for code in mid:
                    cur.execute("INSERT IGNORE INTO enrollments (student_id, module_id) VALUES (%s,%s)", (sid[sno], mid[code]))
            for sno, marks, att, reass, rep in SAMPLE_MARKS:
                for (code, *_), (cat, sa) in zip(CURRICULUM, marks):
                    cur.execute("SELECT id FROM enrollments WHERE student_id=%s AND module_id=%s", (sid[sno], mid[code]))
                    eid = cur.fetchone()[0]
                    cur.execute("""INSERT IGNORE INTO results (enrollment_id, cat_score, exam_score, status, entered_by,
                                     submitted_at, forwarded_by, forwarded_at)
                                   VALUES (%s,%s,%s,'FORWARDED',(SELECT lecturer_id FROM modules WHERE id=%s),NOW(),%s,NOW())""",
                                (eid, cat, sa, mid[code], ids["hod_ict"]))
                cur.execute("""INSERT IGNORE INTO year_summaries (student_id, academic_year, attendance, reassessment_modules,
                                 previous_repeats, evidence_note, verified_by) VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                            (sid[sno], YEAR, att, reass, rep, "Demo attendance register 2025/2026 (synthetic)",
                             ids["registrar"]))
    conn.commit()
    conn.close()
    if creds_file and created:
        old = json.loads(creds_file.read_text()) if creds_file.exists() else {}
        old.update(created)
        creds_file.parent.mkdir(exist_ok=True)
        creds_file.write_text(json.dumps(old, indent=2))
    return created


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=settings.deploy_db)
    ap.add_argument("--with-sample-marks", action="store_true")
    a = ap.parse_args()
    if a.db == settings.train_db:
        raise SystemExit("Refusing to seed the training database")
    new = seed(a.db, a.with_sample_marks, creds_file=ROOT / "instance" / "demo_credentials.json")
    print(f"Seeded `{a.db}`. New accounts: {len(new)}. Initial passwords are in instance/demo_credentials.json")
