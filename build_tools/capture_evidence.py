"""Drive the running web app (http://127.0.0.1:5000) with Microsoft Edge (Playwright) through the full
five-role workflow and save screenshots to evidence/screenshots/.

Prerequisites: python run.py is running; scripts/seed_demo.py --with-sample-marks was executed.
Uses the synthetic demo accounts in instance/demo_credentials.json (local, git-ignored).
"""
import json
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.db import connect  # noqa: E402
from ml.config import settings  # noqa: E402

BASE = "http://127.0.0.1:5000"
OUT = ROOT / "evidence" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
CREDS = json.loads((ROOT / "instance" / "demo_credentials.json").read_text())
STUDENT_PW = "Evidence-Student-2026"
n = 0


def db_one(sql, params=None):
    c = connect(settings.deploy_db, dict_cursor=True)
    with c.cursor() as cur:
        cur.execute(sql, params)
        r = cur.fetchone()
    c.close()
    return r


def shot(page, name):
    global n
    n += 1
    path = OUT / f"{n:02d}_{name}.png"
    page.screenshot(path=str(path), full_page=True)
    print("saved", path.name)


def login(page, user, pw=None):
    page.goto(f"{BASE}/login")
    page.fill("#username", user)
    page.fill("#password", pw or CREDS[user]["password"])
    page.click("button:has-text('Sign in')")
    page.wait_for_load_state("networkidle")


def logout(page):
    page.click("button:has-text('Sign out')")
    page.wait_for_load_state("networkidle")


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1360, "height": 860})
        page.on("dialog", lambda d: d.accept())

        page.goto(f"{BASE}/login"); shot(page, "login_page")
        login(page, "admin", "wrong-password-0"); shot(page, "login_failed_generic_message")

        # ---- HoD creates the Software Engineering L6 curriculum and assigns a lecturer
        login(page, "hod_ict"); shot(page, "hod_dashboard")
        page.goto(f"{BASE}/hod/modules")
        for code, title, sem in (("SELEV701", "Software Architecture", "1"), ("SELEV702", "DevOps Engineering", "2")):
            if not db_one("SELECT id FROM modules WHERE code=%s", (code,)):
                page.fill("#code", code); page.fill("#title", title); page.fill("#credits", "15")
                page.select_option("#sem", sem); page.select_option("#prog", label="Software Engineering")
                page.select_option("#lec", label="Eric Ndayisaba (Lecturer ICT)")
                page.click("button:has-text('Create module')"); page.wait_for_load_state("networkidle")
        shot(page, "hod_created_modules_and_assigned_lecturer")
        logout(page)

        # ---- Registrar creates the student record + login
        login(page, "registrar"); shot(page, "registrar_dashboard")
        page.goto(f"{BASE}/registrar/students")
        if not db_one("SELECT id FROM students WHERE student_no='26RP90021'"):
            page.fill("#sno", "26RP90021"); page.fill("#fn", "Evidence Student")
            page.select_option("#pg", label="Software Engineering"); page.select_option("#lv", "6")
            page.fill("#un", "stu90021"); page.fill("#pw", STUDENT_PW)
            page.click("button:has-text('Create student')"); page.wait_for_load_state("networkidle")
        shot(page, "registrar_created_student_record")
        logout(page)

        # ---- Student registers for the eligible modules; nothing is visible before publication
        login(page, "stu90021", STUDENT_PW)
        page.goto(f"{BASE}/student/modules")
        while page.locator("button:has-text('Register')").count():
            page.locator("button:has-text('Register')").first.click(); page.wait_for_load_state("networkidle")
        shot(page, "student_registered_modules")
        page.goto(f"{BASE}/student/"); shot(page, "student_holding_message_before_approval")
        page.goto(f"{BASE}/admin/users"); shot(page, "student_blocked_403_admin_page")
        logout(page)

        # ---- Lecturer: assigned modules only; invalid mark rejected; draft; submit; read-only
        login(page, "lect_ict1"); shot(page, "lecturer_assigned_modules")
        m1 = db_one("SELECT id FROM modules WHERE code='SELEV701'")["id"]
        m2 = db_one("SELECT id FROM modules WHERE code='SELEV702'")["id"]
        page.goto(f"{BASE}/lecturer/modules/{m1}")
        cat = page.locator("input[id^='cat_']").first; exam = page.locator("input[id^='exam_']").first
        if cat.count():
            cat.fill("45"); exam.fill("38"); shot(page, "lecturer_client_validation_cat_over_40")
            page.evaluate("document.querySelectorAll('input.mark').forEach(i => i.removeAttribute('max'))")
            page.evaluate("document.getElementById('marksform').noValidate = true")
            page.click("button[value='draft']"); page.wait_for_load_state("networkidle")
            shot(page, "lecturer_server_rejects_invalid_mark")
            page.locator("input[id^='cat_']").first.fill("31"); page.locator("input[id^='exam_']").first.fill("38")
            page.click("button[value='draft']"); page.wait_for_load_state("networkidle")
            shot(page, "lecturer_saved_draft")
            page.click("button[value='submit']"); page.wait_for_load_state("networkidle")
            shot(page, "lecturer_submitted_read_only")
        page.goto(f"{BASE}/lecturer/modules/{m2}")
        if page.locator("input[id^='cat_']").count():
            page.locator("input[id^='cat_']").first.fill("22"); page.locator("input[id^='exam_']").first.fill("27")
            page.click("button[value='submit']"); page.wait_for_load_state("networkidle")
        page.goto(f"{BASE}/hod/modules"); shot(page, "lecturer_blocked_403_hod_modules")
        logout(page)

        # ---- Registrar: prediction blocked while marks are only SUBMITTED
        login(page, "registrar"); page.goto(f"{BASE}/review/predictions")
        sid = db_one("SELECT id FROM students WHERE student_no='26RP90021'")["id"]
        page.check(f"#s{sid}"); page.click("button:has-text('Run for selected')"); page.wait_for_load_state("networkidle")
        shot(page, "registrar_prediction_blocked_unforwarded_marks")
        logout(page)

        # ---- HoD verifies and forwards to Registrar + Administrator
        login(page, "hod_ict"); page.goto(f"{BASE}/hod/review"); shot(page, "hod_review_queue_submitted")
        while page.locator("button:has-text('Verify & forward')").count():
            page.locator("button:has-text('Verify & forward')").first.click(); page.wait_for_load_state("networkidle")
        page.goto(f"{BASE}/hod/review?status=FORWARDED"); shot(page, "hod_forwarded_marks")
        logout(page)

        # ---- Registrar: forwarded marks, missing summary error, summary, batch prediction
        login(page, "registrar")
        page.goto(f"{BASE}/review/forwarded"); shot(page, "registrar_forwarded_marks_cat_sa_final")
        page.goto(f"{BASE}/review/predictions"); page.check(f"#s{sid}")
        page.click("button:has-text('Run for selected')"); page.wait_for_load_state("networkidle")
        shot(page, "registrar_missing_attendance_error_no_prediction")
        page.goto(f"{BASE}/registrar/students/{sid}/summary")
        page.fill("#att", "84"); page.fill("#ra", "1"); page.fill("#pr", "0"); page.fill("#ev", "Attendance register SE L6 p.4")
        page.click("button:has-text('Save validated summary')"); page.wait_for_load_state("networkidle")
        page.goto(f"{BASE}/review/predictions")
        page.click("button:has-text('Select all eligible')")
        page.click("button:has-text('Run for selected')"); page.wait_for_load_state("networkidle")
        shot(page, "registrar_batch_prediction_per_student_results")
        pid = db_one("SELECT id FROM predictions WHERE student_id=%s ORDER BY id DESC", (sid,))["id"]
        page.goto(f"{BASE}/review/predictions/{pid}"); shot(page, "prediction_detail_snapshot_scores")
        logout(page)

        # ---- Admin cannot approve before Registrar confirmation
        login(page, "admin"); page.goto(f"{BASE}/admin/approvals")
        form = page.locator(f"form[action='/admin/approvals/{pid}']")
        form.locator("textarea").fill("Attempt to approve without Registrar confirmation")
        form.locator("button[value='approve']").click(); page.wait_for_load_state("networkidle")
        shot(page, "admin_approval_refused_before_confirmation")
        logout(page)

        # ---- Registrar confirms
        login(page, "registrar"); page.goto(f"{BASE}/registrar/confirmations"); shot(page, "registrar_confirmation_queue")
        form = page.locator(f"form[action='/registrar/confirmations/{pid}']")
        form.locator("textarea").fill("Marks verified against SE mark sheets; regulations checked")
        form.locator("button[value='confirm']").click(); page.wait_for_load_state("networkidle")
        shot(page, "registrar_confirmed_prediction")
        logout(page)

        login(page, "stu90021", STUDENT_PW); shot(page, "student_still_hidden_after_confirmation_only"); logout(page)

        # ---- Admin approves & publishes
        login(page, "admin"); page.goto(f"{BASE}/admin/approvals")
        form = page.locator(f"form[action='/admin/approvals/{pid}']")
        form.locator("textarea").fill("Promotion regulation applied: all credits earned; Registrar evidence verified")
        form.locator("button[value='approve']").click(); page.wait_for_load_state("networkidle")
        shot(page, "admin_approved_and_published")
        logout(page)

        login(page, "stu90021", STUDENT_PW); shot(page, "student_sees_published_marks_and_status"); logout(page)

        # ---- Stale invalidation: HoD returns a forwarded mark of a student with a pending prediction
        login(page, "hod_ict"); page.goto(f"{BASE}/hod/review?status=FORWARDED")
        row = page.locator("tr", has_text="26RP90003").first
        if row.count():
            row.locator("input[name='reason']").fill("CAT transcription error on mark sheet")
            row.locator("button:has-text('Return to lecturer')").click(); page.wait_for_load_state("networkidle")
        logout(page)
        login(page, "registrar"); page.goto(f"{BASE}/review/predictions"); shot(page, "prediction_marked_stale_after_mark_return")
        logout(page)

        # ---- Admin: users, audit log, monitoring
        login(page, "admin")
        page.goto(f"{BASE}/admin/"); shot(page, "admin_dashboard")
        page.goto(f"{BASE}/admin/users"); shot(page, "admin_user_management")
        page.goto(f"{BASE}/admin/audit"); shot(page, "admin_audit_log")
        page.goto(f"{BASE}/admin/audit?action=ACCESS_DENIED"); shot(page, "admin_audit_denied_attempts")
        page.goto(f"{BASE}/admin/monitoring"); shot(page, "admin_model_monitoring")
        logout(page)

        # ---- mobile layout
        page.set_viewport_size({"width": 390, "height": 800})
        login(page, "registrar"); shot(page, "responsive_mobile_registrar"); logout(page)
        browser.close()


if __name__ == "__main__":
    main()
