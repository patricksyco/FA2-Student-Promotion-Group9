"""Build docs/FA2_Technical_Report.docx (+ PDF via Microsoft Word) from the project's real outputs."""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG, SHOT = ROOT / "outputs" / "figures", ROOT / "evidence" / "screenshots"
meta = json.loads((ROOT / "models" / "model_metadata.json").read_text())
comp = pd.read_csv(ROOT / "outputs" / "model_comparison_cv.csv")
prepost = pd.read_csv(ROOT / "outputs" / "quality_before_after.csv", index_col=0)
issues = pd.read_csv(ROOT / "outputs" / "issue_register.csv")
newp = pd.read_csv(ROOT / "outputs" / "new_student_predictions.csv")
BLUE = RGBColor(0x16, 0x3F, 0x69)

doc = Document()
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(11.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
for name in ("Heading 1", "Heading 2", "Heading 3", "Title"):
    h = doc.styles[name]
    h.font.name = "Times New Roman"
    rf = h.element.rPr.rFonts
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rf.attrib.pop(qn(a), None)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), "Times New Roman")
    h.font.color.rgb = BLUE


def para(text, bold=False, italic=False, size=None, align=None, space=6):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space)
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def table(header, rows, widths=None, size=9.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(str(h))
        r.bold, r.font.size = True, Pt(size)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            cells[i].paragraphs[0].add_run(str(v)).font.size = Pt(size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(path, caption, width=16):
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(caption, italic=True, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)


# ------------------------------------------------------------------ cover
doc.add_picture(str(ROOT / "assets" / "rp_huye_logo.png"), width=Cm(12))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
para("")
para("FA2: Student Automatic Promotion", bold=True, size=24, align=WD_ALIGN_PARAGRAPH.CENTER, space=2)
para("Machine Learning & Deployment", bold=True, size=20, align=WD_ALIGN_PARAGRAPH.CENTER)
para("Technical report and model risk / limitations report", italic=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER)
para("")
table(["Item", "Detail"], [
    ["Module", "Data Mining - Learning Outcome 2 (data preprocessing) and deployment"],
    ["Group", "Group 9"],
    ["Members (Reg. No.)", "HAKIZIMANA Daniel (26RP00437)\nMUHIZI SHYAKA Patrick (26RP20491)\nNIKUZWE Marie Mercie (26RP00265)"],
    ["Type of work", "Group work (FA2)"], ["Institution", "Rwanda Polytechnic - Huye College"],
    ["Submission", "18 December 2026 | Presentation 19 December 2026"],
    ["Environment", "VS Code, Python 3.12 virtual environment, VS Code Jupyter, MySQL 8.4 (localhost), Flask"],
], widths=[5, 11])
para("Advisory notice: PROMOTED, REPEAT and REVIEW are synthetic historical training labels, not institutional "
     "regulations. The system issues recommendations only; marks are verified by lecturers and HoDs, predictions "
     "are confirmed by the Registrar and official decisions are approved by the Administrator.", italic=True, size=10)
doc.add_page_break()

# ------------------------------------------------------------------ 1
doc.add_heading("1. Scope and deliverables", 1)
para("The Academic Registrar asked for (a) reliable training data built from a dirty multi-source extract, (b) a "
     "trustworthy comparison of machine-learning models and (c) a secure five-role decision-support platform. "
     "The solution is a reproducible pipeline: the supplied SQL dump is imported unchanged into MySQL, cleaned by "
     "documented rules into derived tables, modelled in a VS Code notebook, saved as a verified joblib pipeline, and "
     "served by a Flask application that uses a separate deployment database.")
table(["Deliverable", "Location"], [
    ["Executed notebook (profiling, cleaning, 5 models, tuning, hold-out report, new samples)", "notebooks/FA2_Student_Promotion_ML.ipynb"],
    ["Cleaning / feature / training / prediction code", "ml/*.py, scripts/train_export.py"],
    ["Saved pipeline + metadata + drift reference", "models/"],
    ["Deployment schema SQL, migrations, ERD", "deploy_db/schema.sql, deploy_db/migrations/, docs/ERD_deployment_db.png"],
    ["Web application (backend, ML service, templates, CSS/JS)", "webapp/, run.py"],
    ["Acceptance tests and screenshot evidence", "tests/, evidence/"],
    ["Setup / run guide", "README.md, .env.example, requirements.txt"],
], widths=[10, 6.5])

# ------------------------------------------------------------------ 2
doc.add_heading("2. Data-quality decisions", 1)
para("The training database student_promotion_lo2_lab contains student_year_raw (364 rows, 27 VARCHAR columns) and "
     "module_result_raw (1,083 rows). All numeric and date fields are stored as text, so every value is validated "
     "with regular expressions before it is cast (MySQL CAST would silently turn '12O' into 12). The raw tables are "
     "never modified: a CHECKSUM TABLE taken before and after cleaning is identical.")
doc.add_heading("2.1 Policy", 2)
bullets([("Repair ", "only with defensible evidence: format standardisation (decimal comma, percent sign, '30/40'), "
          "unambiguous word-to-number ('seventy', 'twice', 'none'), trimmed or leading-zero identifiers that match the "
          "roster, programme synonyms mapped to an approved dictionary, and a cross-field identity "
          "('12O' credits = 10 modules x 12 credits)."),
         ("Quarantine ", "impossible, contradictory or ambiguous records: values outside [0, 100], negative counts, "
          "passed + failed different from registered, earned credits above registered, missing or malformed IDs, "
          "unknown or ambiguous labels ('UNKNOWN', 'PASS'), decisions recorded before the assessments, duplicate rows. "
          "For modules: missing official marks, CAT > 40, exam > 60, final score different from CAT + exam, "
          "PASS/FAIL contradicting the score, invalid credits, orphans and duplicate attempts."),
         ("Flag only ", "non-predictive or sensitive attributes (gender codes, impossible ages, fees text, invalid "
          "admission dates). These are standardised or set to NULL for traceability and are never used as model inputs."),
         ("Impute only inside training folds ", "for genuinely missing semester averages or attendance (17 rows). "
          "The training-fold median is used and a transparent per-record *_imputed flag is added. Labels are never imputed "
          "and imputed values are never written back as official marks.")])
counts = issues.groupby(["table", "severity"]).size().unstack(fill_value=0)
table(["Source table", *counts.columns], [[i, *r] for i, r in zip(counts.index, counts.values)], size=10)
doc.add_heading("2.2 Before / after counts", 2)
table(["Check", "Before (raw)", "After (clean)"], [[i, int(r.iloc[0]), int(r.iloc[1])] for i, r in prepost.iterrows()],
      widths=[11, 2.7, 2.7], size=9)
para("Result: 346 clean student-years (18 quarantined) and 1,039 clean module rows (44 quarantined), with 155 "
     "issue-register entries. The only cells still empty after cleaning are the 17 predictor values deliberately left "
     "NULL for training-fold imputation. Annual averages that contradicted the semester averages (12 rows, e.g. 9999, -12, "
     "1e2, and several stored as 95.0) are recomputed from the semesters, which carry equal 60-credit weights. Of the "
     "four duplicate student-year keys, three were exact duplicates; the fourth was a conflicting duplicate resolved "
     "in favour of the internally consistent row.")
figure(FIG / "03_before_after_counts.png", "Figure 1 - Data-quality issues before vs after cleaning", 13)
para("Module extract finding: only 3 of the 10 registered modules per student are present, and for many students the "
     "recorded FAIL count exceeds the stored failed_modules, with near-zero correlation to the semester averages. The "
     "module table is therefore cleaned and kept for traceability but is not used to rebuild the yearly features. In the "
     "deployed system this cannot happen, because the yearly indicators are computed from the verified module marks.")

# ------------------------------------------------------------------ 3
doc.add_heading("3. Architecture", 1)
table(["", "Training DB: student_promotion_lo2_lab", "Deployment DB: student_promotion_deployment"], [
    ["Content", "Supplied raw tables + clean, quarantine and issue-register tables",
     "users, departments, programmes, students, modules, enrollments, results, result_changes, year_summaries, "
     "predictions, reviews, decisions, audit_logs, schema_migrations"],
    ["Access", "Notebook / export script (admin account from .env)",
     "Web app only, through MySQL account sp_app (no privileges on the training DB; audit, review and change-log tables are append-only)"],
    ["Never", "Live marks, users or passwords", "Dirty training rows"]], widths=[2.4, 6.5, 7.6], size=9.5)
para("Flow: the HoD creates a module and assigns a lecturer → the student registers → the lecturer enters CAT (0-40) "
     "and SA (0-60) as DRAFT and submits → the HoD verifies and forwards to the Registrar and the Administrator (or "
     "returns with a reason) → the Registrar records the validated year summary → the Registrar or Administrator runs "
     "the saved model for one student or a batch → the Registrar confirms → the Administrator approves and publishes "
     "→ the student sees their own marks and official status.")
para("Prediction inputs are derived from the verified marks: the credit-weighted semester averages, module and credit "
     "counts, passes (final >= 50, the pass mark observed in the data) and core failures. Attendance, reassessment "
     "count and previous repeats come from the Registrar-validated year summary. A prediction is refused (NOT_SCORED, "
     "with reasons) when any of these is missing: the compulsory curriculum, a registration, a forwarded mark, the "
     "summary, or either semester.")
figure(ROOT / "docs" / "ERD_deployment_db.png", "Figure 2 - ERD of the deployment database", 16.5)

# ------------------------------------------------------------------ 4
doc.add_heading("4. Transformation and feature engineering", 1)
para("The whole transformation lives in one scikit-learn Pipeline, so cross-validation fits it on training folds only: "
     "FoldImputer (median + flags) → FeatureEngineer → ColumnTransformer (one-hot programme, StandardScaler for numeric "
     "features, flags passed through) → AssertFinite (raises on any NaN/Inf) → classifier. The exported analysis-ready "
     "matrix (outputs/analysis_ready_features.csv, 346 x 32) contains no NaN or Inf values.")
table(["Engineered feature", "Definition and justification"], [
    ["annual_avg_calc", "Mean of the two semester averages; replaces the corrupted stored annual average"],
    ["semester_change", "Semester 2 minus semester 1; temporal trend (improving or declining)"],
    ["min_semester_avg", "Weakest semester; a single weak semester can trigger review"],
    ["pass_rate", "passed / registered modules (zero-safe)"],
    ["credit_completion_rate", "earned / registered credits (zero-safe); comparable across curricula of different size"],
    ["failed_core_share", "core failures / failures; failing core modules is more serious"],
    ["reassessment_rate", "reassessment modules / registered modules"],
    ["attendance_risk", "1 if attendance < 75 % (an analytic indicator, not a regulation)"],
    ["has_previous_repeat", "1 if the student has repeated before"]], widths=[4.5, 12])
para("Excluded from the inputs: student_id and student_name (identifiers), gender, age and fees_balance_rwf (sensitive "
     "or unfair), admission_date, decision_recorded_at and notes (post-decision fields, which would leak the label), "
     "source_system and ingestion_batch (lineage), academic_year (used only for the temporal split) and the label itself.")

# ------------------------------------------------------------------ 5
doc.add_heading("5. Model development and selection", 1)
para("Split: the 15 rows from 2024/2025 always go to training. The hold-out test set holds 25 % of the 2025/2026 "
     "students, stratified by label and grouped by student, with no student on both sides (263 train / 83 test). Model "
     "selection uses GridSearchCV with StratifiedGroupKFold(5) on the training set only, scored by macro-F1 because the "
     "classes are imbalanced (84 % PROMOTED). All models use class_weight='balanced'.")
table(["Model", "Best hyper-parameters", "CV macro-F1", "± SD", "Train F1", "Bal. acc."],
      [[r.model, r.best_params, f"{r.cv_macro_f1:.3f}", f"{r.cv_macro_f1_std:.3f}", f"{r.train_macro_f1:.3f}",
        f"{r.cv_balanced_acc:.3f}"] for r in comp.itertuples()], widths=[3.6, 5.8, 1.8, 1.4, 1.7, 1.7], size=8.5)
para(f"Selected: {meta['algorithm']} (max_depth = 3). ExtraTrees and HistGradientBoosting tie on CV macro-F1 "
     "(0.950), but ExtraTrees has a much smaller train-CV gap (0.008 vs 0.050), so it overfits least. RandomForest and "
     "HistGradientBoosting reach a training F1 of 1.0. The validation curve shows over-fitting from depth 5 onwards, and "
     "the ExtraTrees learning curve converges at about 0.95. Logistic Regression under-fits (0.81) because the label "
     "rules are non-linear thresholds.")
figure(FIG / "06_model_comparison.png", "Figure 3 - Train vs CV macro-F1 and CV metrics per model", 16)
figure(FIG / "07_validation_learning_curves.png", "Figure 4 - Validation curve (depth) and learning curves", 16.5)

# ------------------------------------------------------------------ 6
doc.add_heading("6. Hold-out evaluation (run once)", 1)
tm = meta["test_metrics"]
table(["Metric", "Value"], [["Accuracy", f"{tm['accuracy']:.3f}"], ["Balanced accuracy", f"{tm['balanced_accuracy']:.3f}"],
                            ["Macro-F1", f"{tm['macro_f1']:.3f}"]], widths=[6, 4])
table(["Class", "Precision", "Recall", "F1", "Support"],
      [[k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1-score']:.3f}", tm["support"][k]]
       for k, v in meta["per_class"].items()], widths=[3.5, 2.5, 2.5, 2.5, 2.5])
figure(FIG / "08_confusion_matrix.png", "Figure 5 - Confusion matrix on the untouched hold-out set", 14)
para("Error analysis: 3 of the 83 cases are misclassified, all between REPEAT and PROMOTED. Two REPEAT students were "
     "scored PROMOTED; this is the most harmful error type because it could falsely reassure a struggling student, and "
     "it is the main reason Registrar confirmation is mandatory. With only 6 REPEAT and 8 REVIEW test cases, one error "
     "moves a class's recall by 12-17 points, so macro-F1 and balanced accuracy are reported alongside accuracy. A "
     "per-gender and per-programme disparity check was run on the test set, even though gender is not an input; the "
     "groups are too small to show fairness either way. Permutation importance is dominated by failed modules, pass "
     "rate and credit completion.")
para("Reload check: the saved pipeline was reloaded through the verified loader and reproduced the hold-out "
     "predictions and scores exactly. A tampered file, a missing file and a file outside the models/ folder were each "
     "refused with a clear error.")
para("New, unlabeled students: NEW001-NEW004 come from the supplied student_prediction_samples table and NEW005-NEW008 "
     "are illustrative cases. Five were scored and three were blocked as NOT_SCORED:")
table(["ID", "Status", "Predicted label", "Scores P/Rp/Rv", "Reason / action"],
      [[r.student_id, r.status, r.predicted_label if isinstance(r.predicted_label, str) else "-",
        "-" if r.status != "SCORED" else f"{r.score_PROMOTED:.2f}/{r.score_REPEAT:.2f}/{r.score_REVIEW:.2f}",
        r.reason if r.status != "SCORED" else r.action] for r in newp.itertuples()], widths=[1.6, 2.4, 2.2, 2.6, 7.7],
      size=8.5)

# ------------------------------------------------------------------ 7
doc.add_heading("7. Regulatory safeguards and model governance", 1)
bullets(["A prediction and an official decision are separate records (predictions vs decisions). The official outcome may "
         "differ from the model label and needs a written justification.",
         "Every prediction stores its input snapshot and SHA-256 hash, the model version, algorithm and artifact hash, the "
         "per-class scores, the user who ran it and when, its status, and every review note.",
         "Admin approval is refused unless the Registrar has confirmed, even when the Administrator ran the prediction. "
         "The Registrar cannot approve or publish.",
         "Staleness: a mark change, an HoD return, a registration change, a change to the year summary or a curriculum "
         "change marks un-approved predictions STALE. Before confirming or approving, the inputs are rebuilt and their "
         "hash compared, so a changed record is caught there too.",
         "Students see neither marks nor recommendations until a decision is published, and then only their own records.",
         "In production nothing is ever imputed: a missing CAT, SA, attendance, semester average or credit gives a "
         "meaningful NOT_SCORED message and an audit entry.",
         "The model is validated at start-up (trusted folder, hash, schema, scikit-learn version, self-test). If it is "
         "missing or invalid, prediction is disabled with a clear banner and the rest of the app keeps working."])

# ------------------------------------------------------------------ 8
doc.add_heading("8. Security", 1)
table(["Control", "Implementation"], [
    ["Authentication", "werkzeug scrypt salted hashes; generic error messages; lockout for 15 min after 5 failures; logout uses POST"],
    ["Sessions", "Session cleared at login (prevents fixation); HttpOnly + SameSite=Lax cookies; 30-min lifetime and 20-min idle timeout; user reloaded on every request so deactivation takes effect immediately"],
    ["Authorisation", "roles_required checks on the backend for every route (HTTP 403 + ACCESS_DENIED audit entry); lecturer module ownership, HoD department and student identity enforced in SQL"],
    ["CSRF / headers", "Flask-WTF CSRF on every POST; CSP default-src 'self', X-Frame-Options DENY, nosniff, no-store"],
    ["Database", "Parameterised queries only; least-privilege account sp_app; append-only audit/review/change logs; PK/FK/UNIQUE/CHECK constraints (CAT 0-40, SA 0-60, credits > 0, level 5-7); multi-step changes run inside transactions"],
    ["Secrets", ".env (git-ignored) holds database passwords and the secret key; .env.example template; demo passwords kept in a git-ignored instance/ file"],
    ["Audit", "Logins, failures, every workflow transition, refusals and 403 attempts, with user, role, IP and JSON details"]],
      widths=[3.5, 13], size=9.5)

# ------------------------------------------------------------------ 9
doc.add_heading("9. Model risk and limitations report", 1)
bullets([("Synthetic labels. ", "The labels appear to be generated from simple rules on failed modules and averages. The "
          "high scores therefore show that the model learned those rules, not that it is valid for real promotion decisions."),
         ("Small data. ", "346 clean rows, essentially one academic year, with 6 REPEAT and 8 REVIEW test cases. The metrics "
          "have wide uncertainty (CV SD of about 0.04)."),
         ("Scores are not probabilities. ", "Tree-ensemble class scores are not calibrated. Scores below 0.60 are labelled "
          "LOW CONFIDENCE and must be read as relative evidence only."),
         ("Deployment shift. ", "The training curricula have 10 modules and 120 credits, while demonstration curricula have "
          "2-4 modules. Ratio features stay comparable, but one failure in four modules (a 75 % pass rate) looks like "
          "2-3 failures in ten, so the model tends to recommend REPEAT. The drift monitor flags this, which shows why "
          "human confirmation and retraining on real deployment data are required."),
         ("Fairness. ", "Gender, age, fees and names are excluded, but proxies such as programme remain. Disparity checks are "
          "built in, but the groups are too small to support conclusions."),
         ("Privacy and retention. ", "The system uses synthetic data only. Real use would need consent and a data-protection "
          "assessment, a retention policy for marks and audit logs (for example, deleting predictions once the appeal "
          "period ends while keeping official decisions), and minimal access."),
         ("Human appeal. ", "Students are told how to request a review. HoD returns, Registrar returns and Admin returns are "
          "all correction paths, and the official outcome can override the model."),
         ("Leakage controls. ", "No post-decision fields are used, the split is grouped and temporal, imputation happens "
          "inside the folds, and the test set was used exactly once.")])
para("Conclusion: a model recommendation cannot replace official academic regulations. It is trained on historical, "
     "synthetic and partly inconsistent labels. It cannot see extenuating circumstances, regulation changes or appeals, and "
     "its errors fall hardest on the minority REPEAT and REVIEW classes. It is a screening aid that helps qualified people "
     "decide; it is never the decision.", bold=True)

# ------------------------------------------------------------------ 10
doc.add_heading("10. Monitoring and retraining", 1)
para("The Administrator's Model monitoring page compares the live input means from stored prediction snapshots with "
     "the training reference (models/drift_reference.json) and flags shifts larger than 0.5 SD. It also compares the "
     "predicted-label mix with the training mix. Retraining is done offline and never in production: export approved "
     "decisions into a new training snapshot, re-run the notebook or scripts/train_export.py, compare against the current "
     "model on a fresh hold-out, bump MODEL_VERSION, save the artifact with its SHA-256 metadata, deploy it after review, "
     "and re-run any un-approved predictions.")

# ------------------------------------------------------------------ 11
doc.add_heading("11. Test evidence", 1)
para("19 automated acceptance tests pass (evidence/test_report.txt). They cover:")
bullets(["Database separation, and the app account's lack of access to the training DB",
         "Hashed passwords, lockout, CSRF and security headers",
         "403 role isolation for all five roles, including lecturers being unable to create modules",
         "Admin user creation and deactivation",
         "The complete end-to-end workflow, including the invalid-mark, DRAFT-forward, foreign-department, "
         "missing-attendance, premature-approval and stale-prediction cases",
         "Batch prediction with a per-student outcome",
         "Registration-change invalidation",
         "Missing-model, tampered-model and schema-mismatch handling",
         "Invalid-input NOT_SCORED results and finite pipeline outputs"])
para("35 screenshots (evidence/screenshots) record the same workflow in Microsoft Edge across all five roles. A selection:")
for f, cap in [("12_lecturer_server_rejects_invalid_mark.png", "Server-side rejection of CAT > 40"),
               ("21_registrar_batch_prediction_per_student_results.png", "Batch prediction with per-student eligibility reasons"),
               ("23_admin_approval_refused_before_confirmation.png", "Administrator approval refused before Registrar confirmation"),
               ("28_student_sees_published_marks_and_status.png", "Student portal after publication"),
               ("33_admin_audit_denied_attempts.png", "Audit log of blocked (403) attempts")]:
    if (SHOT / f).exists():
        figure(SHOT / f, f"Figure - {cap}", 14.5)

out = ROOT / "docs" / "FA2_Technical_Report.docx"
doc.save(out)
print("wrote", out)
try:
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    d = word.Documents.Open(str(out))
    d.SaveAs(str(out.with_suffix(".pdf")), FileFormat=17)
    d.Close(False)
    word.Quit()
    print("wrote", out.with_suffix(".pdf"))
except Exception as e:  # PDF is optional
    print("PDF export skipped:", e)
