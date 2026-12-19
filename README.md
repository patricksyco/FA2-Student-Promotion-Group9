# FA2: Student Automatic Promotion, Machine Learning & Deployment

**Rwanda Polytechnic, Huye College** | Data Mining (LO2) | Group work - **Group 9**

| Member | Reg. No. |
|---|---|
| HAKIZIMANA Daniel | 26RP00437 |
| MUHIZI SHYAKA Patrick | 26RP20491 |
| NIKUZWE Marie Mercie | 26RP00265 |

This is an end-to-end, advisory student-promotion decision-support system. It covers:

1. Cleaning the supplied dirty MySQL training data. The raw tables stay untouched, every issue goes into an issue register, and bad rows go to quarantine tables.
2. A VS Code Jupyter notebook that compares 2 baselines and 5 tuned classifiers, evaluates the chosen model once on a held-out set and saves it as a verified joblib pipeline.
3. A secure Flask web platform for five roles: Administrator, Registrar, Head of Department (HoD), Lecturer and Student. It runs on a **separate** MySQL deployment database.

> The model gives **recommendations only**. `PROMOTED`, `REPEAT` and `REVIEW` are synthetic historical labels, not regulations.
> The lecturer and HoD verify marks. The Registrar confirms a recommendation and the Administrator approves and publishes the official decision.

---

## 1. Package contents

| Path | What it is |
|---|---|
| `notebooks/FA2_Student_Promotion_ML.ipynb` | **Executed** notebook with all outputs: environment and schema validation, profiling, issue register, cleaning and quarantine, before/after counts, fold-only imputation, feature engineering, 5 models plus baselines, GridSearchCV, learning and validation curves, single hold-out report, error and fairness analysis, save/reload, new-student scoring |
| `ml/` | Reusable ML code: `cleaning.py` (rules), `features.py` (pipeline transformers), `training.py`, `predict.py` (validation + NOT_SCORED), `model_store.py` (SHA-256-verified loading), `db.py`, `config.py` |
| `scripts/import_training_db.py` | Imports the supplied SQL file unchanged into `student_promotion_lo2_lab` |
| `scripts/train_export.py` | Non-interactive, reproducible model export (same code as the notebook) |
| `scripts/run_notebook.py` | Re-executes the notebook headlessly (same as *Run All*) |
| `scripts/init_deploy_db.py` | Creates or migrates the **deployment** DB without destroying data, plus a least-privilege app account |
| `scripts/seed_demo.py` | Synthetic demo users, students and an optional curriculum with forwarded marks (idempotent) |
| `deploy_db/schema.sql`, `deploy_db/migrations/` | Deployment schema SQL (14 tables, PK/FK/UNIQUE/CHECK constraints) |
| `docs/ERD_deployment_db.png` | Entity-relationship diagram of the deployment DB |
| `docs/FA2_Technical_Report.docx` / `.pdf` | Technical report, including the model risk and limitations report |
| `webapp/` | Flask app: `auth.py` (hashing, lockout, sessions, RBAC), `routes/` (one blueprint per role), `services/` (model service and workflow rules), `templates/`, `static/` |
| `models/promotion_pipeline.joblib` + `model_metadata.json` + `drift_reference.json` | Saved pipeline, its metadata (version, schema, algorithm, date, test metrics, SHA-256) and the drift reference |
| `outputs/` | Issue register, quarantine CSVs, clean tables, analysis-ready feature matrix with imputation flags, model comparison, new-student predictions, figures |
| `tests/test_acceptance.py` | 19 automated acceptance tests (security, role isolation, the full workflow, staleness, batch runs, ML operations) |
| `evidence/` | `test_report.txt` / `test_results.xml` and 35 screenshots of every role doing its real tasks (`screenshots/`) |
| `build_tools/` | Generators for the notebook, the ERD, the screenshots and the report |
| `.env.example` | Connection settings template. The real `.env` is git-ignored and must never be committed |

## 2. Setup (Windows, VS Code)

Prerequisites: MySQL 8 (tested on 8.4) running on `localhost`, Python 3.12, VS Code with the **Python** and **Jupyter** extensions.

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```
```powershell
copy .env.example .env
```
Edit `.env` and set `MYSQL_PASSWORD` (the admin account used by the setup scripts). Leave `APP_DB_PASSWORD` and `FLASK_SECRET_KEY` as they are: the init script generates both.

**Step 1: import the supplied training dataset** (it creates `student_promotion_lo2_lab`; the supplied file is never edited)
```powershell
.venv\Scripts\python scripts\import_training_db.py
```
The equivalent manual command is `mysql -u root -p < student_promotion_LO2_mysql_localhost.sql`.

**Step 2: run the notebook in VS Code.** Open `notebooks/FA2_Student_Promotion_ML.ipynb`, click **Select Kernel → Python Environments → `.venv`** (`.venv\Scripts\python.exe`), then **Run All**. This also writes the clean and quarantine tables into the training DB and saves the model to `models/`. You can do the same headlessly:
```powershell
.venv\Scripts\python scripts\run_notebook.py
```
or export the model without the notebook:
```powershell
.venv\Scripts\python scripts\train_export.py
```

**Step 3: initialise the deployment database** (non-destructive and safe to re-run)
```powershell
.venv\Scripts\python scripts\init_deploy_db.py
```
**Step 4: seed the synthetic demo accounts.** The `--with-sample-marks` flag adds an IT level-6 curriculum with forwarded marks so you can show a batch prediction.
```powershell
.venv\Scripts\python scripts\seed_demo.py --with-sample-marks
```
The initial passwords are written only to `instance/demo_credentials.json`, which is git-ignored. Change them from the **Password** page.

**Step 5: start the web app**, then open http://127.0.0.1:5000
```powershell
.venv\Scripts\python run.py
```
**Step 6: run the acceptance tests.** They use their own disposable database `student_promotion_deployment_test`.
```powershell
.venv\Scripts\python -m pytest tests -v
```

## 3. Two-database architecture

| | Training DB `student_promotion_lo2_lab` | Deployment DB `student_promotion_deployment` |
|---|---|---|
| Content | Supplied raw tables (unchanged, checked by CHECKSUM) + `student_year_clean`, `student_year_quarantine`, `module_result_clean`, `module_result_quarantine`, `data_issue_register` | `users`, `departments`, `programmes`, `students`, `modules`, `enrollments`, `results`, `result_changes`, `year_summaries`, `predictions`, `reviews`, `decisions`, `audit_logs`, `schema_migrations` |
| Used by | Notebook and `train_export.py` (read raw data, write derived quality tables) | Web app only, through MySQL account `sp_app` |
| Never | Live marks, users or passwords | Dirty training rows. `sp_app` has **no** privileges on the training DB, and `audit_logs`, `reviews` and `result_changes` are INSERT/SELECT only (append-only) |

The app loads `models/promotion_pipeline.joblib` at start-up. It loads the file only from the trusted `models/` folder, only when the SHA-256, feature schema and scikit-learn version match the metadata, and only after a self-test passes. Production never trains. Retraining is offline (see the report).

## 4. Workflow and role-by-role verification

Sign in with the accounts in `instance/demo_credentials.json`: `admin`, `registrar`, `hod_ict`, `hod_civil`, `lect_ict1`, `lect_ict2`, `lect_civil`, and students `stu90001`…`stu90005` and `stu90011`.

| Step | Role | Where | Check |
|---|---|---|---|
| 1 | HoD (`hod_ict`) | Modules → Create module | Set code, title, credits, level, year, semester and programme; assign a lecturer from the same department; mark it core/compulsory |
| 2 | Registrar | Students → Create student | Unique student number such as `26RP90031`, plus programme, level, year and a login |
| 3 | Student | Module registration | Only eligible modules are listed. Registering twice or registering for an ineligible module is rejected |
| 4 | Lecturer (`lect_ict1`) | My modules → Enter marks | Sees only assigned modules and registered students. CAT 0–40 and SA 0–60 are validated in the browser **and** on the server; the final mark is CAT + SA. Save as DRAFT, then submit; submitted rows become read-only |
| 5 | HoD | Verify marks | Forward SUBMITTED marks to **both** Registrar and Admin, or return them with a mandatory reason. DRAFT marks and other departments' marks are refused |
| 6 | Registrar | Students → Year summary | Enter attendance, reassessment count and previous repeats from official evidence. These are never estimated |
| 7 | Registrar / Admin | Run predictions | Single or batch run. Each student shows SUCCESS or SKIPPED/NOT_SCORED with a reason (incomplete curriculum, unforwarded marks, missing summary) |
| 8 | Registrar | Confirm | Confirm with verification evidence, or return. Records who and when |
| 9 | Admin | Approvals | Approve and publish with a justification. This is refused unless the Registrar has confirmed, even for predictions the Admin ran |
| 10 | Student | My results | Shows a holding message until publication, then only their own verified marks and official status |

**Negative checks to show:**
- Sign in as `lect_ict1` and open `/hod/modules` or `/admin/` → **403**, logged as `ACCESS_DENIED`.
- Return a forwarded mark → the existing prediction becomes **STALE**.
- Approve a pending prediction → refused.
- Admin → Audit log shows every state transition and who made it.

## 5. Results summary

- Cleaning: 364 raw student-year rows → **346 clean + 18 quarantined**; 1,083 module rows → **1,039 clean + 44 quarantined**; **155** issue-register entries. The final model matrix has **zero NaN/Inf** values.
- Model selection by 5-fold StratifiedGroupKFold macro-F1: **ExtraTrees** (max_depth 3), CV macro-F1 0.95. The majority-class baseline scores 0.30.
- Single hold-out evaluation (83 students from 2025/2026, never used in training): **accuracy 0.964, balanced accuracy 0.884, macro-F1 0.902**.
- New students: 5 scored. 3 are blocked as NOT_SCORED (missing semester-2 average, unknown programme, attendance of 120 %).

## 6. Security summary

- **Accounts and sessions:** passwords are hashed with scrypt and salted, never stored in plain text. Five failed sign-ins lock the account for 15 minutes. The session is cleared on login to prevent session fixation. Session cookies are HttpOnly and SameSite=Lax, with a 30-minute lifetime and a 20-minute idle timeout.
- **Request protection:** every form is protected by CSRF tokens (Flask-WTF). Responses carry CSP, X-Frame-Options and nosniff headers.
- **Authorisation:** role checks run on the backend for every route and return 403. Ownership and department checks are made in the backend, not just hidden in the HTML.
- **Database access:** all SQL is parameterised. The app's MySQL account has least privilege. Changes run inside transactions.
- **Secrets:** secrets live only in `.env`. Every action is written to the audit log.
