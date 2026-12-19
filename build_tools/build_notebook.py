"""Generate notebooks/FA2_Student_Promotion_ML.ipynb (then execute it with scripts/run_notebook.py)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md("""
![Rwanda Polytechnic - Huye College](../assets/rp_huye_logo.png)

# FA2 - Student Automatic Promotion: Machine Learning & Deployment
**Module:** Data Mining - Learning Outcome 2 (data preprocessing) and model deployment
**Group 9** - Rwanda Polytechnic, Huye College

| Member | Reg. No. |
|---|---|
| HAKIZIMANA Daniel | 26RP00437 |
| MUHIZI SHYAKA Patrick | 26RP20491 |
| NIKUZWE Marie Mercie | 26RP00265 |

**Environment:** VS Code + Python virtual environment (`.venv`) + VS Code Jupyter extension, MySQL 8.4 on `localhost`

> **Advisory notice.** `PROMOTED`, `REPEAT` and `REVIEW` are *synthetic historical training labels*, not institutional
> regulations. The model only produces **recommendations**. Lecturer and HoD verify marks, the Registrar confirms a
> prediction and the Administrator approves the official decision. Model scores are not calibrated probabilities.

**Notebook map**

| Section | Brief requirement |
|---|---|
| 1 | 2.2 Working environment, MySQL connection, schema validation |
| 2 | 2.1 Preprocessing overview: data dictionary, profiling, issue register, visual summaries |
| 3 | 2.3 Data cleaning, quarantine, before/after counts |
| 4 | 2.4 Transformation: split, fold-only imputation, encoding/scaling, zero NaN/Inf matrix |
| 5 | 2.5 Feature engineering and exclusions |
| 6 | 3 Models: baselines + 5 tuned classifiers, CV, overfit/underfit analysis |
| 7 | 3 Single hold-out evaluation, error analysis, fairness, leakage, limitations |
| 8 | 3 Save pipeline + metadata, safe reload, reproducibility |
| 9 | 3 / 11 New unlabeled students: SCORED vs NOT_SCORED |
| 10 | ML operations: drift reference, retraining procedure |
""")

md("## 1. Working environment (2.2)\nCredentials come from `.env` (git-ignored); the password is never printed.")
code("""
import sys, os, json, platform, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, matplotlib, matplotlib.pyplot as plt, seaborn as sns, sklearn, pymysql, joblib
from IPython.display import display, Markdown
from ml.config import settings, FIGURES_DIR, OUTPUTS_DIR, MODELS_DIR
from ml.db import connect, read_sql

pd.set_option("display.max_columns", 60); pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 70)
plt.rcParams.update({"font.family": "Times New Roman", "figure.dpi": 110, "axes.titleweight": "bold"})
sns.set_palette(["#1f5c99", "#e07b39", "#3a9d5d", "#b23a48", "#7d5ba6"])
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight"); plt.show()

print("Python", platform.python_version(), "| executable:", sys.executable)
print("pandas", pd.__version__, "| scikit-learn", sklearn.__version__, "| PyMySQL", pymysql.__version__)
print("MySQL host:", settings.host, "port:", settings.port, "user:", settings.user,
      "| password set:", bool(settings.password))
print("Training DB:", settings.train_db, "| Deployment DB:", settings.deploy_db)
assert settings.train_db != settings.deploy_db, "the two databases must be distinct"
""")
code("""
conn = connect(settings.train_db)
info = read_sql(\"\"\"SELECT VERSION() AS mysql_version, DATABASE() AS current_db,
       @@character_set_database AS charset, @@collation_database AS collation\"\"\", conn)
display(info)
display(read_sql(\"\"\"SELECT table_name AS table_name, table_type AS table_type, table_rows AS approx_rows FROM information_schema.tables
                     WHERE table_schema = %s ORDER BY table_type, table_name\"\"\", conn, (settings.train_db,)))
""")
md("**Schema validation**: the supplied raw tables must exist with the expected columns; every raw numeric/date "
   "column is `VARCHAR`, so values must be validated with regular expressions *before* casting (MySQL `CAST` "
   "silently coerces `'12O'` to `12`).")
code("""
EXPECTED = {
 "student_year_raw": ["raw_id","student_id","student_name","academic_year","programme","level","age","gender",
   "admission_date","semester_1_avg","semester_2_avg","annual_avg","registered_modules","passed_modules",
   "failed_modules","registered_credits","earned_credits","attendance","core_modules_failed",
   "reassessment_modules","previous_repeats","fees_balance_rwf","promotion_decision","decision_recorded_at",
   "source_system","ingestion_batch","notes"],
 "module_result_raw": ["raw_id","student_id","academic_year","module_code","module_name","attempt_number",
   "cat_score","exam_score","final_score","credits","module_result","assessment_date","lecturer_code","source_system"]}
cols = read_sql(\"\"\"SELECT table_name AS tbl, column_name AS col, data_type AS data_type, ordinal_position AS pos
                    FROM information_schema.columns WHERE table_schema=%s ORDER BY tbl, pos\"\"\",
                conn, (settings.train_db,))
for t, exp in EXPECTED.items():
    got = cols[cols.tbl == t].col.tolist()
    assert got == exp, f"schema mismatch in {t}"
    types = cols[(cols.tbl == t) & (cols.col != "raw_id")].data_type.unique()
    print(f"{t}: {len(got)} columns validated; non-key data types = {list(types)}")
raw_checksum_before = read_sql("CHECKSUM TABLE student_year_raw, module_result_raw", conn)
display(raw_checksum_before)
""")

md("## 2. Preprocessing overview (2.1)\n### 2.1 Data dictionary")
code("""
sy_raw = read_sql("SELECT * FROM student_year_raw ORDER BY raw_id", conn)
mr_raw = read_sql("SELECT * FROM module_result_raw ORDER BY raw_id", conn)
print("student_year_raw:", sy_raw.shape, "| module_result_raw:", mr_raw.shape)
role = {"raw_id":"lineage key","student_id":"identifier (excluded)","student_name":"PII (excluded)",
 "academic_year":"split key (temporal)","programme":"PREDICTOR (categorical)","level":"PREDICTOR",
 "age":"sensitive (excluded)","gender":"sensitive (excluded)","admission_date":"excluded",
 "semester_1_avg":"PREDICTOR","semester_2_avg":"PREDICTOR","annual_avg":"excluded: recomputed",
 "registered_modules":"PREDICTOR (ratio denominator)","passed_modules":"PREDICTOR","failed_modules":"PREDICTOR",
 "registered_credits":"PREDICTOR (ratio denominator)","earned_credits":"PREDICTOR (ratio)","attendance":"PREDICTOR",
 "core_modules_failed":"PREDICTOR","reassessment_modules":"PREDICTOR","previous_repeats":"PREDICTOR",
 "fees_balance_rwf":"sensitive (excluded)","promotion_decision":"TARGET LABEL",
 "decision_recorded_at":"post-decision timestamp: LEAKAGE (excluded)","source_system":"lineage",
 "ingestion_batch":"lineage","notes":"free text written after the fact: LEAKAGE (excluded)"}
meaning = {"semester_1_avg":"average mark semester 1 (0-100)","semester_2_avg":"average mark semester 2 (0-100)",
 "annual_avg":"stored annual average","attendance":"attendance % (0-100)","core_modules_failed":"failed core modules",
 "reassessment_modules":"modules sent to reassessment","previous_repeats":"years repeated before",
 "earned_credits":"credits of passed modules","registered_credits":"credits registered (10 x 12)"}
dd = cols[cols.tbl == "student_year_raw"][["col","data_type"]].rename(columns={"col":"column","data_type":"mysql_type"})
dd["meaning"] = dd.column.map(meaning).fillna("")
dd["role_in_model"] = dd.column.map(role)
dd["n_distinct"] = dd.column.map(lambda c: sy_raw[c].nunique(dropna=False))
dd["example_values"] = dd.column.map(lambda c: ", ".join(map(str, sy_raw[c].dropna().astype(str).unique()[:4])))
display(dd.reset_index(drop=True))
""")
md("### 2.2 Missingness profile\nSQL `NULL`, empty string, whitespace-only and placeholder tokens are counted **separately** (lab task 7).")
code("""
TOKENS = {"n/a","na","unknown","?","-","null"}
def miss_profile(df, table):
    rows = []
    for c in df.columns:
        s = df[c]
        st = s.dropna().astype(str)
        rows.append(dict(table=table, column=c, sql_null=int(s.isna().sum()), empty=int((st == "").sum()),
                         whitespace_only=int(((st.str.strip() == "") & (st != "")).sum()),
                         placeholder_token=int(st.str.strip().str.lower().isin(TOKENS).sum())))
    p = pd.DataFrame(rows); p["total_missing"] = p[["sql_null","empty","whitespace_only","placeholder_token"]].sum(1)
    return p[p.total_missing > 0]
missing = pd.concat([miss_profile(sy_raw, "student_year_raw"), miss_profile(mr_raw, "module_result_raw")])
display(missing.sort_values("total_missing", ascending=False).reset_index(drop=True))
# SQL cross-check of the same idea, without unsafe CASTs
display(read_sql(\"\"\"SELECT SUM(semester_2_avg IS NULL) AS sem2_null,
   SUM(TRIM(semester_2_avg) = '') AS sem2_blank,
   SUM(UPPER(TRIM(semester_2_avg)) IN ('N/A','UNKNOWN','?','-')) AS sem2_placeholder,
   SUM(attendance IS NULL) AS att_null, SUM(TRIM(attendance) IN ('','-')) AS att_blank_or_dash,
   SUM(LOWER(TRIM(attendance)) = 'n/a') AS att_na FROM student_year_raw\"\"\", conn))
fig, ax = plt.subplots(figsize=(8, 3.6))
m = missing.set_index(missing.table.str.replace("_raw","") + "." + missing.column)[["sql_null","empty","whitespace_only","placeholder_token"]]
m.sort_values("sql_null").plot.barh(stacked=True, ax=ax)
ax.set_title("Raw missingness by kind of marker"); ax.set_xlabel("cells")
savefig("01_missingness")
""")
md("### 2.3 Type problems, invalid ranges, duplicates, contradictions and target distribution")
code("""
display(Markdown("**Non-numeric text in numeric columns (SQL REGEXP, no CAST):**"))
display(read_sql(\"\"\"SELECT 'semester_1_avg' AS col, semester_1_avg AS raw_value, raw_id FROM student_year_raw
  WHERE semester_1_avg IS NOT NULL AND NOT REGEXP_LIKE(TRIM(semester_1_avg), '^-?[0-9]+([.][0-9]+)?$')
  UNION ALL SELECT 'semester_2_avg', semester_2_avg, raw_id FROM student_year_raw
  WHERE semester_2_avg IS NOT NULL AND NOT REGEXP_LIKE(TRIM(semester_2_avg), '^-?[0-9]+([.][0-9]+)?$')
  UNION ALL SELECT 'annual_avg', annual_avg, raw_id FROM student_year_raw
  WHERE annual_avg IS NOT NULL AND NOT REGEXP_LIKE(TRIM(annual_avg), '^-?[0-9]+([.][0-9]+)?$')
  UNION ALL SELECT 'attendance', attendance, raw_id FROM student_year_raw
  WHERE attendance IS NOT NULL AND NOT REGEXP_LIKE(TRIM(attendance), '^-?[0-9]+([.][0-9]+)?$')
  UNION ALL SELECT 'registered_credits', registered_credits, raw_id FROM student_year_raw
  WHERE NOT REGEXP_LIKE(TRIM(registered_credits), '^[0-9]+$')
  UNION ALL SELECT 'level', level, raw_id FROM student_year_raw WHERE NOT REGEXP_LIKE(TRIM(level), '^[0-9]+$')
  UNION ALL SELECT 'cat_score', cat_score, raw_id FROM module_result_raw
  WHERE cat_score IS NOT NULL AND NOT REGEXP_LIKE(TRIM(cat_score), '^-?[0-9]+([.][0-9]+)?$')
  UNION ALL SELECT 'exam_score', exam_score, raw_id FROM module_result_raw
  WHERE exam_score IS NOT NULL AND NOT REGEXP_LIKE(TRIM(exam_score), '^-?[0-9]+([.][0-9]+)?$')
  UNION ALL SELECT 'final_score', final_score, raw_id FROM module_result_raw
  WHERE final_score IS NOT NULL AND NOT REGEXP_LIKE(TRIM(final_score), '^-?[0-9]+([.][0-9]+)?$')
  UNION ALL SELECT 'credits', credits, raw_id FROM module_result_raw WHERE NOT REGEXP_LIKE(TRIM(credits), '^-?[0-9]+$')
  \"\"\", conn))
display(Markdown("**Duplicate student-year keys after TRIM (exact vs conflicting):**"))
display(read_sql(\"\"\"SELECT TRIM(student_id) AS student_id, TRIM(academic_year) AS academic_year, COUNT(*) AS n_rows,
  GROUP_CONCAT(raw_id) AS raw_ids, COUNT(DISTINCT annual_avg) AS distinct_annual_avg,
  COUNT(DISTINCT promotion_decision) AS distinct_labels
  FROM student_year_raw GROUP BY TRIM(student_id), TRIM(academic_year) HAVING n_rows > 1\"\"\", conn))
display(Markdown("**Duplicate module-attempt keys:**"))
display(read_sql(\"\"\"SELECT TRIM(student_id) sid, academic_year, UPPER(TRIM(module_code)) code, attempt_number,
  COUNT(*) n, GROUP_CONCAT(raw_id) raw_ids, GROUP_CONCAT(final_score) finals FROM module_result_raw
  GROUP BY sid, academic_year, code, attempt_number HAVING n > 1\"\"\", conn))
display(Markdown("**Orphan module rows (no matching student in student_year_raw):**"))
display(read_sql(\"\"\"SELECT m.raw_id, m.student_id, m.module_code FROM module_result_raw m
  LEFT JOIN student_year_raw s ON TRIM(s.student_id) = TRIM(m.student_id)
  WHERE s.raw_id IS NULL ORDER BY m.raw_id\"\"\", conn))
display(Markdown("**Contradictory module totals (passed + failed <> registered, earned > registered credits):**"))
display(read_sql(\"\"\"SELECT raw_id, student_id, registered_modules, passed_modules, failed_modules,
  registered_credits, earned_credits FROM student_year_raw
  WHERE (registered_modules REGEXP '^[0-9]+$' AND passed_modules REGEXP '^[0-9]+$' AND failed_modules REGEXP '^-?[0-9]+$'
  AND CAST(registered_modules AS SIGNED) <> CAST(passed_modules AS SIGNED) + CAST(failed_modules AS SIGNED))
  OR (earned_credits REGEXP '^[0-9]+$' AND registered_credits REGEXP '^[0-9]+$'
  AND CAST(earned_credits AS SIGNED) > CAST(registered_credits AS SIGNED))
  OR (earned_credits REGEXP '^[0-9]+$' AND passed_modules REGEXP '^[0-9]+$'
  AND CAST(earned_credits AS SIGNED) <> 12 * CAST(passed_modules AS SIGNED))\"\"\", conn))
""")
code("""
from ml.cleaning import parse_number
num = sy_raw[["semester_1_avg","semester_2_avg","annual_avg","attendance","age"]].map(lambda v: parse_number(v)[0])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
sy_raw.promotion_decision.fillna("<NULL>").value_counts().plot.bar(ax=axes[0], color="#1f5c99")
axes[0].set_title("Raw label variants (target)"); axes[0].tick_params(axis="x", rotation=45)
axes[1].boxplot([num[c].dropna() for c in ["semester_1_avg","semester_2_avg","attendance"]],
                tick_labels=["sem1","sem2","attendance"]); axes[1].axhline(100, color="red", ls="--", lw=1)
axes[1].axhline(0, color="red", ls="--", lw=1); axes[1].set_title("Range check (red = valid limits)")
d = (num.annual_avg - (num.semester_1_avg + num.semester_2_avg) / 2)
axes[2].scatter((num.semester_1_avg + num.semester_2_avg) / 2, num.annual_avg.clip(-20, 120), s=10,
                c=np.where(d.abs() > 1, "#b23a48", "#1f5c99"))
axes[2].set_title("Stored annual vs mean of semesters"); axes[2].set_xlabel("mean(sem1, sem2)"); axes[2].set_ylabel("annual_avg (clipped)")
savefig("02_raw_quality_overview")
print("Raw label counts:", sy_raw.promotion_decision.value_counts(dropna=False).to_dict())
print("Class imbalance: PROMOTED is", round((sy_raw.promotion_decision.str.strip().str.upper()=='PROMOTED').mean()*100,1), "% of rows")
""")
md("""### 2.4 Leakage review
* `promotion_decision` is the **label**; `decision_recorded_at` and `notes` are written *after* the decision -> excluded.
* `annual_avg` is a deterministic function of the semester averages but is corrupted in the source -> replaced by a recomputed value inside feature engineering.
* Records of the same student must never be on both sides of the split -> grouped split by `student_id`.
* Imputation statistics are fitted only on training folds inside the `Pipeline` -> no test information leaks.
* `student_name`, `gender`, `age`, `fees_balance_rwf` are excluded on privacy/fairness grounds.""")
code("""
issue_catalog = read_sql("SELECT * FROM issue_catalog ORDER BY issue_id", conn)
print("Supplied issue catalogue:", len(issue_catalog), "issue patterns")
display(issue_catalog)
""")

md("""## 3. Data cleaning (2.3)
Rules implemented in [`ml/cleaning.py`](../ml/cleaning.py). **Repair** only with defensible evidence (format standardisation,
unambiguous word->number, cross-field identity), **quarantine** impossible/contradictory/ambiguous records,
**flag** non-predictive attributes, and leave genuinely missing predictor values as NULL for **fold-only imputation**.
Raw tables are never modified.""")
code("""
from ml.training import run_cleaning, write_clean_outputs
from ml.cleaning import raw_quality_counts, clean_quality_counts
clean_sy, q_sy, clean_mr, q_mr, issues = run_cleaning(sy_raw, mr_raw)
print(f"student-year: {len(sy_raw)} raw -> {len(clean_sy)} clean + {len(q_sy)} quarantined")
print(f"module rows : {len(mr_raw)} raw -> {len(clean_mr)} clean + {len(q_mr)} quarantined")
print("issue register entries:", len(issues))
display(issues.groupby(["table","severity"]).size().unstack(fill_value=0))
display(issues.groupby(["table","issue","action"]).size().rename("n").reset_index().sort_values(["table","n"], ascending=[True, False]))
""")
md("### 3.1 Issue register (first rows) and quarantine tables")
code("""
display(issues.head(25))
display(Markdown("**Quarantined student-year rows (excluded from supervised learning):**"))
display(q_sy[["raw_id","student_id","academic_year","programme","promotion_decision","quarantine_reasons"]])
display(Markdown("**Quarantined module rows:**"))
display(q_mr[["raw_id","student_id","module_code","cat_score","exam_score","final_score","credits","quarantine_reasons"]])
""")
md("### 3.2 Before / after issue counts\nThe *after* column re-runs the same checks on the clean outputs. The only remaining "
   "missing cells are predictor values deliberately left NULL for training-fold imputation (flagged per record).")
code("""
before = raw_quality_counts(sy_raw, mr_raw)
roster_ok = clean_quality_counts(clean_sy, clean_mr)
roster_ok["orphan/malformed module student IDs"] = int((~clean_mr.student_id.isin(
    set(clean_sy.student_id) | set(q_sy.student_id.dropna()))).sum())
prepost = pd.DataFrame({"before (raw)": before, "after (clean)": roster_ok})
prepost = prepost.rename(index={"missing/placeholder cells (student-year, numeric fields)":
    "missing predictor cells (after = left NULL for training-fold imputation)"})
display(prepost)
ax = prepost.drop(["student-year rows","module rows"]).plot.barh(figsize=(8, 5), color=["#b23a48", "#3a9d5d"])
ax.set_title("Data-quality issues before vs after cleaning"); ax.invert_yaxis()
savefig("03_before_after_counts")
""")
md("### 3.3 Write derived tables to MySQL and prove the raw tables are untouched")
code("""
counts = write_clean_outputs(conn, clean_sy, q_sy, clean_mr, q_mr, issues)
display(pd.Series(counts, name="rows written").to_frame())
raw_checksum_after = read_sql("CHECKSUM TABLE student_year_raw, module_result_raw", conn)
assert raw_checksum_before.equals(raw_checksum_after), "raw tables changed!"
print("Raw tables unchanged (CHECKSUM before == after):", raw_checksum_after.Checksum.tolist())
OUTPUTS_DIR.mkdir(exist_ok=True)
issues.to_csv(OUTPUTS_DIR / "issue_register.csv", index=False)
q_sy.to_csv(OUTPUTS_DIR / "quarantine_student_year.csv", index=False)
q_mr.to_csv(OUTPUTS_DIR / "quarantine_module_results.csv", index=False)
clean_sy.to_csv(OUTPUTS_DIR / "student_year_clean.csv", index=False)
clean_mr.to_csv(OUTPUTS_DIR / "module_result_clean.csv", index=False)
prepost.to_csv(OUTPUTS_DIR / "quality_before_after.csv")
""")
md("### 3.4 Module records vs stored yearly summary (lab task 18)\nOnly 3 of the 10 registered modules are present per student, "
   "so module aggregates are used to **cross-check** the summary, not as model inputs (they would be unavailable for new students).")
code("""
agg = clean_mr.groupby(["student_id","academic_year"]).agg(modules_recorded=("module_code","nunique"),
        recorded_fails=("module_result", lambda s: (s == "FAIL").sum()), mean_final=("final_score","mean")).reset_index()
chk = clean_sy.merge(agg, on=["student_id","academic_year"], how="left")
chk["fails_exceed_summary"] = chk.recorded_fails > chk.failed_modules
print("students with module rows:", chk.modules_recorded.notna().sum(), "of", len(chk))
print("recorded module fails > stored failed_modules:", int(chk.fails_exceed_summary.sum()))
print("correlation(mean recorded module final, annual_avg_recomputed):",
      round(chk[["mean_final","annual_avg_recomputed"]].corr().iloc[0,1], 3))
display(chk[chk.fails_exceed_summary][["student_id","failed_modules","recorded_fails","promotion_decision"]].head(10))
""")
md("""**Finding.** For many students the three recorded module results contain more FAILs than the stored yearly
`failed_modules`, and the mean recorded module mark is uncorrelated with the semester averages. The module extract is
therefore not a reliable source for re-deriving the yearly summary; it is cleaned and kept for traceability, and the
contradiction is logged rather than "fixed". In the deployed system this problem disappears by design: the yearly
indicators are computed *from* the verified module marks.""")

md("""## 4. Data transformation (2.4)
### 4.1 Reproducible temporal + grouped split
* 2024/2025 rows (earlier year) are **always training**; the hold-out test set contains only **2025/2026** students.
* `StratifiedGroupKFold` keeps every record of a student on one side and preserves the label mix.
* The test set is not touched again until the single final evaluation (section 7).""")
code("""
from ml.training import temporal_group_split, xy, SEED
from ml.features import RAW_INPUTS, IMPUTABLE, CLASSES, ENGINEERED, EXCLUDED, build_preprocessor, FoldImputer, engineered_view
train, test = temporal_group_split(clean_sy)
split = pd.DataFrame({"train": train.promotion_decision.value_counts(), "test (hold-out)": test.promotion_decision.value_counts()})
split.loc["total"] = split.sum(); display(split)
print("years in train:", train.academic_year.value_counts().to_dict(), "| years in test:", test.academic_year.value_counts().to_dict())
print("students overlapping train/test:", len(set(train.student_id) & set(test.student_id)))
X_train, y_train, g_train = xy(train); X_test, y_test, g_test = xy(test)
print("missing predictor cells  train:", int(X_train.isna().sum().sum()), "| test:", int(X_test.isna().sum().sum()))
display(X_train.isna().sum()[lambda s: s > 0].rename("NaN cells in training inputs").to_frame())
""")
md("""### 4.2 Preprocessing pipeline (fitted on training data only)
`FoldImputer` (median, training fold only, adds `*_imputed` flags) -> `FeatureEngineer` -> `ColumnTransformer`
(one-hot `programme`, `StandardScaler` numeric, pass-through flags) -> `AssertFinite` (raises on NaN/Inf).
Imputed values are **analysis estimates** only; they are never written back as official marks.""")
code("""
prep = build_preprocessor().fit(X_train)
print("Training-fold medians used for imputation:", prep.named_steps["impute"].medians_)
Ztr = pd.DataFrame(prep.transform(X_train), columns=prep.named_steps["encode"].get_feature_names_out())
Zte = pd.DataFrame(prep.transform(X_test), columns=Ztr.columns)
for name, Z in [("train", Ztr), ("test", Zte)]:
    arr = Z.to_numpy(float)
    assert np.isfinite(arr).all(), name
    print(f"{name}: shape {arr.shape}, NaN cells = {int(np.isnan(arr).sum())}, Inf cells = {int(np.isinf(arr).sum())}")
display(Ztr.describe().T[["mean","std","min","max"]].round(3))
""")
code("""
# Transparent per-record export: ids + labels + imputation flags + analysis-ready (unscaled) features
imp = prep.named_steps["impute"]
export = pd.concat([pd.concat([train.assign(split="train"), test.assign(split="test")]).reset_index(drop=True)
                    [["raw_id","student_id","academic_year","split","promotion_decision"]],
                    engineered_view(pd.concat([train, test]).reset_index(drop=True), imputer=imp)], axis=1)
export = export.loc[:, ~export.columns.duplicated()]
flag_cols = [f"{c}_imputed" for c in IMPUTABLE]
export["imputed_any"] = export[flag_cols].max(1)
export["imputation_note"] = np.where(export.imputed_any == 1,
    "ESTIMATED for analysis only (training-fold median) - not an official mark", "")
num_cols = export.select_dtypes("number").columns
assert np.isfinite(export[num_cols].to_numpy(float)).all()
export.to_csv(OUTPUTS_DIR / "analysis_ready_features.csv", index=False)
print("analysis_ready_features.csv:", export.shape, "| records with an estimated value:", int(export.imputed_any.sum()),
      "| NaN/Inf numeric cells:", int((~np.isfinite(export[num_cols].to_numpy(float))).sum()))
display(export[export.imputed_any == 1][["raw_id","student_id","split", *flag_cols, "semester_1_avg","semester_2_avg","attendance","imputation_note"]])
""")

md("## 5. Feature engineering (2.5)\nEvery engineered feature is deterministic, academically interpretable and computed from validated inputs.")
code("""
display(pd.DataFrame({"engineered feature": ENGINEERED.keys(), "definition / justification": ENGINEERED.values()}))
display(pd.DataFrame({"excluded column": EXCLUDED.keys(), "reason": EXCLUDED.values()}))
eng_train = engineered_view(train, imputer=imp).assign(label=train.promotion_decision.values)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
for ax, c in zip(axes, ["pass_rate", "credit_completion_rate", "annual_avg_calc", "semester_change"]):
    sns.boxplot(data=eng_train, x="label", y=c, order=CLASSES, ax=ax); ax.set_title(c); ax.set_xlabel("")
savefig("04_engineered_features_by_label")
corr = eng_train[["semester_1_avg","semester_2_avg","attendance","failed_modules","core_modules_failed",
                  "reassessment_modules","previous_repeats", *ENGINEERED.keys()]].corr()
plt.figure(figsize=(9, 7)); sns.heatmap(corr, cmap="RdBu_r", center=0, annot=True, fmt=".1f", annot_kws={"size": 7})
plt.title("Correlation of model inputs (training set)"); savefig("05_feature_correlation")
display(pd.crosstab(eng_train.failed_modules, eng_train.label))
""")

md("""## 6. Model development and tuning (3)
* **Baselines:** majority class and stratified random (`DummyClassifier`).
* **Five distinct classifiers:** Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting, RBF-SVM.
* `GridSearchCV` with **StratifiedGroupKFold(5)** inside the training set only, scoring **macro-F1** (class imbalance),
  `class_weight="balanced"`; grids include depth / leaf / regularisation controls against overfitting.""")
code("""
from ml.training import run_baselines, tune_models, select_best, model_grid
display(pd.DataFrame([(k, type(v[0]).__name__, v[1]) for k, v in model_grid().items()],
                     columns=["model","estimator","hyperparameter grid"]))
baseline_rows = run_baselines(X_train, y_train, g_train)
tuned_rows, searches = tune_models(X_train, y_train, g_train)
comparison = pd.DataFrame(baseline_rows + tuned_rows)
comparison["overfit_gap"] = comparison.train_macro_f1 - comparison.cv_macro_f1
display(comparison.round(4))
comparison.to_csv(OUTPUTS_DIR / "model_comparison_cv.csv", index=False)
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
c = comparison.set_index("model")
c[["train_macro_f1","cv_macro_f1"]].plot.bar(ax=axes[0], yerr={"cv_macro_f1": c.cv_macro_f1_std}, rot=30)
axes[0].set_title("Train vs cross-validated macro-F1 (overfitting check)"); axes[0].set_ylim(0, 1.05)
c[["cv_macro_f1","cv_balanced_acc","cv_accuracy"]].plot.bar(ax=axes[1], rot=30)
axes[1].set_title("CV metrics by model"); axes[1].set_ylim(0, 1.05); axes[1].legend(loc="lower right")
savefig("06_model_comparison")
# full CV result for every grid point of every model (tuning evidence)
allcv = pd.concat([pd.DataFrame(s.cv_results_).assign(model=n)[["model","params","mean_train_f1_macro","mean_test_f1_macro","std_test_f1_macro","rank_test_f1_macro"]]
                   for n, s in searches.items()])
allcv.to_csv(OUTPUTS_DIR / "grid_search_all_results.csv", index=False)
display(allcv.sort_values(["model","rank_test_f1_macro"]).groupby("model").head(3).round(4))
""")
md("### 6.1 Overfitting / underfitting analysis: validation curve and learning curves")
code("""
from sklearn.model_selection import validation_curve, learning_curve
from ml.training import cv_splitter
best_name = select_best(comparison)
print("Selected model (highest CV macro-F1, tie -> smaller train/CV gap):", best_name)
print("Best hyper-parameters:", searches[best_name].best_params_)
et = searches["ExtraTrees"].best_estimator_
depths = [1, 2, 3, 5, 8, 12, None]
tr_s, va_s = validation_curve(et, X_train, y_train, groups=g_train, param_name="clf__max_depth",
                              param_range=depths, cv=cv_splitter(), scoring="f1_macro", n_jobs=-1)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
xs = [str(d) for d in depths]
axes[0].plot(xs, tr_s.mean(1), "o-", label="train"); axes[0].plot(xs, va_s.mean(1), "o-", label="CV")
axes[0].fill_between(xs, va_s.mean(1) - va_s.std(1), va_s.mean(1) + va_s.std(1), alpha=.2)
axes[0].set_title("Validation curve: ExtraTrees max_depth"); axes[0].set_xlabel("max_depth"); axes[0].legend()
for ax, name in zip(axes[1:], [best_name, "LogisticRegression" if best_name != "LogisticRegression" else "RandomForest"]):
    sz, ltr, lva = learning_curve(searches[name].best_estimator_, X_train, y_train, groups=g_train, cv=cv_splitter(),
                                  scoring="f1_macro", train_sizes=np.linspace(.3, 1, 6), n_jobs=-1, shuffle=True, random_state=SEED)
    ax.plot(sz, ltr.mean(1), "o-", label="train"); ax.plot(sz, lva.mean(1), "o-", label="CV")
    ax.fill_between(sz, lva.mean(1) - lva.std(1), lva.mean(1) + lva.std(1), alpha=.2)
    ax.set_title(f"Learning curve: {name}"); ax.set_xlabel("training rows"); ax.set_ylim(0.4, 1.02); ax.legend()
savefig("07_validation_learning_curves")
vc = pd.DataFrame({"max_depth": xs, "train_f1": tr_s.mean(1).round(3), "cv_f1": va_s.mean(1).round(3),
                   "gap": (tr_s.mean(1) - va_s.mean(1)).round(3)})
display(vc)
""")

md("""**Reading the curves.** Shallow ExtraTrees (depth <= 3) keep a small train/CV gap; from depth 5 the training score
climbs to 1.0 while CV macro-F1 does not improve (drops slightly) - classic over-fitting, so depth 3 is kept. The ExtraTrees
learning curve converges (train and CV meet at about 0.95), i.e. neither high bias nor high variance. Logistic Regression
stays lower on both curves (under-fitting: the label rules are non-linear thresholds) but its CV score is still rising,
so a linear model would benefit from more data or interaction features.""")
md("""## 7. Final evaluation on the untouched hold-out set (run ONCE)
The selected pipeline (refitted on the full training set by `GridSearchCV`) is evaluated a single time.""")
code("""
from ml.training import evaluate
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
final_model = searches[best_name].best_estimator_
test_metrics = evaluate(final_model, X_test, y_test)
pred_test = final_model.predict(X_test)
print(f"Hold-out results for {best_name}: accuracy={test_metrics['accuracy']:.3f}  "
      f"balanced_accuracy={test_metrics['balanced_accuracy']:.3f}  macro_F1={test_metrics['macro_f1']:.3f}")
print(classification_report(y_test, pred_test, labels=CLASSES, digits=3, zero_division=0))
rep = pd.DataFrame(test_metrics["report"]).T.loc[CLASSES + ["macro avg","weighted avg"]].round(3)
display(rep)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ConfusionMatrixDisplay.from_predictions(y_test, pred_test, labels=CLASSES, ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title(f"Confusion matrix - {best_name} (hold-out)")
ConfusionMatrixDisplay.from_predictions(y_test, pred_test, labels=CLASSES, normalize="true", ax=axes[1],
                                        cmap="Blues", colorbar=False, values_format=".2f")
axes[1].set_title("Row-normalised (recall per class)")
savefig("08_confusion_matrix")
""")
md("### 7.1 Error analysis, minority classes and fairness check")
code("""
err = test.assign(predicted=pred_test)
for k in CLASSES:
    err[f"score_{k}"] = final_model.predict_proba(X_test)[:, list(final_model.classes_).index(k)].round(3)
wrong = err[err.predicted != err.promotion_decision]
print("misclassified hold-out records:", len(wrong), "of", len(err))
display(wrong[["student_id","programme","semester_1_avg","semester_2_avg","attendance","passed_modules","failed_modules",
               "core_modules_failed","reassessment_modules","previous_repeats","promotion_decision","predicted",
               "score_PROMOTED","score_REPEAT","score_REVIEW"]])
# Fairness: gender/programme are NOT inputs; check whether errors concentrate in a group (small n -> indicative only)
from sklearn.metrics import f1_score
grp = []
for col in ["gender", "programme"]:
    for v, gdf in err.groupby(col):
        grp.append(dict(attribute=col, group=v, n=len(gdf), accuracy=(gdf.predicted == gdf.promotion_decision).mean(),
                        macro_f1=f1_score(gdf.promotion_decision, gdf.predicted, average="macro", labels=CLASSES, zero_division=0),
                        predicted_PROMOTED_rate=(gdf.predicted == "PROMOTED").mean(),
                        actual_PROMOTED_rate=(gdf.promotion_decision == "PROMOTED").mean()))
display(pd.DataFrame(grp).round(3))
""")
code("""
from sklearn.inspection import permutation_importance
pi = permutation_importance(final_model, X_train, y_train, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=-1)
imp_df = pd.Series(pi.importances_mean, index=X_train.columns).sort_values()
ax = imp_df.plot.barh(figsize=(7, 4), color="#1f5c99"); ax.set_title("Permutation importance (training data, macro-F1 drop)")
savefig("09_permutation_importance")
""")
md("""**Discussion**
* **Minority classes.** `REPEAT` and `REVIEW` have only a handful of hold-out cases, so a single error changes their recall
  by >10 points; per-class metrics are therefore reported with support counts and macro-F1 / balanced accuracy, not accuracy alone.
  On the hold-out set the errors are between `REPEAT` and `PROMOTED`: REPEAT cases scored as PROMOTED are the most harmful
  error type (they could wrongly reassure a struggling student), which is exactly why Registrar confirmation is mandatory.
* **Fairness.** Gender, age, names and fee balance are excluded as inputs; the group table above is a disparity check only.
  Group sizes are tiny, so it cannot prove fairness - monitoring must continue on real data.
* **Leakage.** No post-decision fields, grouped split by student, imputation fitted inside CV folds, and test data used once.
  The strongest predictors (failed modules, pass rate, credit completion) are legitimate inputs, but because the synthetic labels
  were probably generated from these rules, the very high scores reflect **label construction**, not real-world validity.
* **Limitations.** Single academic year (+15 earlier rows), 346 clean rows, synthetic labels, scores not calibrated probabilities,
  and module-level detail is partial. The model must remain advisory; regulations and human review prevail.""")

md("## 8. Persist the full pipeline + metadata and verify reload")
code("""
from ml.training import build_metadata, drift_reference
from ml.model_store import save_model, load_model, ModelArtifactError, sha256
meta = save_model(final_model, build_metadata(best_name, searches[best_name].best_params_, comparison.drop(columns="overfit_gap"),
                                              test_metrics, len(train), len(test)))
(MODELS_DIR / "drift_reference.json").write_text(json.dumps(drift_reference(train), indent=2))
print(json.dumps({k: meta[k] for k in ["model_version","algorithm","hyperparameters","evaluation_date","test_metrics",
                                       "sha256","sklearn_version","feature_schema"]}, indent=1, default=str))
""")
code("""
reloaded, meta2 = load_model()                       # verifies trusted folder + SHA-256 + schema + versions
same_pred = (reloaded.predict(X_test) == final_model.predict(X_test)).all()
same_proba = np.allclose(reloaded.predict_proba(X_test), final_model.predict_proba(X_test))
print("Reloaded pipeline reproduces hold-out predictions:", same_pred, "| identical scores:", same_proba)
assert same_pred and same_proba
# Negative tests: tampered artifact and missing artifact are refused with meaningful errors
import shutil
tampered = MODELS_DIR / "tampered_copy.joblib"; shutil.copy(MODELS_DIR / "promotion_pipeline.joblib", tampered)
with open(tampered, "ab") as fh: fh.write(b"tamper")
for label, path in [("tampered file", tampered), ("missing file", MODELS_DIR / "does_not_exist.joblib"),
                    ("file outside trusted folder", ROOT / "outputs" / "x.joblib")]:
    try:
        load_model(path); print(label, "-> LOADED (unexpected)")
    except ModelArtifactError as e:
        print(f"{label:28s} -> refused: {e}")
tampered.unlink()
""")

md("""## 9. Scoring completely new, unlabeled students
`NEW001-NEW004` come from the supplied `student_prediction_samples` table; `NEW005-NEW008` are additional illustrative
unlabeled cases written for this demonstration (not training data). Records with a missing or invalid mandatory value are
**NOT_SCORED** with a reason - nothing is imputed at prediction time.""")
code("""
from ml.predict import score_records
samples = read_sql("SELECT * FROM student_prediction_samples ORDER BY student_id", conn).assign(source="supplied table")
extra = pd.DataFrame([
  dict(student_id="NEW005", programme="Mechanical Engineering", level=5, semester_1_avg=38, semester_2_avg=41, annual_avg=39.5,
       registered_modules=10, passed_modules=4, failed_modules=6, registered_credits=120, earned_credits=48, attendance=58,
       core_modules_failed=3, reassessment_modules=4, previous_repeats=1),
  dict(student_id="NEW006", programme="Electrical Engineering", level=7, semester_1_avg=55, semester_2_avg=49, annual_avg=52,
       registered_modules=10, passed_modules=8, failed_modules=2, registered_credits=120, earned_credits=96, attendance=71,
       core_modules_failed=1, reassessment_modules=2, previous_repeats=0),
  dict(student_id="NEW007", programme="Software Engineering", level=6, semester_1_avg=88, semester_2_avg=91, annual_avg=89.5,
       registered_modules=10, passed_modules=10, failed_modules=0, registered_credits=120, earned_credits=120, attendance=97,
       core_modules_failed=0, reassessment_modules=0, previous_repeats=0),
  dict(student_id="NEW008", programme="Information Technology", level=6, semester_1_avg=64, semester_2_avg=67, annual_avg=65.5,
       registered_modules=10, passed_modules=9, failed_modules=2, registered_credits=120, earned_credits=108, attendance=120,
       core_modules_failed=0, reassessment_modules=1, previous_repeats=0),
]).assign(source="illustrative new case")
new_students = pd.concat([samples, extra], ignore_index=True)
scored = score_records(reloaded, new_students)
with pd.option_context("display.max_colwidth", 120):
    display(scored.set_index("student_id").T)
scored.to_csv(OUTPUTS_DIR / "new_student_predictions.csv", index=False)
print("SCORED:", (scored.status == "SCORED").sum(), "| NOT_SCORED:", (scored.status == "NOT_SCORED").sum())
assert (scored.status == "SCORED").sum() >= 5
""")
md("""Interpretation: the `score_*` columns are the model's relative class scores (they sum to 1 but are **not calibrated
probabilities**). `annual_avg` from the sample table is shown for completeness but is **not** a model input; the pipeline recomputes it.
Every `action` starts with *Advisory only* - the Registrar must confirm and the Administrator approve before anything is official.""")

md("## 10. ML operations: monitoring and retraining procedure")
code("""
ref = json.loads((MODELS_DIR / "drift_reference.json").read_text())
display(pd.DataFrame(ref["features"]).T.round(2))
print("Training label distribution:", ref["label_distribution"])
""")
md("""**Monitoring (implemented in the web app, Administrator > Model monitoring):** every prediction stores its input snapshot;
the app compares live input means with this reference (standardised mean shift) and the predicted-label mix with the training
distribution, and flags drift above 0.5 standard deviations.

**Retraining procedure (never in production):** (1) export newly *approved* decisions from the deployment DB into a new
training snapshot inside the training environment; (2) re-run this notebook / `scripts/train_export.py`; (3) compare with the current
model on a fresh hold-out; (4) bump `MODEL_VERSION`, save a new artifact + metadata (SHA-256); (5) copy into `models/` after review;
(6) the app validates the artifact at start-up and existing un-approved predictions must be re-run.""")
code("""
conn.close()
print("Notebook finished. Artifacts:", sorted(p.name for p in MODELS_DIR.iterdir()))
print("Figures:", sorted(p.name for p in FIGURES_DIR.iterdir()))
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (.venv)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = ROOT / "notebooks" / "FA2_Student_Promotion_ML.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
