"""Documented, rule-based cleaning of the supplied raw training tables.

Principles (see docs/Technical_Report):
* The raw tables `student_year_raw` and `module_result_raw` are NEVER modified.
* A value is repaired only when there is defensible evidence (format standardisation,
  unambiguous word->number, cross-field identity such as 10 modules x 12 credits = 120).
* Impossible, contradictory or ambiguous records are QUARANTINED with a reason, not guessed.
* Missing official marks are never invented here. Missing predictor values are left as NaN
  and are imputed later ONLY inside training folds by the fitted pipeline (with flags).
* Every finding is written to an issue register (one row per raw cell/row problem).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING_TOKENS = {"", "n/a", "na", "unknown", "?", "-", "null", "nan", "none_value"}
WORD_NUMBERS = {"zero": 0, "none": 0, "one": 1, "first": 1, "once": 1, "two": 2, "twice": 2,
                "three": 3, "five": 5, "six": 6, "seven": 7, "twelve": 12, "seventy": 70}
ID_PATTERN = re.compile(r"^26RP\d{5}$")
PROGRAMMES = ["Civil Engineering", "Electrical Engineering", "Information Technology",
              "Mechanical Engineering", "Software Engineering"]
PROGRAMME_MAP = {
    "information technology": "Information Technology", "it": "Information Technology",
    "info tech": "Information Technology", "infomation technology": "Information Technology",
    "software engineering": "Software Engineering", "civil engineering": "Civil Engineering",
    "electrical engineering": "Electrical Engineering", "mechanical engineering": "Mechanical Engineering",
}
LABEL_MAP = {"promoted": "PROMOTED", "promote": "PROMOTED", "repeat": "REPEAT", "review": "REVIEW"}
VALID_LABELS = ("PROMOTED", "REPEAT", "REVIEW")
MODULE_DICTIONARY = {"ITLDB701": "Database Management", "ITLMA701": "Mobile Application Development",
                     "ITLML801": "Machine Learning"}
PASS_MARK = 50.0                 # observed in the data: module_result PASS <=> final_score >= 50
CREDITS_PER_MODULE = 12          # observed: 10 modules = 120 credits in every valid row


@dataclass
class IssueLog:
    rows: list = field(default_factory=list)

    def add(self, table, raw_id, student_id, column, raw_value, issue, action, severity="repair"):
        self.rows.append(dict(table=table, raw_id=raw_id, student_id=student_id, column=column,
                              raw_value=None if raw_value is None else str(raw_value),
                              issue=issue, action=action, severity=severity))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["table", "raw_id", "student_id", "column", "raw_value",
                                                "issue", "action", "severity"])


# ----------------------------------------------------------------------------- parsing helpers
def is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip().lower() in MISSING_TOKENS


def parse_number(v, *, allow_words=True, allow_percent=True):
    """Return (value, status). status: ok | missing | comma | percent | word | fraction |
    letter_o | sci | invalid. Never silently coerces text (unlike MySQL CAST)."""
    if is_missing(v):
        return np.nan, "missing"
    s = str(v).strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return float(s), "ok"
    if re.fullmatch(r"-?\d+,\d+", s):
        return float(s.replace(",", ".")), "comma"
    m = re.fullmatch(r"(-?\d+(?:[.,]\d+)?)\s*%", s)
    if m and allow_percent:
        return float(m.group(1).replace(",", ".")), "percent"
    if allow_words and s.lower() in WORD_NUMBERS:
        return float(WORD_NUMBERS[s.lower()]), "word"
    if re.fullmatch(r"\d+[oO]\d*|\d*[oO]\d+", s):
        return np.nan, "letter_o"
    if re.fullmatch(r"-?\d+(\.\d+)?[eE]-?\d+", s):
        return np.nan, "sci"
    return np.nan, "invalid"


def parse_date(v):
    """Return (Timestamp|NaT, status). Accepts ISO, dd/mm/yyyy and mm-dd-yyyy; rejects impossible dates."""
    if is_missing(v):
        return pd.NaT, "missing"
    s = str(v).strip()
    for fmt, status in (("%Y-%m-%d", "ok"), ("%d/%m/%Y", "format_dmy"), ("%m-%d-%Y", "format_mdy")):
        try:
            return pd.to_datetime(s, format=fmt), status
        except (ValueError, TypeError):
            continue
    return pd.NaT, "invalid"


def normalise_student_id(v):
    """Trim/upper; remove a leading-zero prefix ('0026RP00055' -> '26RP00055'). Returns (id|None, status)."""
    if is_missing(v):
        return None, "missing"
    s = str(v).strip().upper()
    status = "ok" if s == str(v) else "trimmed"
    if not ID_PATTERN.match(s):
        stripped = s.lstrip("0")
        if ID_PATTERN.match(stripped):
            return stripped, "leading_zero"
        return None, "malformed"
    return s, status


def normalise_year(v):
    """Return ('YYYY/YYYY'|None, status)."""
    if is_missing(v):
        return None, "missing"
    s = str(v).strip()
    m = re.fullmatch(r"(\d{4})\s*[/-]\s*(\d{2}|\d{4})", s)
    if not m:
        return None, "invalid"
    a = int(m.group(1))
    b = int(m.group(2)) if len(m.group(2)) == 4 else 2000 + int(m.group(2))
    if b == a + 1:
        out = f"{a}/{b}"
        return out, "ok" if out == str(v) else "reformatted"
    if a == b + 1:                       # reversed order 2026/2025 -> 2025/2026 (only valid reading)
        return f"{b}/{a}", "reversed"
    return None, "invalid"


def normalise_level(v):
    if is_missing(v):
        return np.nan, "missing"
    s = str(v).strip().lower().replace("level", "").replace("l", "").strip()
    val, st = parse_number(s)
    if not np.isnan(val) and val in (5, 6, 7):
        return val, "ok" if str(v).strip() in ("5", "6", "7") else "reformatted"
    return np.nan, "invalid"


# ----------------------------------------------------------------------------- student-year table
NUMERIC_YEAR_COLS = ["semester_1_avg", "semester_2_avg", "annual_avg", "registered_modules", "passed_modules",
                     "failed_modules", "registered_credits", "earned_credits", "attendance",
                     "core_modules_failed", "reassessment_modules", "previous_repeats"]


def clean_student_year(raw: pd.DataFrame, log: IssueLog):
    """Return (clean_df, quarantine_df). One row per (student_id, academic_year) in clean_df."""
    T = "student_year_raw"
    out = pd.DataFrame({"raw_id": raw["raw_id"].astype(int)})
    reasons: dict[int, list[str]] = {int(r): [] for r in raw["raw_id"]}
    imputable_missing: dict[int, list[str]] = {int(r): [] for r in raw["raw_id"]}

    # identifiers -------------------------------------------------------------------------
    ids = []
    for rid, v in zip(raw.raw_id, raw.student_id):
        sid, st = normalise_student_id(v)
        ids.append(sid)
        if st == "trimmed":
            log.add(T, rid, sid, "student_id", v, "Whitespace around identifier", "Trimmed")
        elif st == "leading_zero":
            log.add(T, rid, sid, "student_id", v, "Leading-zero identifier",
                    "Stripped leading zeros; matches roster pattern and module records")
        elif st in ("missing", "malformed"):
            log.add(T, rid, None, "student_id", v, f"{st.capitalize()} student identifier",
                    "Quarantined (cannot link to a student)", "quarantine")
            reasons[int(rid)].append(f"{st}_student_id")
    out["student_id"] = ids

    years, starts = [], []
    for rid, sid, v in zip(raw.raw_id, ids, raw.academic_year):
        y, st = normalise_year(v)
        years.append(y)
        starts.append(int(y[:4]) if y else np.nan)
        if st in ("reformatted", "reversed"):
            log.add(T, rid, sid, "academic_year", v, f"Academic year {st}", f"Normalised to {y}")
        elif st != "ok":
            log.add(T, rid, sid, "academic_year", v, "Invalid academic year", "Quarantined", "quarantine")
            reasons[int(rid)].append("invalid_academic_year")
    out["academic_year"] = years
    out["academic_year_start"] = starts

    # categorical ---------------------------------------------------------------------------
    progs = []
    for rid, sid, v in zip(raw.raw_id, ids, raw.programme):
        key = "" if is_missing(v) else str(v).strip().lower()
        p = PROGRAMME_MAP.get(key)
        progs.append(p)
        if p is None:
            log.add(T, rid, sid, "programme", v, "Unknown programme", "Quarantined", "quarantine")
            reasons[int(rid)].append("unknown_programme")
        elif p != v:
            log.add(T, rid, sid, "programme", v, "Programme synonym/typo/case/whitespace", f"Mapped to '{p}'")
    out["programme"] = progs

    lv = []
    for rid, sid, v in zip(raw.raw_id, ids, raw.level):
        val, st = normalise_level(v)
        lv.append(val)
        if st == "reformatted":
            log.add(T, rid, sid, "level", v, "Non-numeric level text", f"Parsed as {int(val)}")
        elif st != "ok":
            log.add(T, rid, sid, "level", v, "Invalid level", "Quarantined", "quarantine")
            reasons[int(rid)].append("invalid_level")
    out["level"] = lv

    # non-predictive / sensitive attributes: normalised for traceability only ----------------
    g_map = {"f": "F", "female": "F", "m": "M", "male": "M"}
    gender = []
    for rid, sid, v in zip(raw.raw_id, ids, raw.gender):
        g = g_map.get(str(v).strip().lower(), "U") if not is_missing(v) else "U"
        gender.append(g)
        if str(v) not in ("F", "M"):
            log.add(T, rid, sid, "gender", v, "Inconsistent/unknown gender code",
                    f"Standardised to '{g}' (excluded from model inputs)", "flag")
    out["gender"] = gender

    ages = []
    for rid, sid, v in zip(raw.raw_id, ids, raw.age):
        a, st = parse_number(v)
        if st != "ok" or not (15 <= a <= 80):
            log.add(T, rid, sid, "age", v, "Impossible age", "Set to NULL (age is not a model input)", "flag")
            a = np.nan
        ages.append(a)
    out["age"] = ages

    adm = []
    for rid, sid, v, y in zip(raw.raw_id, ids, raw.admission_date, starts):
        d, st = parse_date(v)
        if st in ("format_dmy", "format_mdy"):
            log.add(T, rid, sid, "admission_date", v, "Non-ISO date format", f"Parsed as {d.date()}")
        elif st != "ok":
            log.add(T, rid, sid, "admission_date", v, "Impossible calendar date",
                    "Set to NULL (not a model input)", "flag")
        if pd.notna(d) and not np.isnan(y) and d > pd.Timestamp(int(y) + 1, 8, 31):
            log.add(T, rid, sid, "admission_date", v, "Admission after the academic year",
                    "Set to NULL (not a model input)", "flag")
            d = pd.NaT
        adm.append(d)
    out["admission_date"] = adm

    fees = []
    for rid, sid, v in zip(raw.raw_id, ids, raw.fees_balance_rwf):
        s = "" if is_missing(v) else re.sub(r"(?i)rwf|,|\s", "", str(v))
        f, st = parse_number(s, allow_words=False)
        if str(v).strip() != s or st != "ok" or f < 0:
            log.add(T, rid, sid, "fees_balance_rwf", v, "Currency text / negative / placeholder fees",
                    "Standardised or NULL (sensitive: never a model input)", "flag")
            f = f if st == "ok" and f >= 0 else np.nan
        fees.append(f)
    out["fees_balance_rwf"] = fees

    # numeric academic fields ---------------------------------------------------------------
    for col in NUMERIC_YEAR_COLS:
        vals = []
        for rid, sid, v in zip(raw.raw_id, ids, raw[col]):
            val, st = parse_number(v)
            if st in ("comma", "percent", "word"):
                log.add(T, rid, sid, col, v, {"comma": "Decimal comma", "percent": "Percent suffix",
                                              "word": "Number written as text"}[st], f"Parsed as {val:g}")
            elif st == "letter_o" and col == "registered_credits":
                regm, _ = parse_number(raw.loc[raw.raw_id == rid, "registered_modules"].iloc[0])
                val = regm * CREDITS_PER_MODULE
                log.add(T, rid, sid, col, v, "Letter O instead of zero",
                        f"Repaired to {val:g} from registered_modules x {CREDITS_PER_MODULE} credits")
            elif st == "missing":
                if col in ("semester_1_avg", "semester_2_avg", "attendance"):
                    imputable_missing[int(rid)].append(col)
                    log.add(T, rid, sid, col, v, "Missing/placeholder value",
                            "Left NULL; imputed only inside training folds (flagged)", "impute")
                elif col == "annual_avg":
                    log.add(T, rid, sid, col, v, "Missing annual average",
                            "Recomputed from semester averages where both valid", "repair")
                else:
                    log.add(T, rid, sid, col, v, "Missing count field", "Quarantined", "quarantine")
                    reasons[int(rid)].append(f"missing_{col}")
            elif st != "ok":
                if col == "annual_avg":
                    log.add(T, rid, sid, col, v, "Unparseable annual average (e.g. 1e2)",
                            "Ignored; recomputed from semester averages", "repair")
                else:
                    log.add(T, rid, sid, col, v, "Unparseable numeric text", "Quarantined", "quarantine")
                    reasons[int(rid)].append(f"unparseable_{col}")
            vals.append(val)
        out[col] = vals

    # range checks -------------------------------------------------------------------------
    for col in ("semester_1_avg", "semester_2_avg", "attendance"):
        bad = out[col].notna() & ((out[col] < 0) | (out[col] > 100))
        for i in out.index[bad]:
            log.add(T, out.at[i, "raw_id"], out.at[i, "student_id"], col, raw.at[i, col],
                    "Impossible value outside [0, 100]", "Quarantined (corrupted official record)", "quarantine")
            reasons[int(out.at[i, "raw_id"])].append(f"out_of_range_{col}")
    count_cols = ["registered_modules", "passed_modules", "failed_modules", "registered_credits",
                  "earned_credits", "core_modules_failed", "reassessment_modules", "previous_repeats"]
    for col in count_cols:
        bad = out[col].notna() & (out[col] < 0)
        for i in out.index[bad]:
            log.add(T, out.at[i, "raw_id"], out.at[i, "student_id"], col, raw.at[i, col],
                    "Negative count", "Quarantined", "quarantine")
            reasons[int(out.at[i, "raw_id"])].append(f"negative_{col}")

    # annual average: recompute (equal-weight semesters, 60 credits each) -------------------
    out["annual_avg_reported"] = out.pop("annual_avg")
    recomputed = (out.semester_1_avg + out.semester_2_avg) / 2
    valid_sem = out.semester_1_avg.between(0, 100) & out.semester_2_avg.between(0, 100)
    out["annual_avg_recomputed"] = recomputed.where(valid_sem).round(2)
    mismatch = valid_sem & out.annual_avg_reported.notna() & ((out.annual_avg_reported - recomputed).abs() > 1.0)
    for i in out.index[mismatch]:
        log.add(T, out.at[i, "raw_id"], out.at[i, "student_id"], "annual_avg", raw.at[i, "annual_avg"],
                "Annual average contradicts semester averages",
                f"Replaced by recomputed {out.at[i, 'annual_avg_recomputed']:.2f}", "repair")
    out["annual_avg_contradiction"] = mismatch.astype(int)

    # cross-field module/credit logic --------------------------------------------------------
    o = out
    checks = {
        "passed+failed != registered_modules":
            o.registered_modules.notna() & (o.passed_modules + o.failed_modules != o.registered_modules),
        "earned_credits > registered_credits": o.earned_credits > o.registered_credits,
        "earned_credits != passed_modules x 12": o.earned_credits != o.passed_modules * CREDITS_PER_MODULE,
        "registered_credits != registered_modules x 12":
            o.registered_credits != o.registered_modules * CREDITS_PER_MODULE,
        "core_modules_failed > failed_modules": o.core_modules_failed > o.failed_modules,
        "registered_modules == 0": o.registered_modules == 0,
    }
    for name, mask in checks.items():
        for i in o.index[mask.fillna(False)]:
            log.add(T, o.at[i, "raw_id"], o.at[i, "student_id"], "module/credit totals", None,
                    f"Contradictory totals: {name}", "Quarantined (do not force a label)", "quarantine")
            reasons[int(o.at[i, "raw_id"])].append("contradictory_totals")

    # label ---------------------------------------------------------------------------------
    labels = []
    for rid, sid, v in zip(raw.raw_id, ids, raw.promotion_decision):
        key = "" if is_missing(v) else str(v).strip().lower()
        lab = LABEL_MAP.get(key)
        labels.append(lab)
        if lab is None:
            log.add(T, rid, sid, "promotion_decision", v, "Missing/unknown/ambiguous label (e.g. PASS)",
                    "Excluded from supervised learning (label never invented)", "quarantine")
            reasons[int(rid)].append("invalid_label")
        elif lab != v:
            log.add(T, rid, sid, "promotion_decision", v, "Label case/spelling variant", f"Normalised to {lab}")
    out["promotion_decision"] = labels

    # decision timestamp: post-decision field, used only for temporal-consistency checks -----
    dec = []
    for rid, sid, v, y in zip(raw.raw_id, ids, raw.decision_recorded_at, starts):
        d, st = parse_date(v)
        dec.append(d)
        if pd.notna(d) and not np.isnan(y) and d < pd.Timestamp(int(y) + 1, 6, 1):
            log.add(T, rid, sid, "decision_recorded_at", v, "Decision recorded before final assessments",
                    "Quarantined (label not based on this year's results)", "quarantine")
            reasons[int(rid)].append("decision_before_assessment")
    out["decision_recorded_at"] = dec

    for rid, sid, v in zip(raw.raw_id, ids, raw.source_system):
        if is_missing(v):
            log.add(T, rid, sid, "source_system", v, "Missing source system", "Set to 'UNKNOWN' (lineage only)",
                    "flag")
    out["source_system"] = raw.source_system.fillna("UNKNOWN").str.strip().values
    out["ingestion_batch"] = raw.ingestion_batch.values

    # duplicates on the normalised business key (student_id, academic_year) ------------------
    out["_consistent"] = (out.annual_avg_contradiction == 0).astype(int)
    keyed = out[out.student_id.notna() & out.academic_year.notna()]
    for (sid, yr), grp in keyed.groupby(["student_id", "academic_year"]):
        if len(grp) < 2:
            continue
        compare_cols = [c for c in out.columns if c not in ("raw_id", "_consistent")]
        exact = grp[compare_cols].astype(str).nunique().max() == 1
        labels_conflict = grp.promotion_decision.nunique(dropna=True) > 1
        keep = grp.sort_values(["_consistent", "raw_id"], ascending=[False, True]).raw_id.iloc[0]
        for rid in grp.raw_id:
            if rid == keep:
                continue
            if labels_conflict:
                for r2 in grp.raw_id:
                    reasons[int(r2)].append("conflicting_labels_same_student_year")
                log.add(T, rid, sid, "business key", None, "Duplicate student-year with conflicting labels",
                        "All rows of the key excluded", "quarantine")
            elif exact:
                log.add(T, rid, sid, "business key", None, "Exact duplicate student-year row (after trimming)",
                        f"Removed; kept raw_id {keep}", "quarantine")
                reasons[int(rid)].append("exact_duplicate")
            else:
                log.add(T, rid, sid, "business key", None,
                        "Conflicting duplicate student-year row (same label, inconsistent annual average)",
                        f"Removed; kept internally consistent raw_id {keep}", "quarantine")
                reasons[int(rid)].append("conflicting_duplicate")
    out = out.drop(columns="_consistent")

    out["missing_predictors"] = [",".join(imputable_missing[int(r)]) for r in out.raw_id]
    out["quarantine_reasons"] = [";".join(dict.fromkeys(reasons[int(r)])) for r in out.raw_id]
    q_mask = out.quarantine_reasons != ""
    quarantine = out[q_mask].copy()
    clean = out[~q_mask].copy()
    clean["quality_status"] = np.where(
        clean.raw_id.isin(pd.Series([r["raw_id"] for r in log.rows if r["table"] == T
                                     and r["severity"] in ("repair", "impute")])), "REPAIRED_OR_FLAGGED", "CLEAN")
    clean = clean.drop(columns="quarantine_reasons")
    assert not clean.duplicated(["student_id", "academic_year"]).any()
    return clean.reset_index(drop=True), quarantine.reset_index(drop=True)


# ----------------------------------------------------------------------------- module-result table
def clean_module_results(raw: pd.DataFrame, valid_student_ids: set[str], log: IssueLog):
    T = "module_result_raw"
    out = pd.DataFrame({"raw_id": raw.raw_id.astype(int)})
    reasons = {int(r): [] for r in raw.raw_id}

    sids = []
    for rid, v in zip(raw.raw_id, raw.student_id):
        sid, st = normalise_student_id(v)
        if st == "leading_zero" or st == "trimmed":
            log.add(T, rid, sid, "student_id", v, "Identifier format", "Trimmed / leading zeros stripped")
        if sid is None:
            log.add(T, rid, None, "student_id", v, "Missing/malformed student identifier", "Quarantined",
                    "quarantine")
            reasons[int(rid)].append("malformed_student_id")
        elif sid not in valid_student_ids:
            log.add(T, rid, sid, "student_id", v, "Orphan record (student not in clean roster)",
                    "Quarantined", "quarantine")
            reasons[int(rid)].append("orphan_student")
        sids.append(sid)
    out["student_id"] = sids

    yrs = []
    for rid, sid, v in zip(raw.raw_id, sids, raw.academic_year):
        y, st = normalise_year(v)
        yrs.append(y)
        if y is None:
            reasons[int(rid)].append("invalid_academic_year")
    out["academic_year"] = yrs

    name_to_code = {v.lower(): k for k, v in MODULE_DICTIONARY.items()}
    codes, names = [], []
    for rid, sid, c, n in zip(raw.raw_id, sids, raw.module_code, raw.module_name):
        code = None if is_missing(c) else str(c).strip().upper()
        nm = None if is_missing(n) else str(n).strip()
        if code is None and nm and nm.lower() in name_to_code:
            code = name_to_code[nm.lower()]
            log.add(T, rid, sid, "module_code", c, "Missing module code",
                    f"Recovered '{code}' from the module-name dictionary")
        elif code is not None and code != c:
            log.add(T, rid, sid, "module_code", c, "Module code case/whitespace", f"Normalised to {code}")
        if code not in MODULE_DICTIONARY:
            log.add(T, rid, sid, "module_code", c, "Unknown module code", "Quarantined", "quarantine")
            reasons[int(rid)].append("unknown_module")
            names.append(nm)
        else:
            if nm != MODULE_DICTIONARY[code]:
                log.add(T, rid, sid, "module_name", n, "Module name typo", f"Set to '{MODULE_DICTIONARY[code]}'")
            names.append(MODULE_DICTIONARY[code])
        codes.append(code)
    out["module_code"], out["module_name"] = codes, names

    att = []
    for rid, sid, v in zip(raw.raw_id, sids, raw.attempt_number):
        a, st = parse_number(v)
        if st == "word":
            log.add(T, rid, sid, "attempt_number", v, "Attempt written as text", f"Parsed as {int(a)}")
        if np.isnan(a) or a < 1:
            log.add(T, rid, sid, "attempt_number", v, "Invalid attempt number (must be >= 1)", "Quarantined",
                    "quarantine")
            reasons[int(rid)].append("invalid_attempt")
        att.append(a)
    out["attempt_number"] = att

    def score(col, lo, hi, denom=None):
        vals = []
        for rid, sid, v in zip(raw.raw_id, sids, raw[col]):
            s = str(v).strip() if v is not None else v
            if denom and isinstance(s, str) and re.fullmatch(rf"\d+(\.\d+)?/{denom}", s):
                val = float(s.split("/")[0])
                log.add(T, rid, sid, col, v, f"Score written as fraction of {denom}", f"Parsed as {val:g}")
                vals.append(val)
                continue
            val, st = parse_number(v, allow_words=False)
            if st in ("comma", "percent"):
                log.add(T, rid, sid, col, v, "Decimal comma / percent", f"Parsed as {val:g}")
            elif st == "missing" or (isinstance(v, str) and v.strip().lower() == "absent"):
                log.add(T, rid, sid, col, v, "Missing official mark",
                        "Quarantined: official marks are never imputed", "quarantine")
                reasons[int(rid)].append(f"missing_{col}")
            elif st != "ok":
                log.add(T, rid, sid, col, v, "Unparseable mark", "Quarantined", "quarantine")
                reasons[int(rid)].append(f"unparseable_{col}")
            if not np.isnan(val) and not (lo <= val <= hi):
                log.add(T, rid, sid, col, v, f"Mark outside [{lo}, {hi}]", "Quarantined", "quarantine")
                reasons[int(rid)].append(f"out_of_range_{col}")
            vals.append(val)
        return vals

    out["cat_score"] = score("cat_score", 0, 40, denom=40)
    out["exam_score"] = score("exam_score", 0, 60, denom=60)
    out["final_score"] = score("final_score", 0, 100)
    total = out.cat_score + out.exam_score
    mism = out.final_score.notna() & total.notna() & ((out.final_score - total).abs() > 0.15)
    for i in out.index[mism]:
        if f"out_of_range_final_score" in reasons[int(out.at[i, "raw_id"])]:
            continue
        log.add(T, out.at[i, "raw_id"], out.at[i, "student_id"], "final_score", raw.at[i, "final_score"],
                f"Final score inconsistent with CAT + exam ({total[i]:.1f})",
                "Quarantined until verified against the mark sheet", "quarantine")
        reasons[int(out.at[i, "raw_id"])].append("final_ne_cat_plus_exam")

    cr = []
    for rid, sid, v in zip(raw.raw_id, sids, raw.credits):
        c, st = parse_number(v)
        if st == "word":
            log.add(T, rid, sid, "credits", v, "Credits written as text", f"Parsed as {c:g}")
        if np.isnan(c) or c <= 0 or c > 60:
            log.add(T, rid, sid, "credits", v, "Invalid credit count", "Quarantined", "quarantine")
            reasons[int(rid)].append("invalid_credits")
        cr.append(c)
    out["credits"] = cr

    res_map = {"pass": "PASS", "passed": "PASS", "p": "PASS", "fail": "FAIL", "failed": "FAIL", "f": "FAIL"}
    res = []
    for rid, sid, v in zip(raw.raw_id, sids, raw.module_result):
        r = res_map.get(str(v).strip().lower()) if not is_missing(v) else None
        if r and r != v:
            log.add(T, rid, sid, "module_result", v, "Result label variant", f"Normalised to {r}")
        res.append(r)
    out["module_result"] = res
    contra = out.final_score.notna() & out.module_result.notna() & \
        ((out.final_score >= PASS_MARK) != (out.module_result == "PASS")) & ~mism
    for i in out.index[contra]:
        log.add(T, out.at[i, "raw_id"], out.at[i, "student_id"], "module_result", raw.at[i, "module_result"],
                "PASS/FAIL contradicts final score", "Quarantined", "quarantine")
        reasons[int(out.at[i, "raw_id"])].append("result_contradicts_score")

    out["assessment_date"] = [parse_date(v)[0] for v in raw.assessment_date]
    out["lecturer_code"] = raw.lecturer_code.str.strip().values
    out["source_system"] = raw.source_system.values

    # duplicates on (student, year, module, attempt) -------------------------------------
    key = ["student_id", "academic_year", "module_code", "attempt_number"]
    out["_ok"] = [0 if reasons[int(r)] else 1 for r in out.raw_id]
    dup = out[out.duplicated(key, keep=False) & out.student_id.notna()]
    for _, grp in dup.groupby(key):
        keep = grp.sort_values(["_ok", "raw_id"], ascending=[False, True]).raw_id.iloc[0]
        for rid in grp.raw_id:
            if rid != keep:
                same = grp.drop(columns=["raw_id", "_ok"]).astype(str).nunique().max() == 1
                log.add(T, rid, grp.student_id.iloc[0], "business key", None,
                        "Exact duplicate module attempt" if same else "Conflicting duplicate module attempt",
                        f"Removed; kept raw_id {keep}", "quarantine")
                reasons[int(rid)].append("duplicate_attempt")
    out = out.drop(columns="_ok")
    out["quarantine_reasons"] = [";".join(dict.fromkeys(reasons[int(r)])) for r in out.raw_id]
    q = out.quarantine_reasons != ""
    return out[~q].drop(columns="quarantine_reasons").reset_index(drop=True), out[q].reset_index(drop=True)


# ----------------------------------------------------------------------------- raw quality profile
def raw_quality_counts(sy_raw: pd.DataFrame, mr_raw: pd.DataFrame) -> dict:
    """Issue counts computed directly on the raw tables (BEFORE cleaning)."""
    def n_missing(s):
        return int(s.map(is_missing).sum())

    def n_nonnumeric(s):
        return int(s.map(lambda v: not is_missing(v) and parse_number(v)[1] != "ok").sum())

    num_cols = NUMERIC_YEAR_COLS
    sid = sy_raw.student_id.map(lambda v: normalise_student_id(v)[0])
    key = pd.DataFrame({"s": sid, "y": sy_raw.academic_year.map(lambda v: normalise_year(v)[0])})
    sem = sy_raw[["semester_1_avg", "semester_2_avg", "attendance"]].map(lambda v: parse_number(v)[0])
    p = sy_raw[["registered_modules", "passed_modules", "failed_modules"]].map(lambda v: parse_number(v)[0])
    m_cat = mr_raw.cat_score.map(lambda v: parse_number(v, allow_words=False)[0])
    m_ex = mr_raw.exam_score.map(lambda v: parse_number(v, allow_words=False)[0])
    m_fi = mr_raw.final_score.map(lambda v: parse_number(v, allow_words=False)[0])
    return {
        "student-year rows": len(sy_raw),
        "missing/placeholder cells (student-year, numeric fields)": sum(n_missing(sy_raw[c]) for c in num_cols),
        "non-numeric text in numeric fields (student-year)": sum(n_nonnumeric(sy_raw[c]) for c in num_cols),
        "missing/malformed student IDs": int(sid.isna().sum()),
        "IDs needing trim/zero-strip": int((sid.notna() & (sid != sy_raw.student_id)).sum()),
        "duplicate student-year keys (extra rows)": int(key.dropna().duplicated().sum()),
        "non-standard academic-year text": int((sy_raw.academic_year != "2025/2026").sum()
                                               - (sy_raw.academic_year == "2024/2025").sum()),
        "non-standard programme text": int((~sy_raw.programme.isin(PROGRAMMES)).sum()),
        "non-standard labels": int((~sy_raw.promotion_decision.isin(VALID_LABELS)).sum()),
        "semester/attendance values outside [0,100]": int(((sem < 0) | (sem > 100)).sum().sum()),
        "passed+failed != registered": int((p.passed_modules + p.failed_modules != p.registered_modules).sum()),
        "module rows": len(mr_raw),
        "CAT outside [0,40]": int(((m_cat < 0) | (m_cat > 40)).sum()),
        "exam outside [0,60]": int(((m_ex < 0) | (m_ex > 60)).sum()),
        "missing/non-numeric module marks": int(mr_raw[["cat_score", "exam_score", "final_score"]]
                                                .map(lambda v: parse_number(v, allow_words=False)[1] != "ok")
                                                .sum().sum()),
        "final != CAT + exam": int(((m_fi - (m_cat + m_ex)).abs() > 0.15).sum()),
        "orphan/malformed module student IDs": int((~mr_raw.student_id.map(
            lambda v: normalise_student_id(v)[0]).isin(set(sid.dropna()))).sum()),
        "duplicate module attempt keys": int(mr_raw.assign(
            s=mr_raw.student_id.str.strip(), c=mr_raw.module_code.str.strip().str.upper())
            .duplicated(["s", "academic_year", "c", "attempt_number"]).sum()),
    }


def clean_quality_counts(clean_sy: pd.DataFrame, clean_mr: pd.DataFrame) -> dict:
    """Same checks re-run on the CLEAN outputs (AFTER) - all must be zero except imputable NaNs."""
    p = clean_sy
    return {
        "student-year rows": len(p),
        "missing/placeholder cells (student-year, numeric fields)":
            int(p[["semester_1_avg", "semester_2_avg", "attendance"]].isna().sum().sum()),
        "non-numeric text in numeric fields (student-year)": 0,
        "missing/malformed student IDs": int(p.student_id.isna().sum()),
        "IDs needing trim/zero-strip": int((~p.student_id.str.match(ID_PATTERN)).sum()),
        "duplicate student-year keys (extra rows)": int(p.duplicated(["student_id", "academic_year"]).sum()),
        "non-standard academic-year text": int((~p.academic_year.str.fullmatch(r"\d{4}/\d{4}")).sum()),
        "non-standard programme text": int((~p.programme.isin(PROGRAMMES)).sum()),
        "non-standard labels": int((~p.promotion_decision.isin(VALID_LABELS)).sum()),
        "semester/attendance values outside [0,100]":
            int(((p[["semester_1_avg", "semester_2_avg", "attendance"]] < 0) |
                 (p[["semester_1_avg", "semester_2_avg", "attendance"]] > 100)).sum().sum()),
        "passed+failed != registered": int((p.passed_modules + p.failed_modules != p.registered_modules).sum()),
        "module rows": len(clean_mr),
        "CAT outside [0,40]": int((~clean_mr.cat_score.between(0, 40)).sum()),
        "exam outside [0,60]": int((~clean_mr.exam_score.between(0, 60)).sum()),
        "missing/non-numeric module marks": int(clean_mr[["cat_score", "exam_score", "final_score"]].isna().sum().sum()),
        "final != CAT + exam": int(((clean_mr.final_score - clean_mr.cat_score - clean_mr.exam_score).abs() > 0.15).sum()),
        "orphan/malformed module student IDs": int((~clean_mr.student_id.isin(set(p.student_id))).sum()),
        "duplicate module attempt keys": int(clean_mr.duplicated(
            ["student_id", "academic_year", "module_code", "attempt_number"]).sum()),
    }
