"""Draw the deployment-database ERD (docs/ERD_deployment_db.png) from the live MySQL schema."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.config import settings  # noqa: E402
from ml.db import connect  # noqa: E402

plt.rcParams["font.family"] = "Times New Roman"
POS = {  # x, y (top-left) on a 0-100 grid
    "departments": (2, 97), "programmes": (2, 75), "users": (24, 97), "audit_logs": (2, 50),
    "students": (46, 97), "modules": (24, 62), "enrollments": (46, 62), "results": (68, 97),
    "result_changes": (90, 97), "year_summaries": (68, 37), "predictions": (90, 70), "reviews": (90, 32),
    "decisions": (68, 62), "schema_migrations": (2, 18)}
W = 19

c = connect(settings.deploy_db, dict_cursor=True)
with c.cursor() as cur:
    cur.execute("""SELECT table_name AS t, column_name AS c, column_key AS k, column_type AS ty, ordinal_position AS o
                   FROM information_schema.columns WHERE table_schema=%s ORDER BY t, o""", (settings.deploy_db,))
    cols = cur.fetchall()
    cur.execute("""SELECT table_name AS t, column_name AS c, referenced_table_name AS rt
                   FROM information_schema.key_column_usage WHERE table_schema=%s AND referenced_table_name IS NOT NULL""",
                (settings.deploy_db,))
    fks = cur.fetchall()
c.close()
fkset = {(f["t"], f["c"]) for f in fks}
tables = {}
for r in cols:
    tables.setdefault(r["t"], []).append(r)

fig, ax = plt.subplots(figsize=(22, 15))
ax.set_xlim(0, 111); ax.set_ylim(0, 100); ax.axis("off")
LH = 1.55
anchor = {}
for t, (x, y) in POS.items():
    rows = tables.get(t, [])
    h = LH * (len(rows) + 1.3)
    ax.add_patch(FancyBboxPatch((x, y - h), W, h, boxstyle="round,pad=0.2", fc="#f7f9fc", ec="#1f5c99", lw=1.6))
    ax.add_patch(FancyBboxPatch((x, y - LH * 1.2), W, LH * 1.2, boxstyle="round,pad=0.2", fc="#1f5c99", ec="#1f5c99"))
    ax.text(x + W / 2, y - LH * 0.62, t, ha="center", va="center", color="white", fontsize=11.5, weight="bold")
    for i, r in enumerate(rows):
        tag = "PK " if r["k"] == "PRI" else ("FK " if (t, r["c"]) in fkset else ("UQ " if r["k"] == "UNI" else "     "))
        ax.text(x + 0.4, y - LH * (i + 1.85), f"{tag}{r['c']}", fontsize=8.3, va="center",
                color="#8a1f2c" if tag.strip() in ("PK", "FK") else "#1d2733",
                weight="bold" if tag.strip() == "PK" else "normal")
        ax.text(x + W - 0.3, y - LH * (i + 1.85), r["ty"][:18], fontsize=7, va="center", ha="right", color="#5d6b7a")
    anchor[t] = (x, y, h)

KEEP_USER_FK = {("students", "user_id"), ("modules", "lecturer_id")}
drawn = set()
for f in fks:
    a, b = f["t"], f["rt"]
    if b == "users" and (a, f["c"]) not in KEEP_USER_FK:
        continue                                    # actor FKs listed in the legend instead
    if (a, b) in drawn or a not in anchor or b not in anchor:
        continue
    drawn.add((a, b))
    xa, ya, ha = anchor[a]; xb, yb, hb = anchor[b]
    ca, cb = (xa + W / 2, ya - ha / 2), (xb + W / 2, yb - hb / 2)
    def edge(x, y, h, other):
        cx, cy = x + W / 2, y - h / 2
        dx, dy = other[0] - cx, other[1] - cy
        if abs(dx) * h > abs(dy) * W:
            return (x + W + 0.3 if dx > 0 else x - 0.3, cy)
        return (cx, y + 0.3 if dy > 0 else y - h - 0.3)
    pa, pb = edge(xa, ya, ha, cb), edge(xb, yb, hb, ca)
    ax.annotate("", xy=pb, xytext=pa, arrowprops=dict(arrowstyle="-|>", color="#e07b39", lw=1.6,
                                                       connectionstyle="arc3,rad=0.08"))
    ax.text((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, f["c"], fontsize=7.5, color="#b0561c",
            ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.3))
ax.text(0, 4.2, "Actor foreign keys to users (not drawn): users.created_by, students.created_by, modules.created_by, "
        "results.entered_by/forwarded_by/returned_by, result_changes.changed_by, year_summaries.verified_by, "
        "predictions.run_by/confirmed_by, reviews.reviewer_id, decisions.approved_by.", fontsize=10.5)
ax.text(0, 1.5, "PK primary key | FK foreign key (orange arrow: child -> parent) | UQ unique.  Database: "
        f"{settings.deploy_db} (MySQL 8.4). Separate from the training database {settings.train_db}.", fontsize=11)
ax.set_title("Entity-relationship diagram - deployment database (student promotion decision support)",
             fontsize=17, weight="bold", color="#163f69")
out = ROOT / "docs" / "ERD_deployment_db.png"
out.parent.mkdir(exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)
