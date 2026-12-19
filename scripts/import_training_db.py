"""Import the supplied (dirty) training dataset into MySQL exactly as delivered.

Usage:  python scripts/import_training_db.py
Reads credentials from .env (never hard-coded). The supplied script itself
drops/recreates `student_promotion_lo2_lab`; it is NOT modified.
"""
import os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.config import settings  # noqa: E402

SQL = ROOT / "student_promotion_LO2_mysql_localhost.sql"
MYSQL_CANDIDATES = [
    os.environ.get("MYSQL_CLIENT", ""),
    r"C:\Program Files\MySQL\MySQL Server 8.4\bin\mysql.exe",
    r"C:\Program Files\MySQL\MySQL Server 8.0\bin\mysql.exe",
    "mysql",
]


def main():
    client = next((c for c in MYSQL_CANDIDATES if c and (Path(c).exists() or c == "mysql")), "mysql")
    env = dict(os.environ, MYSQL_PWD=settings.password)
    cmd = [client, "-h", settings.host, "-P", str(settings.port), "-u", settings.user,
           "--default-character-set=utf8mb4"]
    with open(SQL, "rb") as fh:
        res = subprocess.run(cmd, stdin=fh, env=env, capture_output=True)
    if res.returncode != 0:
        sys.exit("Import failed: " + res.stderr.decode(errors="replace"))
    print(f"Imported {SQL.name} into `{settings.train_db}`")


if __name__ == "__main__":
    main()
