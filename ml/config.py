"""Central configuration: reads MySQL/Flask settings from environment / .env (never hard-coded)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader (python-dotenv is used when installed)."""
    try:
        from dotenv import load_dotenv
        load_dotenv(path)
        return
    except ImportError:
        pass
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    host: str = os.environ.get("MYSQL_HOST", "127.0.0.1")
    port: int = int(os.environ.get("MYSQL_PORT", "3306"))
    user: str = os.environ.get("MYSQL_USER", "root")
    password: str = os.environ.get("MYSQL_PASSWORD", "")
    train_db: str = os.environ.get("TRAIN_DB", "student_promotion_lo2_lab")
    deploy_db: str = os.environ.get("DEPLOY_DB", "student_promotion_deployment")
    secret_key: str = os.environ.get("FLASK_SECRET_KEY", "")


settings = Settings()

MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODEL_PATH = MODELS_DIR / "promotion_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
