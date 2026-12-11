
import os
from pathlib import Path
from dotenv import load_dotenv

# =========================================
# AQUASENSE CONFIGURATION
# =========================================

BASE_DIR = Path(__file__).resolve().parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")


class Config:

    # Flask security
    SECRET_KEY = os.getenv("SECRET_KEY")

    if not SECRET_KEY:
        SECRET_KEY = "development-only-change-this-secret-key"

    # Database
    DATABASE = BASE_DIR / "database" / "aquasense.db"

    # Project folders
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    MODEL_FOLDER = BASE_DIR / "models" / "user_models"
    REPORT_FOLDER = BASE_DIR / "generated_reports"

    # Upload restrictions
    MAX_CONTENT_LENGTH = 20 * 1024 * 1024
    ALLOWED_EXTENSIONS = {"csv"}

    # Gemini AI configuration
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    # Application settings
    JSON_SORT_KEYS = False
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
