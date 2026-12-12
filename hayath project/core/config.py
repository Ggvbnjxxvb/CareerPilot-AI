"""Central configuration, constants, error types, and secret loading."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

# Load local .env if present without overwriting already-set system env vars.
load_dotenv(override=False)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
QUESTION_BANK_PATH = DATA_DIR / "interview_questions.csv"

APP_TITLE = "CareerPilot AI"
APP_SUBTITLE = "Agentic Placement Preparation Coach"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS: List[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
]

TARGET_ROLES: List[str] = [
    "Python Developer",
    "AI/ML Engineer",
    "Data Analyst",
    "Software Developer",
]

SKILL_LEVELS: List[str] = ["Beginner", "Intermediate", "Advanced"]

AVAILABLE_SKILLS: List[str] = [
    "Python",
    "SQL",
    "DSA",
    "OOP",
    "Machine Learning",
    "Data Analysis",
    "System Design",
    "HR & Communication",
]

TECHNICAL_TOPICS: List[str] = [
    "Python",
    "SQL",
    "DSA",
    "OOP",
    "Machine Learning",
    "Data Analysis",
    "System Design",
]

HR_FOCUS_AREAS: List[str] = [
    "General HR & Career Goals",
    "Behavioral & Teamwork",
    "Problem Solving & Ownership",
    "Conflict Resolution & Feedback",
    "Strengths, Weaknesses & Learning",
]

DIFFICULTY_LEVELS: List[str] = ["Beginner", "Intermediate", "Advanced"]

RUBRIC_WEIGHTS: Dict[str, float] = {
    "technical_correctness": 0.40,
    "understanding": 0.25,
    "completeness": 0.20,
    "clarity": 0.15,
}

PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your-gemini-api-key",
    "replace_with_your_key",
    "paste_your_api_key_here",
}


class CareerPilotError(Exception):
    """Base application exception for user-friendly error reporting."""


class MissingAPIKeyError(CareerPilotError):
    """Raised when no valid Gemini API key is configured."""


class GeminiAPIError(CareerPilotError):
    """Raised when the Gemini API fails, times out, or returns invalid output."""


class ValidationError(CareerPilotError):
    """Raised when user inputs or CSV inputs fail validation."""


class DataFileError(CareerPilotError):
    """Raised when the CSV question bank is missing or malformed."""


class ToolExecutionError(CareerPilotError):
    """Raised when a Python agent tool fails validation or execution."""


def _is_valid_key_candidate(value: Optional[str]) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    return cleaned.lower() not in PLACEHOLDER_KEYS and len(cleaned) >= 10


def get_gemini_api_key(session_override: Optional[str] = None) -> Optional[str]:
    """Resolve Gemini API key cleanly from session override, Streamlit secrets, or env."""
    if _is_valid_key_candidate(session_override):
        return session_override.strip()  # type: ignore[union-attr]

    # Try Streamlit secrets safely (do not crash if secrets.toml is absent).
    try:
        import streamlit as st

        secret_val = st.secrets.get("GEMINI_API_KEY")
        if isinstance(secret_val, str) and _is_valid_key_candidate(secret_val):
            return secret_val.strip()
    except Exception:
        pass

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env_val = os.getenv(env_name)
        if _is_valid_key_candidate(env_val):
            return env_val.strip()  # type: ignore[union-attr]

    return None


def get_gemini_model(session_override: Optional[str] = None) -> str:
    """Return configured Gemini model name with a current supported default."""
    if session_override and session_override.strip():
        return session_override.strip()

    try:
        import streamlit as st

        state_model = st.session_state.get("cp_model_override")
        if isinstance(state_model, str) and state_model.strip():
            return state_model.strip()
        secret_model = st.secrets.get("GEMINI_MODEL")
        if isinstance(secret_model, str) and secret_model.strip():
            return secret_model.strip()
    except Exception:
        pass

    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return env_model or DEFAULT_GEMINI_MODEL
