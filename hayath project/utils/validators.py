"""Input and CSV dataset validation helpers."""

from __future__ import annotations

from typing import Iterable, List
import pandas as pd

from core.config import (
    DIFFICULTY_LEVELS,
    SKILL_LEVELS,
    TARGET_ROLES,
    DataFileError,
    ValidationError,
)
from core.models import StudentProfile

REQUIRED_CSV_COLUMNS = {
    "id",
    "category",
    "topic",
    "difficulty",
    "target_roles",
    "question",
    "key_concepts",
    "sample_hint",
}


def validate_student_profile(
    name: str,
    target_role: str,
    skill_level: str,
    skills_to_improve: Iterable[str],
    daily_study_hours: float,
    prep_days: int,
) -> StudentProfile:
    """Validate and normalize student goal setup form inputs."""
    cleaned_name = " ".join((name or "").split())
    if not cleaned_name:
        raise ValidationError("Please enter your name before saving your goals.")
    if len(cleaned_name) > 80:
        raise ValidationError("Student name must be 80 characters or fewer.")

    if target_role not in TARGET_ROLES:
        raise ValidationError(
            f"Unsupported target role '{target_role}'. Choose from: {', '.join(TARGET_ROLES)}."
        )

    if skill_level not in SKILL_LEVELS:
        raise ValidationError(
            f"Unsupported skill level '{skill_level}'. Choose from: {', '.join(SKILL_LEVELS)}."
        )

    cleaned_skills: List[str] = []
    seen = set()
    for raw_skill in skills_to_improve:
        skill = " ".join(str(raw_skill).split())
        if skill and skill.lower() not in seen:
            cleaned_skills.append(skill)
            seen.add(skill.lower())

    if not cleaned_skills:
        raise ValidationError("Select or enter at least one skill you want to improve.")

    try:
        hours_val = float(daily_study_hours)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Daily available study time must be a valid number.") from exc

    if hours_val < 0.5 or hours_val > 12.0:
        raise ValidationError("Daily study time must be between 0.5 and 12.0 hours.")

    try:
        days_val = int(prep_days)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Preparation duration must be a valid whole number of days.") from exc

    if days_val < 3 or days_val > 180:
        raise ValidationError("Preparation duration must be between 3 and 180 days.")

    return StudentProfile(
        name=cleaned_name,
        target_role=target_role,
        skill_level=skill_level,  # type: ignore[arg-type]
        skills_to_improve=cleaned_skills,
        daily_study_hours=round(hours_val, 1),
        prep_days=days_val,
    )


def validate_answer_text(answer: str) -> str:
    """Ensure the student submitted a meaningful non-empty answer."""
    cleaned = (answer or "").strip()
    if not cleaned:
        raise ValidationError("Please write your answer before submitting for evaluation.")
    if len(cleaned) < 5:
        raise ValidationError(
            "Your answer is too short to evaluate meaningfully. Please write at least a sentence."
        )
    if len(cleaned) > 8000:
        raise ValidationError("Answer is too long (maximum 8,000 characters).")
    return cleaned


def validate_csv_dataframe(df: pd.DataFrame) -> None:
    """Validate structure and required values of the interview question CSV."""
    if df is None or df.empty:
        raise DataFileError("The interview question CSV file is empty.")

    missing_cols = REQUIRED_CSV_COLUMNS - set(df.columns)
    if missing_cols:
        raise DataFileError(
            f"Interview CSV is missing required columns: {', '.join(sorted(missing_cols))}."
        )

    for col in ("id", "category", "topic", "difficulty", "question"):
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            raise DataFileError(f"Interview CSV contains blank values in required column '{col}'.")

    invalid_categories = set(df["category"].astype(str).str.strip()) - {"Technical", "HR"}
    if invalid_categories:
        raise DataFileError(
            f"Interview CSV has unsupported category values: {', '.join(sorted(invalid_categories))}."
        )

    invalid_diffs = set(df["difficulty"].astype(str).str.strip()) - set(DIFFICULTY_LEVELS)
    if invalid_diffs:
        raise DataFileError(
            f"Interview CSV has unsupported difficulty values: {', '.join(sorted(invalid_diffs))}."
        )
