"""Unit tests for input and CSV validators."""

from __future__ import annotations

import pandas as pd
import pytest

from core.config import DataFileError, ValidationError
from utils.validators import (
    validate_answer_text,
    validate_csv_dataframe,
    validate_student_profile,
)


def test_validate_student_profile_success() -> None:
    profile = validate_student_profile(
        name="  Aarav   Sharma ",
        target_role="AI/ML Engineer",
        skill_level="Intermediate",
        skills_to_improve=["Python", "python", "Machine Learning"],
        daily_study_hours=2.5,
        prep_days=21,
    )
    assert profile.name == "Aarav Sharma"
    assert profile.target_role == "AI/ML Engineer"
    assert profile.skills_to_improve == ["Python", "Machine Learning"]


def test_validate_student_profile_rejects_invalid_inputs() -> None:
    with pytest.raises(ValidationError):
        validate_student_profile("", "Python Developer", "Beginner", ["Python"], 2.0, 14)
    with pytest.raises(ValidationError):
        validate_student_profile("Riya", "Astronaut", "Beginner", ["Python"], 2.0, 14)
    with pytest.raises(ValidationError):
        validate_student_profile("Riya", "Python Developer", "Beginner", [], 2.0, 14)
    with pytest.raises(ValidationError):
        validate_student_profile("Riya", "Python Developer", "Beginner", ["Python"], 0.1, 14)
    with pytest.raises(ValidationError):
        validate_student_profile("Riya", "Python Developer", "Beginner", ["Python"], 2.0, 1)


def test_validate_answer_text() -> None:
    assert validate_answer_text("  Lists are mutable while tuples are immutable.  ") == (
        "Lists are mutable while tuples are immutable."
    )
    with pytest.raises(ValidationError):
        validate_answer_text("   ")
    with pytest.raises(ValidationError):
        validate_answer_text("ok")


def test_validate_csv_dataframe_rejects_bad_rows() -> None:
    bad_df = pd.DataFrame(
        [
            {
                "id": "1",
                "category": "UnknownCategory",
                "topic": "Python",
                "difficulty": "Beginner",
                "target_roles": "All",
                "question": "Sample?",
                "key_concepts": "a;b",
                "sample_hint": "hint",
            }
        ]
    )
    with pytest.raises(DataFileError):
        validate_csv_dataframe(bad_df)
