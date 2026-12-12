"""Unit tests for CSV question lookup, deterministic score calculator, and safe tool registry."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import DataFileError, ToolExecutionError
from tools.question_bank import load_question_bank, lookup_interview_questions
from tools.registry import execute_tool_safely, get_gemini_tool_declarations
from tools.score_calculator import calculate_interview_score, calculate_study_allocation


def test_load_question_bank_valid() -> None:
    df = load_question_bank()
    assert len(df) >= 35
    assert {"Technical", "HR"}.issubset(set(df["category"]))
    assert {"Python", "SQL", "DSA", "OOP", "Machine Learning", "HR"}.issubset(set(df["topic"]))


def test_load_question_bank_missing_file_raises(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(DataFileError):
        load_question_bank(csv_path=missing_path)


def test_load_question_bank_invalid_columns_raises(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("topic,question\nPython,What is a list?\n", encoding="utf-8")
    with pytest.raises(DataFileError):
        load_question_bank(csv_path=bad_csv)


def test_lookup_interview_questions_filters_and_excludes() -> None:
    first = lookup_interview_questions(
        topic="Python",
        difficulty="Beginner",
        category="Technical",
        target_role="Python Developer",
        max_results=1,
    )
    assert first["found_count"] == 1
    first_q = first["matched_questions"][0]["question"]

    second = lookup_interview_questions(
        topic="Python",
        difficulty="Beginner",
        category="Technical",
        target_role="Python Developer",
        max_results=1,
        exclude_questions=[first_q],
    )
    assert second["found_count"] == 1
    assert second["matched_questions"][0]["question"] != first_q


def test_lookup_interview_questions_hr_mode() -> None:
    hr_res = lookup_interview_questions(
        topic="Behavioral & Teamwork",
        difficulty="Intermediate",
        category="HR",
        max_results=2,
    )
    assert hr_res["found_count"] >= 1
    assert all(q["category"] == "HR" for q in hr_res["matched_questions"])


def test_calculate_interview_score_exact_rubric_math() -> None:
    # 0.40*80 + 0.25*75 + 0.20*70 + 0.15*90 = 32 + 18.75 + 14 + 13.5 = 78.25
    res = calculate_interview_score(
        technical_correctness=80,
        understanding=75,
        completeness=70,
        clarity=90,
        interview_type="Technical",
    )
    assert res["total_score"] == 78.25
    assert res["weighted_breakdown"] == {
        "technical_correctness_40": 32.0,
        "understanding_25": 18.75,
        "completeness_20": 14.0,
        "clarity_15": 13.5,
    }
    assert res["performance_band"] == "Competent"
    assert res["strongest_dimension"] == "Clarity"
    assert res["weakest_dimension"] == "Completeness"

    # Deterministic repeat check
    res2 = calculate_interview_score(80, 75, 70, 90, "Technical")
    assert res == res2


def test_calculate_interview_score_rejects_out_of_range() -> None:
    with pytest.raises(ToolExecutionError):
        calculate_interview_score(105, 80, 80, 80)
    with pytest.raises(ToolExecutionError):
        calculate_interview_score(-5, 80, 80, 80)


def test_calculate_study_allocation_prioritizes_weak_topics() -> None:
    res = calculate_study_allocation(
        skills_to_improve=["Python", "SQL", "OOP"],
        daily_hours=2.5,
        prep_days=30,
        weak_topics_from_history=["DSA", "SQL"],
    )
    assert res["total_days"] == 30
    assert res["total_study_hours"] == 75.0
    assert res["module_count"] == 14
    assert res["prioritized_topics"][:2] == ["DSA", "SQL"]
    splits = res["daily_time_split_minutes"]
    assert sum(splits.values()) == 150


def test_safe_tool_registry_blocks_unknown_tools() -> None:
    result, status = execute_tool_safely("os_system", {"cmd": "echo hack"})
    assert status == "error"
    assert "not in the allowlisted" in result["error"]

    decls = get_gemini_tool_declarations(
        ["lookup_interview_questions", "calculate_interview_score"]
    )
    assert len(decls) == 1
    assert len(decls[0].function_declarations) == 2
