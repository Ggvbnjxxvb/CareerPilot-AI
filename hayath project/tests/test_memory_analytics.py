"""Unit tests for short-term session memory and real progress analytics."""

from __future__ import annotations

from core.memory import summarize_memory_for_agents
from core.models import (
    EvaluationReport,
    PracticeAttempt,
    RubricScores,
    StudentProfile,
    StudyDayPlan,
    StudyPlan,
)
from utils.analytics import compute_progress_metrics


def _make_attempt(topic: str, mode: str, score: float, missing: list[str]) -> PracticeAttempt:
    tc = und = comp = clar = score
    report = EvaluationReport(
        rubric_scores=RubricScores(
            technical_correctness=tc,
            understanding=und,
            completeness=comp,
            clarity=clar,
        ),
        weighted_breakdown={
            "technical_correctness_40": round(tc * 0.40, 2),
            "understanding_25": round(und * 0.25, 2),
            "completeness_20": round(comp * 0.20, 2),
            "clarity_15": round(clar * 0.15, 2),
        },
        total_score=score,
        performance_band="Competent" if score >= 65 else "Developing",
        formula_summary=f"total={score}",
        strengths=["Clear attempt"],
        weaknesses=["Needs more depth"] if score < 70 else ["Minor details"],
        missing_concepts=missing,
        suggestions=["Review edge cases"],
        improved_sample_answer="Sample strong answer.",
    )
    return PracticeAttempt(
        attempt_id=f"ATT-{topic}",
        timestamp="2026-12-11 10:00 UTC",
        mode=mode,  # type: ignore[arg-type]
        topic=topic,
        difficulty="Intermediate",
        question_text=f"Question about {topic}?",
        student_answer="Student answer text.",
        evaluation=report,
        tool_calls=[],
    )


def test_compute_progress_metrics_empty_session_has_no_fake_scores() -> None:
    metrics = compute_progress_metrics(history=[], study_plan=None)
    assert metrics["total_attempts"] == 0
    assert metrics["average_score"] is None
    assert metrics["study_completion_pct"] == 0.0
    assert metrics["overall_progress_pct"] == 0.0
    assert metrics["strongest_topics"] == []
    assert metrics["weakest_topics"] == []


def test_memory_and_analytics_real_calculations() -> None:
    profile = StudentProfile(
        name="Kiran",
        target_role="Python Developer",
        skill_level="Intermediate",
        skills_to_improve=["Python", "SQL", "DSA"],
        daily_study_hours=2.0,
        prep_days=10,
    )
    history = [
        _make_attempt("Python", "Technical", 88.0, []),
        _make_attempt("SQL", "Technical", 56.0, ["HAVING vs WHERE", "Execution order"]),
        _make_attempt("HR", "HR", 76.0, ["Quantified result"]),
    ]
    plan = StudyPlan(
        plan_title="10-Day Plan",
        overview="Focused prep",
        focus_strategy="Prioritize SQL",
        total_days=10,
        total_hours=20.0,
        generated_at="2026-12-11 09:00 UTC",
        days=[
            StudyDayPlan(
                day_number=1,
                day_label="Day 1",
                topic="Python",
                estimated_hours=2.0,
                status="Completed",
            ),
            StudyDayPlan(
                day_number=2,
                day_label="Day 2",
                topic="SQL",
                estimated_hours=2.0,
                status="In Progress",
            ),
        ],
    )

    memory = summarize_memory_for_agents(
        profile=profile,
        history=history,
        study_plan=plan,
        remediation_topics=["SQL Joins"],
    )
    assert memory["total_attempts"] == 3
    assert "Python" in memory["strong_topics"]
    assert "SQL" in memory["weak_topics"]
    assert "SQL Joins" in memory["weak_topics"]
    assert len(memory["asked_questions"]) == 3
    assert memory["study_plan_progress"]["completed_modules"] == 1

    metrics = compute_progress_metrics(history=history, study_plan=plan)
    assert metrics["total_attempts"] == 3
    assert metrics["technical_attempts"] == 2
    assert metrics["hr_attempts"] == 1
    assert metrics["average_score"] == round((88.0 + 56.0 + 76.0) / 3, 1)
    assert metrics["study_completion_pct"] == 50.0
    # 0.40 * 50.0 + 0.60 * 73.3 = 20.0 + 43.98 = 64.0
    assert metrics["overall_progress_pct"] == 64.0
    assert metrics["strongest_topics"][0]["Topic"] == "Python"
    assert metrics["weakest_topics"][0]["Topic"] == "SQL"
    assert metrics["rubric_averages"] is not None
    assert metrics["rubric_averages"]["Correctness / Relevance (40%)"] == round(
        (88.0 + 56.0 + 76.0) / 3, 1
    )
