"""Backward-compatible facade exposing CareerPilot AI's modular agents and tools.

Preserved so any script or module importing `coach` continues to work safely without
crashing when GEMINI_API_KEY is not yet configured at import time.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from agents.workflow import CareerPilotOrchestrator
from core.models import GeneratedQuestion, StudentProfile
from tools.question_bank import lookup_interview_questions
from tools.score_calculator import calculate_interview_score


def csv_lookup(topic: str, difficulty: str = "", category: str = "Technical") -> Optional[str]:
    """Return a matching sample question from the curated CSV bank."""
    result = lookup_interview_questions(
        topic=topic, difficulty=difficulty, category=category, max_results=1
    )
    matches = result.get("matched_questions") or []
    return matches[0]["question"] if matches else None


def calculate_score(scores: List[float]) -> Optional[float]:
    """Compute average score from a sequence of numeric scores."""
    values = [float(x) for x in scores if x is not None]
    return round(sum(values) / len(values), 2) if values else None


def compute_weighted_rubric(
    technical_correctness: float,
    understanding: float,
    completeness: float,
    clarity: float,
    interview_type: str = "Technical",
) -> Dict[str, Any]:
    """Delegate deterministic 40/25/20/15 rubric score calculation."""
    return calculate_interview_score(
        technical_correctness=technical_correctness,
        understanding=understanding,
        completeness=completeness,
        clarity=clarity,
        interview_type=interview_type,
    )


def get_orchestrator() -> CareerPilotOrchestrator:
    """Create a CareerPilotOrchestrator instance lazily."""
    return CareerPilotOrchestrator()


def planner_agent(skills: str, goal: str, days: int) -> str:
    """Compatibility helper that generates a readable study plan via LangGraph Planner Agent."""
    skill_list = [s.strip() for s in str(skills).split(",") if s.strip()] or ["Python", "DSA"]
    profile = StudentProfile(
        name="Student",
        target_role="Software Developer",
        skill_level="Intermediate",
        skills_to_improve=skill_list,
        daily_study_hours=2.0,
        prep_days=max(3, min(180, int(days))),
    )
    orchestrator = get_orchestrator()
    plan, _, _ = orchestrator.generate_study_plan(
        thread_id="legacy-facade",
        profile=profile,
        memory_snapshot={"weak_topics": [], "note": goal},
    )
    lines = [f"### {plan.plan_title}", plan.overview, ""]
    for day in plan.days:
        lines.append(f"- **{day.day_label}: {day.topic}** ({day.estimated_hours}h)")
    return "\n".join(lines)


def interviewer_agent(topic: str, difficulty: str) -> str:
    """Compatibility helper that generates a question via LangGraph Interviewer Agent."""
    profile = StudentProfile(
        name="Student",
        target_role="Software Developer",
        skill_level="Intermediate",
        skills_to_improve=[topic],
        daily_study_hours=2.0,
        prep_days=14,
    )
    mode = "HR" if topic.strip().upper() == "HR" else "Technical"
    orchestrator = get_orchestrator()
    question, _, _ = orchestrator.generate_question(
        thread_id="legacy-facade",
        profile=profile,
        memory_snapshot={"asked_questions": [], "weak_topics": []},
        mode=mode,  # type: ignore[arg-type]
        topic=topic,
        difficulty=difficulty,
    )
    return question.question_text


def reviewer_agent(question: str, answer: str) -> str:
    """Compatibility helper that evaluates an answer via LangGraph Reviewer Agent."""
    profile = StudentProfile(
        name="Student",
        target_role="Software Developer",
        skill_level="Intermediate",
        skills_to_improve=["Python"],
        daily_study_hours=2.0,
        prep_days=14,
    )
    q_obj = GeneratedQuestion(
        question_id="LEGACY-01",
        mode="Technical",
        topic="General",
        difficulty="Intermediate",
        question_text=str(question),
        key_concepts=["Correctness", "Understanding", "Completeness", "Clarity"],
    )
    orchestrator = get_orchestrator()
    attempt, _, _ = orchestrator.evaluate_answer(
        thread_id="legacy-facade",
        profile=profile,
        memory_snapshot={"recent_attempts": []},
        question=q_obj,
        student_answer=answer,
    )
    ev = attempt.evaluation
    return (
        f"**Score:** {ev.total_score}/100 ({ev.performance_band})\n\n"
        f"**Strengths:** {'; '.join(ev.strengths)}\n\n"
        f"**Suggestions:** {'; '.join(ev.suggestions)}\n\n"
        f"**Improved Sample Answer:** {ev.improved_sample_answer}\n"
        f"SCORE: {ev.total_score}"
    )
