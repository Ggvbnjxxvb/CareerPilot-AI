"""Deterministic Python calculation tools for rubric scoring and study allocation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.config import RUBRIC_WEIGHTS, ToolExecutionError


def _validate_subscore(name: str, value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ToolExecutionError(f"Rubric score '{name}' must be a number between 0 and 100.") from exc
    if numeric < 0.0 or numeric > 100.0:
        raise ToolExecutionError(
            f"Rubric score '{name}' must be between 0 and 100 (received {numeric})."
        )
    return round(numeric, 2)


def calculate_interview_score(
    technical_correctness: float,
    understanding: float,
    completeness: float,
    clarity: float,
    interview_type: str = "Technical",
) -> Dict[str, Any]:
    """Deterministically compute the weighted rubric score out of 100.

    Rubric weights:
    - Technical correctness / Role relevance: 40%
    - Understanding: 25%
    - Completeness: 20%
    - Clarity: 15%
    """
    tc = _validate_subscore("technical_correctness", technical_correctness)
    und = _validate_subscore("understanding", understanding)
    comp = _validate_subscore("completeness", completeness)
    clar = _validate_subscore("clarity", clarity)

    w_tc = round(tc * RUBRIC_WEIGHTS["technical_correctness"], 2)
    w_und = round(und * RUBRIC_WEIGHTS["understanding"], 2)
    w_comp = round(comp * RUBRIC_WEIGHTS["completeness"], 2)
    w_clar = round(clar * RUBRIC_WEIGHTS["clarity"], 2)

    total_score = round(min(100.0, max(0.0, w_tc + w_und + w_comp + w_clar)), 2)

    if total_score >= 83.0:
        band = "Interview Ready"
    elif total_score >= 65.0:
        band = "Competent"
    elif total_score >= 45.0:
        band = "Developing"
    else:
        band = "Needs Immediate Review"

    raw_scores = {
        "Technical Correctness" if interview_type != "HR" else "Role Relevance": tc,
        "Understanding": und,
        "Completeness": comp,
        "Clarity": clar,
    }
    strongest_dim = max(raw_scores.items(), key=lambda item: item[1])[0]
    weakest_dim = min(raw_scores.items(), key=lambda item: item[1])[0]

    formula_summary = (
        f"(0.40 × {tc:.1f}) + (0.25 × {und:.1f}) + "
        f"(0.20 × {comp:.1f}) + (0.15 × {clar:.1f}) = {total_score:.2f}/100"
    )

    return {
        "interview_type": interview_type,
        "raw_scores": {
            "technical_correctness": tc,
            "understanding": und,
            "completeness": comp,
            "clarity": clar,
        },
        "weighted_breakdown": {
            "technical_correctness_40": w_tc,
            "understanding_25": w_und,
            "completeness_20": w_comp,
            "clarity_15": w_clar,
        },
        "total_score": total_score,
        "performance_band": band,
        "strongest_dimension": strongest_dim,
        "weakest_dimension": weakest_dim,
        "formula_summary": formula_summary,
    }


def calculate_study_allocation(
    skills_to_improve: List[str],
    daily_hours: float,
    prep_days: int,
    weak_topics_from_history: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Deterministically allocate study modules, daily time splits, and topic priority."""
    try:
        hours = float(daily_hours)
        days = int(prep_days)
    except (TypeError, ValueError) as exc:
        raise ToolExecutionError("daily_hours and prep_days must be numeric.") from exc

    if hours < 0.5 or hours > 12.0:
        raise ToolExecutionError("daily_hours must be between 0.5 and 12.0.")
    if days < 3 or days > 180:
        raise ToolExecutionError("prep_days must be between 3 and 180.")

    cleaned_skills = [str(s).strip() for s in (skills_to_improve or []) if str(s).strip()]
    if not cleaned_skills:
        cleaned_skills = ["Python", "DSA", "SQL"]

    weak_history = [str(w).strip() for w in (weak_topics_from_history or []) if str(w).strip()]
    # Prioritize weak topics discovered during interview practice first, then remaining target skills.
    prioritized: List[str] = []
    seen = set()
    for item in weak_history + cleaned_skills:
        if item.lower() not in seen:
            prioritized.append(item)
            seen.add(item.lower())

    total_hours = round(hours * days, 1)
    # Keep module count crisp so Gemini returns rich, complete JSON even for 60-90 day timelines.
    module_count = days if days <= 14 else 14
    days_per_module = round(days / module_count, 2)

    daily_minutes = int(round(hours * 60))
    concept_minutes = int(round(daily_minutes * 0.40))
    exercise_minutes = int(round(daily_minutes * 0.35))
    practice_minutes = max(5, daily_minutes - concept_minutes - exercise_minutes)

    schedule_windows: List[Dict[str, Any]] = []
    if days <= 14:
        for idx in range(1, module_count + 1):
            topic = prioritized[(idx - 1) % len(prioritized)]
            schedule_windows.append(
                {
                    "module_index": idx,
                    "day_label": f"Day {idx}",
                    "suggested_focus": topic,
                    "hours_allocated": round(hours, 1),
                }
            )
    else:
        for idx in range(1, module_count + 1):
            start_day = int(round((idx - 1) * days / module_count)) + 1
            end_day = int(round(idx * days / module_count))
            end_day = max(start_day, min(days, end_day))
            topic = prioritized[(idx - 1) % len(prioritized)]
            label = f"Day {start_day}" if start_day == end_day else f"Days {start_day}-{end_day}"
            span_days = end_day - start_day + 1
            schedule_windows.append(
                {
                    "module_index": idx,
                    "day_label": label,
                    "suggested_focus": topic,
                    "hours_allocated": round(hours * span_days, 1),
                }
            )

    return {
        "total_days": days,
        "total_study_hours": total_hours,
        "module_count": module_count,
        "avg_days_per_module": days_per_module,
        "prioritized_topics": prioritized,
        "daily_time_split_minutes": {
            "concept_learning_40pct": concept_minutes,
            "hands_on_exercises_35pct": exercise_minutes,
            "mock_interview_practice_25pct": practice_minutes,
        },
        "recommended_schedule_windows": schedule_windows,
    }
