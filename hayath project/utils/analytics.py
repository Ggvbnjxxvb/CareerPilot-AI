"""Real progress and topic analytics computed strictly from session memory."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from core.models import PracticeAttempt, StudyPlan


def compute_progress_metrics(
    history: List[PracticeAttempt],
    study_plan: Optional[StudyPlan] = None,
) -> Dict[str, Any]:
    """Calculate real, non-fabricated student preparation metrics."""
    total_attempts = len(history)
    technical_attempts = sum(1 for a in history if a.mode == "Technical")
    hr_attempts = sum(1 for a in history if a.mode == "HR")

    scores = [a.evaluation.total_score for a in history]
    average_score: Optional[float] = round(sum(scores) / len(scores), 1) if scores else None
    best_score: Optional[float] = round(max(scores), 1) if scores else None
    latest_score: Optional[float] = round(scores[-1], 1) if scores else None

    rubric_averages: Optional[Dict[str, float]] = None
    if history:
        rubric_averages = {
            "Correctness / Relevance (40%)": round(
                sum(a.evaluation.rubric_scores.technical_correctness for a in history) / len(history),
                1,
            ),
            "Understanding (25%)": round(
                sum(a.evaluation.rubric_scores.understanding for a in history) / len(history),
                1,
            ),
            "Completeness (20%)": round(
                sum(a.evaluation.rubric_scores.completeness for a in history) / len(history),
                1,
            ),
            "Clarity (15%)": round(
                sum(a.evaluation.rubric_scores.clarity for a in history) / len(history),
                1,
            ),
        }

    topic_map: Dict[str, List[float]] = defaultdict(list)
    for attempt in history:
        topic_map[attempt.topic].append(attempt.evaluation.total_score)

    topic_breakdown: List[Dict[str, Any]] = []
    for topic, t_scores in sorted(topic_map.items()):
        topic_breakdown.append(
            {
                "Topic": topic,
                "Attempts": len(t_scores),
                "Avg Score": round(sum(t_scores) / len(t_scores), 1),
                "Best Score": round(max(t_scores), 1),
                "Latest Score": round(t_scores[-1], 1),
            }
        )

    sorted_by_avg_desc = sorted(
        topic_breakdown, key=lambda row: (row["Avg Score"], row["Attempts"]), reverse=True
    )
    sorted_by_avg_asc = sorted(
        topic_breakdown, key=lambda row: (row["Avg Score"], -row["Attempts"])
    )

    strongest_topics = [
        row for row in sorted_by_avg_desc if row["Avg Score"] >= 70.0
    ][:3]
    if not strongest_topics and sorted_by_avg_desc:
        strongest_topics = sorted_by_avg_desc[:2]

    weakest_topics = [
        row for row in sorted_by_avg_asc if row["Avg Score"] < 75.0
    ][:3]
    if not weakest_topics and len(sorted_by_avg_asc) > 1:
        lowest = sorted_by_avg_asc[0]
        if lowest["Avg Score"] < 85.0:
            weakest_topics = [lowest]

    score_trend: List[Dict[str, Any]] = []
    for idx, attempt in enumerate(history, start=1):
        score_trend.append(
            {
                "Attempt": idx,
                "Label": f"#{idx} {attempt.topic}",
                "Topic": attempt.topic,
                "Mode": attempt.mode,
                "Score": attempt.evaluation.total_score,
            }
        )

    study_total_days = len(study_plan.days) if study_plan else 0
    study_completed_days = (
        sum(1 for d in study_plan.days if d.status == "Completed") if study_plan else 0
    )
    study_in_progress_days = (
        sum(1 for d in study_plan.days if d.status == "In Progress") if study_plan else 0
    )
    study_completion_pct = (
        round((study_completed_days / study_total_days) * 100.0, 1)
        if study_total_days > 0
        else 0.0
    )

    if study_total_days > 0 and average_score is not None:
        overall_progress_pct = round(0.40 * study_completion_pct + 0.60 * average_score, 1)
        progress_formula = "40% Study Plan Completion + 60% Interview Avg Score"
    elif average_score is not None:
        overall_progress_pct = round(0.60 * average_score, 1)
        progress_formula = "60% Interview Avg Score (generate Study Plan to unlock full 100% scale)"
    elif study_total_days > 0:
        overall_progress_pct = round(0.40 * study_completion_pct, 1)
        progress_formula = "40% Study Plan Completion (complete interviews to measure readiness)"
    else:
        overall_progress_pct = 0.0
        progress_formula = "Start a Study Plan or Interview Practice to measure real progress"

    return {
        "total_attempts": total_attempts,
        "technical_attempts": technical_attempts,
        "hr_attempts": hr_attempts,
        "average_score": average_score,
        "best_score": best_score,
        "latest_score": latest_score,
        "rubric_averages": rubric_averages,
        "topic_breakdown": topic_breakdown,
        "strongest_topics": strongest_topics,
        "weakest_topics": weakest_topics,
        "score_trend": score_trend,
        "study_total_days": study_total_days,
        "study_completed_days": study_completed_days,
        "study_in_progress_days": study_in_progress_days,
        "study_completion_pct": study_completion_pct,
        "overall_progress_pct": overall_progress_pct,
        "progress_formula": progress_formula,
    }
