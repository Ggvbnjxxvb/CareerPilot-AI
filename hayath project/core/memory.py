"""Short-term session memory management for CareerPilot AI."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional
from uuid import uuid4

from core.models import (
    AgentTraceStep,
    GeneratedQuestion,
    PracticeAttempt,
    StudentProfile,
    StudyPlan,
    ToolCallLog,
)


def summarize_memory_for_agents(
    profile: Optional[StudentProfile],
    history: List[PracticeAttempt],
    study_plan: Optional[StudyPlan] = None,
    remediation_topics: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build a structured short-term memory context dictionary for LangGraph agents."""
    asked_questions = [attempt.question_text for attempt in history]
    topic_scores: Dict[str, List[float]] = defaultdict(list)
    missing_concept_counts: Dict[str, int] = defaultdict(int)
    recent_attempts_summary: List[Dict[str, Any]] = []

    for attempt in history:
        topic_scores[attempt.topic].append(attempt.evaluation.total_score)
        for concept in attempt.evaluation.missing_concepts:
            cleaned = concept.strip()
            if cleaned:
                missing_concept_counts[cleaned] += 1

    for attempt in history[-5:]:
        recent_attempts_summary.append(
            {
                "mode": attempt.mode,
                "topic": attempt.topic,
                "difficulty": attempt.difficulty,
                "question": attempt.question_text,
                "score": attempt.evaluation.total_score,
                "weaknesses": attempt.evaluation.weaknesses[:2],
                "missing_concepts": attempt.evaluation.missing_concepts[:3],
            }
        )

    weak_topics: List[str] = []
    strong_topics: List[str] = []
    for topic, scores in topic_scores.items():
        avg = sum(scores) / len(scores)
        if avg < 70.0:
            weak_topics.append(topic)
        elif avg >= 75.0:
            strong_topics.append(topic)

    # Include Planner/Reviewer remediation topics without duplicates.
    seen_weak = {w.lower() for w in weak_topics}
    for rem in remediation_topics or []:
        if rem.strip() and rem.strip().lower() not in seen_weak:
            weak_topics.append(rem.strip())
            seen_weak.add(rem.strip().lower())

    frequent_missing = [
        concept
        for concept, _ in sorted(missing_concept_counts.items(), key=lambda item: item[1], reverse=True)
    ][:6]

    completed_days = (
        sum(1 for d in study_plan.days if d.status == "Completed") if study_plan else 0
    )
    total_plan_days = len(study_plan.days) if study_plan else 0

    return {
        "student_profile": profile.model_dump() if profile else None,
        "total_attempts": len(history),
        "recent_scores": [attempt.evaluation.total_score for attempt in history[-5:]],
        "asked_questions": asked_questions,
        "weak_topics": weak_topics,
        "strong_topics": strong_topics,
        "frequent_missing_concepts": frequent_missing,
        "recent_attempts": recent_attempts_summary,
        "study_plan_progress": {
            "has_plan": study_plan is not None,
            "completed_modules": completed_days,
            "total_modules": total_plan_days,
        },
    }


def init_session_memory() -> None:
    """Initialize all CareerPilot AI keys inside Streamlit session_state."""
    import streamlit as st

    defaults: Dict[str, Any] = {
        "cp_thread_id": f"session-{uuid4().hex[:12]}",
        "cp_profile": None,
        "cp_study_plan": None,
        "cp_history": [],
        "cp_current_tech_question": None,
        "cp_current_hr_question": None,
        "cp_last_tech_attempt": None,
        "cp_last_hr_attempt": None,
        "cp_remediation_topics": [],
        "cp_remediation_notes": [],
        "cp_tool_audit_log": [],
        "cp_last_agent_trace": [],
        "cp_api_key_override": "",
        "cp_model_override": "",
        "cp_progress_reflection": None,
        "cp_active_page": "Goal Setup",
    }
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def reset_session_memory() -> None:
    """Clear practice history, plans, and conversation thread while preserving API key input."""
    import streamlit as st

    preserved_key = st.session_state.get("cp_api_key_override", "")
    for key in list(st.session_state.keys()):
        if key.startswith("cp_"):
            del st.session_state[key]
    init_session_memory()
    st.session_state["cp_api_key_override"] = preserved_key


def record_practice_attempt(
    attempt: PracticeAttempt,
    trace_steps: List[AgentTraceStep],
    remediation_topics: Optional[List[str]] = None,
) -> None:
    """Persist an evaluated practice attempt, tool calls, and remediation focus in session memory."""
    import streamlit as st

    init_session_memory()
    history: List[PracticeAttempt] = st.session_state["cp_history"]
    history.append(attempt)

    if attempt.mode == "Technical":
        st.session_state["cp_last_tech_attempt"] = attempt
    else:
        st.session_state["cp_last_hr_attempt"] = attempt

    audit_log: List[ToolCallLog] = st.session_state["cp_tool_audit_log"]
    audit_log.extend(attempt.tool_calls)
    st.session_state["cp_last_agent_trace"] = trace_steps
    st.session_state["cp_progress_reflection"] = None

    if remediation_topics:
        existing = st.session_state["cp_remediation_topics"]
        seen = {t.lower() for t in existing}
        for topic in remediation_topics:
            if topic.strip() and topic.strip().lower() not in seen:
                existing.append(topic.strip())
                seen.add(topic.strip().lower())

    if attempt.evaluation.remediation_note:
        notes: List[str] = st.session_state["cp_remediation_notes"]
        notes.append(f"[{attempt.topic}] {attempt.evaluation.remediation_note}")


def record_tool_logs_and_trace(
    tool_calls: List[ToolCallLog],
    trace_steps: List[AgentTraceStep],
) -> None:
    """Append tool logs and latest trace steps from non-evaluation agent runs (e.g., Planner/Interviewer)."""
    import streamlit as st

    init_session_memory()
    st.session_state["cp_tool_audit_log"].extend(tool_calls)
    st.session_state["cp_last_agent_trace"] = trace_steps


def update_study_day_status(day_number: int, new_status: str) -> None:
    """Update the completion status of a specific study plan module in session state."""
    import streamlit as st

    plan: Optional[StudyPlan] = st.session_state.get("cp_study_plan")
    if not plan:
        return
    if new_status not in ("Not Started", "In Progress", "Completed"):
        return
    for day in plan.days:
        if day.day_number == day_number:
            day.status = new_status  # type: ignore[assignment]
            break
    st.session_state["cp_study_plan"] = plan


def get_memory_snapshot() -> Dict[str, Any]:
    """Return current session memory summary from Streamlit session_state."""
    import streamlit as st

    init_session_memory()
    return summarize_memory_for_agents(
        profile=st.session_state.get("cp_profile"),
        history=st.session_state.get("cp_history", []),
        study_plan=st.session_state.get("cp_study_plan"),
        remediation_topics=st.session_state.get("cp_remediation_topics", []),
    )
