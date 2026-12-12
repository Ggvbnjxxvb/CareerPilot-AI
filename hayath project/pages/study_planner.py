"""Simple AI Study Planner page."""

from __future__ import annotations

from typing import List, Optional

import streamlit as st

from core.config import CareerPilotError, MissingAPIKeyError, get_gemini_api_key
from core.memory import (
    get_memory_snapshot,
    record_tool_logs_and_trace,
    update_study_day_status,
)
from core.models import AgentTraceStep, StudentProfile, StudyPlan, ToolCallLog
from utils.ui_components import (
    render_agent_and_tool_trace,
    render_api_key_missing_banner,
    render_missing_profile_notice,
    render_page_header,
)


def _format_plan_markdown(plan: StudyPlan, profile: StudentProfile) -> str:
    lines = [
        f"# {plan.plan_title}",
        f"Student: {profile.name} | Role: {profile.target_role} | Level: {profile.skill_level}",
        f"Duration: {plan.total_days} days | Total Hours: {plan.total_hours}",
        "",
        plan.overview,
        "",
    ]
    for day in plan.days:
        lines.append(f"## {day.day_label}: {day.topic} ({day.estimated_hours}h) [{day.status}]")
        lines.append("Objectives: " + "; ".join(day.learning_objectives))
        lines.append("Exercises: " + "; ".join(day.suggested_exercises))
        lines.append("Practice Tasks: " + "; ".join(day.practice_tasks))
        lines.append("")
    return "\n".join(lines)


def _on_status_change(day_number: int, widget_key: str) -> None:
    update_study_day_status(day_number, st.session_state.get(widget_key, "Not Started"))


def render() -> None:
    render_page_header(
        title="AI Study Planner",
        subtitle="Generate a daily preparation plan tailored to your role, level, and schedule.",
    )

    if render_missing_profile_notice():
        return

    profile: StudentProfile = st.session_state["cp_profile"]
    remediation_topics: List[str] = st.session_state.get("cp_remediation_topics", [])

    st.caption(
        f"Profile: {profile.name} · {profile.target_role} · {profile.skill_level} · "
        f"{profile.daily_study_hours}h/day for {profile.prep_days} days"
    )
    if remediation_topics:
        st.caption(f"Focus areas from recent practice: {', '.join(remediation_topics)}")

    api_key = get_gemini_api_key(st.session_state.get("cp_api_key_override"))
    if not api_key:
        render_api_key_missing_banner()

    plan: Optional[StudyPlan] = st.session_state.get("cp_study_plan")
    btn_label = "Regenerate Study Plan" if plan else "Generate Personalized Study Plan"

    if st.button(btn_label, type="primary", disabled=not bool(api_key)):
        orchestrator = st.session_state["cp_orchestrator"]
        memory_snapshot = get_memory_snapshot()
        with st.spinner("Generating study plan..."):
            try:
                new_plan, tool_calls, trace_steps = orchestrator.generate_study_plan(
                    thread_id=st.session_state["cp_thread_id"],
                    profile=profile,
                    memory_snapshot=memory_snapshot,
                    api_key=api_key,
                )
                st.session_state["cp_study_plan"] = new_plan
                st.session_state["cp_planner_tools"] = tool_calls
                st.session_state["cp_planner_trace"] = trace_steps
                record_tool_logs_and_trace(tool_calls, trace_steps)
                st.rerun()
            except MissingAPIKeyError:
                render_api_key_missing_banner()
            except CareerPilotError as exc:
                st.error(f"Could not generate study plan: {exc}")

    plan = st.session_state.get("cp_study_plan")
    if not plan:
        return

    completed = sum(1 for d in plan.days if d.status == "Completed")
    total_modules = len(plan.days)
    pct = round((completed / total_modules) * 100.0, 1) if total_modules else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Modules", f"{total_modules} ({plan.total_days} days)")
    m2.metric("Total Hours", f"{plan.total_hours:.1f} hrs")
    m3.metric("Completed", f"{completed}/{total_modules} ({pct:.0f}%)")
    st.progress(min(1.0, pct / 100.0))

    st.subheader(plan.plan_title)
    st.write(plan.overview)

    st.download_button(
        "Download Plan (.md)",
        data=_format_plan_markdown(plan, profile),
        file_name="careerpilot_study_plan.md",
        mime="text/markdown",
    )

    status_options = ["Not Started", "In Progress", "Completed"]
    for day in plan.days:
        with st.expander(
            f"{day.day_label}: {day.topic} ({day.estimated_hours:.1f}h) — {day.status}",
            expanded=(day.day_number == 1),
        ):
            left, right = st.columns([2.2, 1.0])
            with left:
                st.markdown("**Objectives**")
                for obj in day.learning_objectives:
                    st.write(f"- {obj}")
                st.markdown("**Exercises**")
                for ex in day.suggested_exercises:
                    st.write(f"- {ex}")
                st.markdown("**Practice Tasks**")
                for task in day.practice_tasks:
                    st.write(f"- {task}")
            with right:
                w_key = f"study_status_day_{day.day_number}"
                st.selectbox(
                    "Status",
                    options=status_options,
                    index=status_options.index(day.status),
                    key=w_key,
                    on_change=_on_status_change,
                    args=(day.day_number, w_key),
                )

    planner_trace: List[AgentTraceStep] = st.session_state.get("cp_planner_trace", [])
    planner_tools: List[ToolCallLog] = st.session_state.get("cp_planner_tools", [])
    render_agent_and_tool_trace(planner_trace, planner_tools)
