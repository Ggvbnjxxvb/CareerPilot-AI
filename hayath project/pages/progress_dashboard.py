"""Proper, clean light-theme Progress Dashboard backed strictly by real session data."""

from __future__ import annotations

import json
from typing import List, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from core.config import CareerPilotError, MissingAPIKeyError, get_gemini_api_key
from core.memory import get_memory_snapshot
from core.models import PracticeAttempt, StudentProfile, StudyPlan, ToolCallLog
from utils.analytics import compute_progress_metrics
from utils.ui_components import render_api_key_missing_banner, render_page_header


def _render_readiness_checklist(
    profile: Optional[StudentProfile],
    study_plan: Optional[StudyPlan],
    metrics: dict,
) -> None:
    """Display a clean checklist of preparation milestones with quick navigation."""
    with st.container(border=True):
        st.markdown("**Preparation Checklist**")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            done_profile = profile is not None
            st.write(f"**1. Goal Setup**\n\n{'Completed' if done_profile else 'Pending'}")
            if not done_profile and st.button("Set Goals", key="dash_go_goals"):
                st.session_state["cp_active_page"] = "Goal Setup"
                st.rerun()
        with c2:
            done_plan = study_plan is not None
            completed_days = metrics.get("study_completed_days", 0)
            total_days = metrics.get("study_total_days", 0)
            plan_status = f"{completed_days}/{total_days} done" if done_plan else "Pending"
            st.write(f"**2. Study Plan**\n\n{plan_status}")
            if not done_plan and st.button("Create Plan", key="dash_go_plan"):
                st.session_state["cp_active_page"] = "Study Planner"
                st.rerun()
        with c3:
            tech_cnt = metrics.get("technical_attempts", 0)
            st.write(f"**3. Technical Q&A**\n\n{tech_cnt} attempt(s)")
            if tech_cnt == 0 and st.button("Practice Tech", key="dash_go_tech"):
                st.session_state["cp_active_page"] = "Technical Interview"
                st.rerun()
        with c4:
            hr_cnt = metrics.get("hr_attempts", 0)
            st.write(f"**4. HR Interview**\n\n{hr_cnt} attempt(s)")
            if hr_cnt == 0 and st.button("Practice HR", key="dash_go_hr"):
                st.session_state["cp_active_page"] = "HR Interview"
                st.rerun()


def render() -> None:
    profile: Optional[StudentProfile] = st.session_state.get("cp_profile")
    subtitle = (
        f"Tracking real preparation metrics for {profile.name} ({profile.target_role})."
        if profile
        else "Track your real practice scores, topic strengths, study completion, and session history."
    )
    render_page_header(title="Progress Dashboard", subtitle=subtitle)

    history: List[PracticeAttempt] = st.session_state.get("cp_history", [])
    study_plan: Optional[StudyPlan] = st.session_state.get("cp_study_plan")
    tool_audit_log: List[ToolCallLog] = st.session_state.get("cp_tool_audit_log", [])
    remediation_topics: List[str] = st.session_state.get("cp_remediation_topics", [])

    metrics = compute_progress_metrics(history=history, study_plan=study_plan)

    # Top KPI Metric Strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Questions Attempted",
        str(metrics["total_attempts"]),
        delta=f"Tech: {metrics['technical_attempts']} · HR: {metrics['hr_attempts']}",
        delta_color="off",
    )
    avg_val = f"{metrics['average_score']:.1f}/100" if metrics["average_score"] is not None else "—"
    best_delta = (
        f"Best: {metrics['best_score']:.1f}/100"
        if metrics["best_score"] is not None
        else "No attempts yet"
    )
    k2.metric("Average Score", avg_val, delta=best_delta, delta_color="off")

    study_val = (
        f"{metrics['study_completion_pct']:.1f}%"
        if metrics["study_total_days"] > 0
        else "—"
    )
    study_delta = (
        f"{metrics['study_completed_days']}/{metrics['study_total_days']} modules"
        if metrics["study_total_days"] > 0
        else "No plan yet"
    )
    k3.metric("Study Plan Completion", study_val, delta=study_delta, delta_color="off")
    k4.metric("Overall Progress", f"{metrics['overall_progress_pct']:.1f}%")

    st.progress(min(1.0, metrics["overall_progress_pct"] / 100.0))
    st.caption(metrics["progress_formula"])

    # Checklist when user hasn't completed every core milestone yet
    if (
        profile is None
        or study_plan is None
        or metrics["technical_attempts"] == 0
        or metrics["hr_attempts"] == 0
    ):
        _render_readiness_checklist(profile=profile, study_plan=study_plan, metrics=metrics)

    if metrics["total_attempts"] == 0:
        if study_plan is None:
            st.info("Complete Goal Setup and practice a question or generate a study plan to populate charts and history.")
        return

    # Topic Strengths, Focus Areas & Rubric Averages
    col_strong, col_weak, col_rubric = st.columns([1.0, 1.0, 1.2])
    with col_strong:
        with st.container(border=True):
            st.markdown("**Strongest Topics**")
            if metrics["strongest_topics"]:
                for row in metrics["strongest_topics"]:
                    st.write(
                        f"- **{row['Topic']}**: {row['Avg Score']}/100 ({row['Attempts']} attempt(s))"
                    )
            else:
                st.caption("Complete more attempts to rank strengths.")

    with col_weak:
        with st.container(border=True):
            st.markdown("**Weakest / Focus Topics**")
            if metrics["weakest_topics"]:
                for row in metrics["weakest_topics"]:
                    st.write(
                        f"- **{row['Topic']}**: {row['Avg Score']}/100 ({row['Attempts']} attempt(s))"
                    )
            else:
                st.caption("No topic averages below 75/100.")
            if remediation_topics:
                st.caption(f"Queued by Coach: {', '.join(remediation_topics)}")

    with col_rubric:
        with st.container(border=True):
            st.markdown("**Average Rubric Breakdown**")
            rubric_avg = metrics.get("rubric_averages") or {}
            for label, val in rubric_avg.items():
                st.write(f"{label}: **{val:.1f}/100**")
                st.progress(max(0.0, min(1.0, val / 100.0)))

    # Visual Charts
    ch1, ch2 = st.columns(2)
    with ch1:
        with st.container(border=True):
            trend_df = pd.DataFrame(metrics["score_trend"])
            fig_trend = px.line(
                trend_df,
                x="Attempt",
                y="Score",
                markers=True,
                hover_data=["Topic", "Mode"],
                title="Score Progression",
            )
            fig_trend.update_layout(
                template="plotly_white",
                height=310,
                yaxis=dict(range=[0, 105]),
                xaxis=dict(dtick=1),
                margin=dict(l=20, r=20, t=42, b=20),
            )
            fig_trend.update_traces(
                line=dict(color="#2563EB", width=2.5),
                marker=dict(size=8, color="#2563EB"),
            )
            st.plotly_chart(fig_trend, width="stretch")

    with ch2:
        with st.container(border=True):
            topic_df = pd.DataFrame(metrics["topic_breakdown"])
            fig_topic = px.bar(
                topic_df,
                x="Topic",
                y="Avg Score",
                text="Avg Score",
                hover_data=["Attempts", "Best Score"],
                title="Average Score by Topic",
            )
            fig_topic.update_layout(
                template="plotly_white",
                height=310,
                yaxis=dict(range=[0, 105]),
                margin=dict(l=20, r=20, t=42, b=20),
            )
            fig_topic.update_traces(marker_color="#2563EB", textposition="outside")
            st.plotly_chart(fig_topic, width="stretch")

    # Structured History, Topic Table & Answer Review Tabs
    tab_history, tab_topics, tab_review = st.tabs(
        ["Practice History", "Topic Summary", "Review Past Answers"]
    )

    with tab_history:
        mode_filter = st.radio(
            "Filter by Interview Type",
            options=["All", "Technical", "HR"],
            horizontal=True,
            key="dash_history_filter",
        )
        filtered = [
            a for a in reversed(history) if mode_filter == "All" or a.mode == mode_filter
        ]
        if filtered:
            history_rows = [
                {
                    "Time": a.timestamp,
                    "Mode": a.mode,
                    "Topic": a.topic,
                    "Difficulty": a.difficulty,
                    "Score": a.evaluation.total_score,
                    "Band": a.evaluation.performance_band,
                    "Question": a.question_text[:95] + ("..." if len(a.question_text) > 95 else ""),
                }
                for a in filtered
            ]
            st.dataframe(pd.DataFrame(history_rows), width="stretch", hide_index=True)
        else:
            st.caption(f"No {mode_filter} attempts recorded yet.")

    with tab_topics:
        st.dataframe(
            pd.DataFrame(metrics["topic_breakdown"]),
            width="stretch",
            hide_index=True,
        )

    with tab_review:
        for idx, attempt in enumerate(reversed(history), start=1):
            with st.expander(
                f"#{idx} [{attempt.mode} · {attempt.topic}] — {attempt.evaluation.total_score:.1f}/100 ({attempt.evaluation.performance_band})",
                expanded=(idx == 1),
            ):
                st.write(f"**Question:** {attempt.question_text}")
                st.write(f"**Your Answer:** {attempt.student_answer}")
                if attempt.evaluation.missing_concepts:
                    st.write(
                        f"**Missing Concepts:** {', '.join(attempt.evaluation.missing_concepts)}"
                    )
                st.write(f"**Improved Sample Answer:** {attempt.evaluation.improved_sample_answer}")

    # AI Progress Summary
    st.subheader("AI Progress Summary")
    api_key = get_gemini_api_key(st.session_state.get("cp_api_key_override"))
    if not api_key:
        render_api_key_missing_banner()
    elif st.button("Generate Progress Summary", type="primary"):
        orchestrator = st.session_state["cp_orchestrator"]
        memory_snapshot = get_memory_snapshot()
        with st.spinner("Generating summary..."):
            try:
                reflection, _ = orchestrator.generate_reflection(
                    thread_id=st.session_state["cp_thread_id"],
                    profile=profile,
                    memory_snapshot=memory_snapshot,
                    metrics=metrics,
                    api_key=api_key,
                )
                st.session_state["cp_progress_reflection"] = reflection
            except MissingAPIKeyError:
                render_api_key_missing_banner()
            except CareerPilotError as exc:
                st.error(f"Could not generate summary: {exc}")

    if st.session_state.get("cp_progress_reflection"):
        with st.container(border=True):
            st.markdown(st.session_state["cp_progress_reflection"])

    if tool_audit_log:
        with st.expander(f"Session Python Tool Calls ({len(tool_audit_log)})", expanded=False):
            for idx, call in enumerate(reversed(tool_audit_log), start=1):
                st.write(
                    f"{idx}. `{call.tool_name}` ({call.agent}) — {call.status} at {call.timestamp}"
                )
                st.code(
                    json.dumps({"arguments": call.arguments, "result": call.result}, indent=2),
                    language="json",
                )
