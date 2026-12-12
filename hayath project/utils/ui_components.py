"""Minimal light-theme UI helpers and evaluation report components."""

from __future__ import annotations

import json
from typing import List, Optional

import streamlit as st

from core.models import AgentTraceStep, PracticeAttempt, StudentProfile, ToolCallLog


def inject_custom_css() -> None:
    """Apply clean, minimal spacing and subtle typography tweaks for light theme."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 980px;
        }
        h1, h2, h3 {
            letter-spacing: -0.015em;
            color: #0F172A;
        }
        div[data-testid="stMetric"] {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a simple, clean page title and one-line subtitle."""
    st.title(title)
    st.caption(subtitle)
    st.divider()


def render_api_key_missing_banner() -> None:
    """Display clear instructions when GEMINI_API_KEY is missing."""
    st.warning(
        "**Gemini API Key Missing.** Add `GEMINI_API_KEY` in `.env`, `.streamlit/secrets.toml`, "
        "or paste it in the **Sidebar → Gemini API Key** section."
    )


def render_missing_profile_notice(page_key_target: str = "Goal Setup") -> bool:
    """Prompt user to save Goal Setup first if no profile exists. Returns True if missing."""
    profile: Optional[StudentProfile] = st.session_state.get("cp_profile")
    if profile is not None:
        return False

    st.info("Please save your **Goal Setup** profile first so the coach can personalize your session.")
    if st.button("Go to Goal Setup", type="primary"):
        st.session_state["cp_active_page"] = page_key_target
        st.rerun()
    return True


def render_agent_and_tool_trace(
    trace_steps: List[AgentTraceStep],
    tool_calls: List[ToolCallLog],
    title: str = "Agent & Tool Execution Details",
) -> None:
    """Display LangGraph agent steps and invoked Python tools inside a clean collapsed expander."""
    if not trace_steps and not tool_calls:
        return

    with st.expander(title, expanded=False):
        if trace_steps:
            st.markdown("**Agent Workflow**")
            for idx, step in enumerate(trace_steps, start=1):
                st.write(f"{idx}. **{step.agent}** ({step.action}) — {step.summary}")

        if tool_calls:
            st.markdown("**Python Tools Invoked**")
            for idx, call in enumerate(tool_calls, start=1):
                st.write(
                    f"{idx}. `{call.tool_name}` called by {call.agent} "
                    f"[{call.status}] at {call.timestamp}"
                )
                c1, c2 = st.columns(2)
                with c1:
                    st.caption("Inputs")
                    st.code(json.dumps(call.arguments, indent=2), language="json")
                with c2:
                    st.caption("Output")
                    st.code(json.dumps(call.result, indent=2), language="json")


def render_evaluation_report(attempt: PracticeAttempt, is_hr: bool = False) -> None:
    """Render a clean, minimal rubric evaluation report."""
    ev = attempt.evaluation
    rubric = ev.rubric_scores

    st.subheader("Evaluation Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Score", f"{ev.total_score:.1f} / 100")
    c2.metric("Level", ev.performance_band)
    c3.metric("Topic", f"{attempt.topic} ({attempt.difficulty})")
    st.caption(f"Rubric calculation: `{ev.formula_summary}`")

    st.markdown("**Rubric Breakdown**")
    first_label = "Role Relevance (40%)" if is_hr else "Technical Correctness (40%)"
    criteria = [
        (first_label, rubric.technical_correctness),
        ("Understanding (25%)", rubric.understanding),
        ("Completeness (20%)", rubric.completeness),
        ("Clarity (15%)", rubric.clarity),
    ]

    r1, r2 = st.columns(2)
    for idx, (label, raw) in enumerate(criteria):
        with r1 if idx % 2 == 0 else r2:
            st.write(f"{label}: **{raw:.0f}/100**")
            st.progress(max(0.0, min(1.0, raw / 100.0)))

    if is_hr and (ev.hr_communication_note or ev.hr_relevance_note or ev.hr_completeness_note):
        st.markdown("**HR Feedback Summary**")
        if ev.hr_communication_note:
            st.write(f"- **Communication:** {ev.hr_communication_note}")
        if ev.hr_relevance_note:
            st.write(f"- **Relevance:** {ev.hr_relevance_note}")
        if ev.hr_completeness_note:
            st.write(f"- **Completeness:** {ev.hr_completeness_note}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Strengths**")
        for item in ev.strengths:
            st.write(f"- {item}")

        st.markdown("**Missing Concepts**")
        if ev.missing_concepts:
            for item in ev.missing_concepts:
                st.write(f"- {item}")
        else:
            st.write("- None")

    with col_right:
        st.markdown("**Weaknesses**")
        for item in ev.weaknesses:
            st.write(f"- {item}")

        st.markdown("**Suggestions**")
        for item in ev.suggestions:
            st.write(f"- {item}")

    st.markdown("**Improved Sample Answer**")
    with st.container(border=True):
        st.write(ev.improved_sample_answer)

    if ev.remediation_note:
        st.info(f"**Next Focus (Planner Agent):** {ev.remediation_note}")
