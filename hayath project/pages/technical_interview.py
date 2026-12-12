"""Simple Technical Interview Practice page."""

from __future__ import annotations

from typing import List, Optional

import streamlit as st

from core.config import (
    DIFFICULTY_LEVELS,
    TECHNICAL_TOPICS,
    CareerPilotError,
    MissingAPIKeyError,
    ValidationError,
    get_gemini_api_key,
)
from core.memory import (
    get_memory_snapshot,
    record_practice_attempt,
    record_tool_logs_and_trace,
)
from core.models import (
    AgentTraceStep,
    GeneratedQuestion,
    PracticeAttempt,
    StudentProfile,
    ToolCallLog,
)
from utils.ui_components import (
    render_agent_and_tool_trace,
    render_api_key_missing_banner,
    render_evaluation_report,
    render_missing_profile_notice,
    render_page_header,
)
from utils.validators import validate_answer_text


def render() -> None:
    render_page_header(
        title="Technical Interview",
        subtitle="Practice one technical question at a time and receive rubric-based feedback.",
    )

    if render_missing_profile_notice():
        return

    profile: StudentProfile = st.session_state["cp_profile"]
    api_key = get_gemini_api_key(st.session_state.get("cp_api_key_override"))
    if not api_key:
        render_api_key_missing_banner()

    if "cp_tech_answer_version" not in st.session_state:
        st.session_state["cp_tech_answer_version"] = 0

    c1, c2 = st.columns(2)
    with c1:
        topic = st.selectbox("Topic", TECHNICAL_TOPICS, key="tech_topic_select")
    with c2:
        default_diff = (
            DIFFICULTY_LEVELS.index(profile.skill_level)
            if profile.skill_level in DIFFICULTY_LEVELS
            else 1
        )
        difficulty = st.selectbox(
            "Difficulty", DIFFICULTY_LEVELS, index=default_diff, key="tech_diff_select"
        )

    prioritize_weak = st.checkbox("Use weak topics from session memory", value=True)

    if st.button("Generate Technical Question", type="primary", disabled=not bool(api_key)):
        orchestrator = st.session_state["cp_orchestrator"]
        memory_snapshot = get_memory_snapshot()
        with st.spinner("Generating question..."):
            try:
                q_obj, tool_calls, trace_steps = orchestrator.generate_question(
                    thread_id=st.session_state["cp_thread_id"],
                    profile=profile,
                    memory_snapshot=memory_snapshot,
                    mode="Technical",
                    topic=topic,
                    difficulty=difficulty,
                    prioritize_weak=prioritize_weak,
                    api_key=api_key,
                )
                st.session_state["cp_current_tech_question"] = q_obj
                st.session_state["cp_last_tech_attempt"] = None
                st.session_state["cp_tech_q_tools"] = tool_calls
                st.session_state["cp_tech_q_trace"] = trace_steps
                st.session_state["cp_tech_answer_version"] += 1
                record_tool_logs_and_trace(tool_calls, trace_steps)
                st.rerun()
            except MissingAPIKeyError:
                render_api_key_missing_banner()
            except CareerPilotError as exc:
                st.error(f"Question generation failed: {exc}")

    question: Optional[GeneratedQuestion] = st.session_state.get("cp_current_tech_question")
    if not question:
        return

    with st.container(border=True):
        st.caption(f"{question.topic} · {question.difficulty} · Ref: {question.source_reference or question.question_id}")
        st.markdown(f"#### {question.question_text}")
        if question.hint:
            with st.expander("Show Hint", expanded=False):
                st.write(question.hint)

    q_trace: List[AgentTraceStep] = st.session_state.get("cp_tech_q_trace", [])
    q_tools: List[ToolCallLog] = st.session_state.get("cp_tech_q_tools", [])
    render_agent_and_tool_trace(q_trace, q_tools, title="Question Generation Tool Details")

    answer_key = f"tech_answer_input_{st.session_state['cp_tech_answer_version']}"
    student_answer = st.text_area(
        "Your Answer",
        height=170,
        key=answer_key,
        placeholder="Write your answer here...",
    )

    if st.button("Submit Answer", type="primary", disabled=not bool(api_key)):
        try:
            cleaned_answer = validate_answer_text(student_answer)
        except ValidationError as exc:
            st.warning(str(exc))
        else:
            orchestrator = st.session_state["cp_orchestrator"]
            memory_snapshot = get_memory_snapshot()
            with st.spinner("Evaluating answer..."):
                try:
                    attempt, remediation_topics, eval_trace = orchestrator.evaluate_answer(
                        thread_id=st.session_state["cp_thread_id"],
                        profile=profile,
                        memory_snapshot=memory_snapshot,
                        question=question,
                        student_answer=cleaned_answer,
                        api_key=api_key,
                    )
                    record_practice_attempt(
                        attempt=attempt,
                        trace_steps=eval_trace,
                        remediation_topics=remediation_topics,
                    )
                    st.session_state["cp_tech_eval_trace"] = eval_trace
                    st.rerun()
                except MissingAPIKeyError:
                    render_api_key_missing_banner()
                except CareerPilotError as exc:
                    st.error(f"Evaluation failed: {exc}")

    last_attempt: Optional[PracticeAttempt] = st.session_state.get("cp_last_tech_attempt")
    if last_attempt and last_attempt.question_text == question.question_text:
        st.divider()
        render_evaluation_report(last_attempt, is_hr=False)
        eval_trace: List[AgentTraceStep] = st.session_state.get("cp_tech_eval_trace", [])
        render_agent_and_tool_trace(
            eval_trace,
            last_attempt.tool_calls,
            title="Evaluation Agent & Tool Details",
        )
