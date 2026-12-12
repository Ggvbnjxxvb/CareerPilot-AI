"""Simple HR Interview Practice page."""

from __future__ import annotations

from typing import List, Optional

import streamlit as st

from core.config import (
    DIFFICULTY_LEVELS,
    HR_FOCUS_AREAS,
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
        title="HR Interview",
        subtitle="Practice behavioral questions with feedback on communication, relevance, and completeness.",
    )

    if render_missing_profile_notice():
        return

    profile: StudentProfile = st.session_state["cp_profile"]
    api_key = get_gemini_api_key(st.session_state.get("cp_api_key_override"))
    if not api_key:
        render_api_key_missing_banner()

    if "cp_hr_answer_version" not in st.session_state:
        st.session_state["cp_hr_answer_version"] = 0

    c1, c2 = st.columns(2)
    with c1:
        focus_area = st.selectbox("HR Focus", HR_FOCUS_AREAS, key="hr_focus_select")
    with c2:
        difficulty = st.selectbox("Difficulty", DIFFICULTY_LEVELS, index=1, key="hr_diff_select")

    if st.button("Generate HR Question", type="primary", disabled=not bool(api_key)):
        orchestrator = st.session_state["cp_orchestrator"]
        memory_snapshot = get_memory_snapshot()
        with st.spinner("Generating HR question..."):
            try:
                q_obj, tool_calls, trace_steps = orchestrator.generate_question(
                    thread_id=st.session_state["cp_thread_id"],
                    profile=profile,
                    memory_snapshot=memory_snapshot,
                    mode="HR",
                    topic=focus_area,
                    difficulty=difficulty,
                    prioritize_weak=True,
                    api_key=api_key,
                )
                st.session_state["cp_current_hr_question"] = q_obj
                st.session_state["cp_last_hr_attempt"] = None
                st.session_state["cp_hr_q_tools"] = tool_calls
                st.session_state["cp_hr_q_trace"] = trace_steps
                st.session_state["cp_hr_answer_version"] += 1
                record_tool_logs_and_trace(tool_calls, trace_steps)
                st.rerun()
            except MissingAPIKeyError:
                render_api_key_missing_banner()
            except CareerPilotError as exc:
                st.error(f"HR question generation failed: {exc}")

    question: Optional[GeneratedQuestion] = st.session_state.get("cp_current_hr_question")
    if not question:
        return

    with st.container(border=True):
        st.caption(f"HR · {question.topic} · {question.difficulty}")
        st.markdown(f"#### {question.question_text}")
        if question.hint:
            with st.expander("Show Hint", expanded=False):
                st.write(question.hint)

    q_trace: List[AgentTraceStep] = st.session_state.get("cp_hr_q_trace", [])
    q_tools: List[ToolCallLog] = st.session_state.get("cp_hr_q_tools", [])
    render_agent_and_tool_trace(q_trace, q_tools, title="Question Generation Tool Details")

    answer_key = f"hr_answer_input_{st.session_state['cp_hr_answer_version']}"
    student_answer = st.text_area(
        "Your Answer",
        height=170,
        key=answer_key,
        placeholder="Write your response here...",
    )

    if st.button("Submit HR Answer", type="primary", disabled=not bool(api_key)):
        try:
            cleaned_answer = validate_answer_text(student_answer)
        except ValidationError as exc:
            st.warning(str(exc))
        else:
            orchestrator = st.session_state["cp_orchestrator"]
            memory_snapshot = get_memory_snapshot()
            with st.spinner("Evaluating HR answer..."):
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
                    st.session_state["cp_hr_eval_trace"] = eval_trace
                    st.rerun()
                except MissingAPIKeyError:
                    render_api_key_missing_banner()
                except CareerPilotError as exc:
                    st.error(f"HR evaluation failed: {exc}")

    last_attempt: Optional[PracticeAttempt] = st.session_state.get("cp_last_hr_attempt")
    if last_attempt and last_attempt.question_text == question.question_text:
        st.divider()
        render_evaluation_report(last_attempt, is_hr=True)
        eval_trace: List[AgentTraceStep] = st.session_state.get("cp_hr_eval_trace", [])
        render_agent_and_tool_trace(
            eval_trace,
            last_attempt.tool_calls,
            title="Evaluation Agent & Tool Details",
        )
