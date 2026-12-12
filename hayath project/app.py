"""CareerPilot AI – Placement Preparation Coach (Streamlit Entry Point)."""

from __future__ import annotations

from typing import List, Optional

import streamlit as st

st.set_page_config(
    page_title="CareerPilot AI – Placement Coach",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

from agents.workflow import CareerPilotOrchestrator
from core.config import APP_SUBTITLE, APP_TITLE, get_gemini_api_key, get_gemini_model
from core.memory import init_session_memory, reset_session_memory
from core.models import PracticeAttempt, StudentProfile
from pages import (
    goal_setup,
    hr_interview,
    progress_dashboard,
    study_planner,
    technical_interview,
)
from utils.analytics import compute_progress_metrics
from utils.ui_components import inject_custom_css

PAGES = [
    "Goal Setup",
    "Study Planner",
    "Technical Interview",
    "HR Interview",
    "Progress",
]


def _bootstrap_session() -> None:
    init_session_memory()
    if "cp_orchestrator" not in st.session_state:
        st.session_state["cp_orchestrator"] = CareerPilotOrchestrator()
    if st.session_state.get("cp_active_page") not in PAGES:
        st.session_state["cp_active_page"] = PAGES[0]


def _render_sidebar() -> str:
    with st.sidebar:
        st.subheader(APP_TITLE)
        st.caption(APP_SUBTITLE)

        api_key = get_gemini_api_key(st.session_state.get("cp_api_key_override"))
        model_name = get_gemini_model()

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            key="cp_active_page",
            label_visibility="collapsed",
        )

        st.divider()

        profile: Optional[StudentProfile] = st.session_state.get("cp_profile")
        if profile:
            st.caption(f"**{profile.name}** · {profile.target_role} ({profile.skill_level})")
        else:
            st.caption("No profile saved yet.")

        history: List[PracticeAttempt] = st.session_state.get("cp_history", [])
        metrics = compute_progress_metrics(
            history=history,
            study_plan=st.session_state.get("cp_study_plan"),
        )
        avg_label = f"{metrics['average_score']:.1f}/100" if metrics["average_score"] is not None else "—"
        st.caption(f"Attempts: {metrics['total_attempts']} · Avg Score: {avg_label}")
        st.caption(f"API: {'Connected' if api_key else 'Key Missing'} (`{model_name}`)")

        with st.expander("Gemini API Key", expanded=not bool(api_key)):
            session_key = st.text_input(
                "Temporary Session Key",
                value=st.session_state.get("cp_api_key_override", ""),
                type="password",
                placeholder="Paste GEMINI_API_KEY...",
                key="sidebar_api_key_widget",
            )
            if session_key != st.session_state.get("cp_api_key_override", ""):
                st.session_state["cp_api_key_override"] = session_key.strip()
                st.rerun()

            model_options = [
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash",
                "gemini-2.5-flash",
            ]
            current_model = get_gemini_model()
            if current_model not in model_options:
                model_options.insert(0, current_model)
            selected_model = st.selectbox(
                "Gemini Model",
                options=model_options,
                index=model_options.index(current_model),
                key="sidebar_model_widget",
            )
            if selected_model != current_model:
                st.session_state["cp_model_override"] = selected_model
                st.rerun()

        if st.button("Reset Session", use_container_width=True):
            reset_session_memory()
            st.session_state["cp_orchestrator"] = CareerPilotOrchestrator()
            st.rerun()

    return selected_page


def main() -> None:
    inject_custom_css()
    _bootstrap_session()
    active_page = _render_sidebar()

    if active_page == "Goal Setup":
        goal_setup.render()
    elif active_page == "Study Planner":
        study_planner.render()
    elif active_page == "Technical Interview":
        technical_interview.render()
    elif active_page == "HR Interview":
        hr_interview.render()
    elif active_page == "Progress":
        progress_dashboard.render()


if __name__ == "__main__":
    main()
