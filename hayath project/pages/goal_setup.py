"""Student Goal Setup page."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from core.config import AVAILABLE_SKILLS, SKILL_LEVELS, TARGET_ROLES, ValidationError
from core.models import StudentProfile
from utils.ui_components import render_page_header
from utils.validators import validate_student_profile


def render() -> None:
    render_page_header(
        title="Student Goal Setup",
        subtitle="Set your target role, skills, and study schedule to personalize your preparation.",
    )

    existing: Optional[StudentProfile] = st.session_state.get("cp_profile")

    with st.form("student_goal_form", clear_on_submit=False):
        name = st.text_input(
            "Student Name *",
            value=existing.name if existing else "",
            placeholder="Enter your name",
        )

        c1, c2 = st.columns(2)
        with c1:
            role_idx = (
                TARGET_ROLES.index(existing.target_role)
                if existing and existing.target_role in TARGET_ROLES
                else 0
            )
            target_role = st.selectbox("Target Job Role *", TARGET_ROLES, index=role_idx)
        with c2:
            lvl_idx = (
                SKILL_LEVELS.index(existing.skill_level)
                if existing and existing.skill_level in SKILL_LEVELS
                else 1
            )
            skill_level = st.selectbox("Current Skill Level *", SKILL_LEVELS, index=lvl_idx)

        default_skills = (
            [s for s in existing.skills_to_improve if s in AVAILABLE_SKILLS]
            if existing
            else ["Python", "SQL", "DSA"]
        )
        selected_skills = st.multiselect(
            "Skills to Improve *",
            options=AVAILABLE_SKILLS,
            default=default_skills,
        )

        extra_existing = (
            ", ".join([s for s in existing.skills_to_improve if s not in AVAILABLE_SKILLS])
            if existing
            else ""
        )
        custom_skills_raw = st.text_input(
            "Additional Skills (optional, comma-separated)",
            value=extra_existing,
            placeholder="e.g., FastAPI, Pandas",
        )

        t1, t2 = st.columns(2)
        with t1:
            daily_hours = st.number_input(
                "Daily Available Study Time (hours) *",
                min_value=0.5,
                max_value=12.0,
                value=float(existing.daily_study_hours) if existing else 2.0,
                step=0.5,
            )
        with t2:
            prep_days = st.number_input(
                "Preparation Duration (days) *",
                min_value=3,
                max_value=180,
                value=int(existing.prep_days) if existing else 14,
                step=1,
            )

        submitted = st.form_submit_button("Save Student Goals", type="primary")

    if submitted:
        custom_list = [s.strip() for s in custom_skills_raw.split(",") if s.strip()]
        combined_skills = list(selected_skills) + custom_list
        try:
            validated = validate_student_profile(
                name=name,
                target_role=target_role,
                skill_level=skill_level,
                skills_to_improve=combined_skills,
                daily_study_hours=daily_hours,
                prep_days=int(prep_days),
            )
            st.session_state["cp_profile"] = validated
            st.session_state["cp_progress_reflection"] = None
            st.success("Student goals saved.")
            st.rerun()
        except ValidationError as exc:
            st.error(str(exc))

    profile: Optional[StudentProfile] = st.session_state.get("cp_profile")
    if profile:
        st.subheader("Active Profile")
        with st.container(border=True):
            total_budget = round(profile.daily_study_hours * profile.prep_days, 1)
            st.write(f"**Name:** {profile.name}")
            st.write(f"**Target Role:** {profile.target_role} ({profile.skill_level})")
            st.write(
                f"**Schedule:** {profile.daily_study_hours} hrs/day × {profile.prep_days} days "
                f"({total_budget} total hrs)"
            )
            st.write(f"**Focus Skills:** {', '.join(profile.skills_to_improve)}")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Open Study Planner", use_container_width=True):
                st.session_state["cp_active_page"] = "Study Planner"
                st.rerun()
        with b2:
            if st.button("Start Technical Interview", use_container_width=True):
                st.session_state["cp_active_page"] = "Technical Interview"
                st.rerun()
