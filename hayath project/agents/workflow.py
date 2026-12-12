"""LangGraph multi-agent orchestration for CareerPilot AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.gemini_client import GeminiAgentClient
from agents.prompts import (
    INTERVIEWER_SYSTEM_PROMPT,
    PLANNER_REMEDIATION_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    REFLECTION_SYSTEM_PROMPT,
    REVIEWER_SYSTEM_PROMPT,
    EvaluationLLMOutput,
    QuestionLLMOutput,
    RemediationLLMOutput,
    StudyPlanLLMOutput,
)
from core.config import DIFFICULTY_LEVELS, ValidationError
from core.models import (
    AgentTraceStep,
    EvaluationReport,
    GeneratedQuestion,
    PracticeAttempt,
    RubricScores,
    StudentProfile,
    StudyDayPlan,
    StudyPlan,
    ToolCallLog,
)
from tools.score_calculator import calculate_interview_score


class CareerPilotState(TypedDict, total=False):
    task_type: Literal[
        "study_plan", "generate_question", "evaluate_answer", "progress_reflection"
    ]
    student_profile: Dict[str, Any]
    memory_snapshot: Dict[str, Any]
    request_params: Dict[str, Any]
    api_key: Optional[str]
    model_name: Optional[str]
    # Outputs accumulated across nodes
    study_plan: Optional[Dict[str, Any]]
    generated_question: Optional[Dict[str, Any]]
    evaluation_report: Optional[Dict[str, Any]]
    practice_attempt: Optional[Dict[str, Any]]
    reflection_markdown: Optional[str]
    remediation_topics: List[str]
    tool_calls: List[Dict[str, Any]]
    agent_trace: List[Dict[str, Any]]


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _normalize_difficulty(value: str) -> Literal["Beginner", "Intermediate", "Advanced"]:
    cleaned = (value or "").strip().title()
    if cleaned in DIFFICULTY_LEVELS:
        return cleaned  # type: ignore[return-value]
    return "Intermediate"


class CareerPilotOrchestrator:
    """Coordinates Planner, Interviewer, and Reviewer agents via a LangGraph StateGraph."""

    def __init__(self, injected_client: Optional[Any] = None) -> None:
        self._injected_client = injected_client
        self._checkpointer = MemorySaver()
        self._graph = self._build_graph()

    def _get_llm_client(self, state: CareerPilotState) -> GeminiAgentClient:
        return GeminiAgentClient(
            api_key=state.get("api_key"),
            model_name=state.get("model_name"),
            client=self._injected_client,
        )

    def _coordinator_node(self, state: CareerPilotState) -> Dict[str, Any]:
        task = state["task_type"]
        memory = state.get("memory_snapshot") or {}
        attempts = memory.get("total_attempts", 0)
        weak = memory.get("weak_topics", [])
        summary = (
            f"Routing '{task}' with session memory ({attempts} past attempts, "
            f"weak topics: {', '.join(weak) if weak else 'none yet'})."
        )
        return {
            "tool_calls": [],
            "remediation_topics": [],
            "agent_trace": [
                AgentTraceStep(
                    agent="LangGraph Coordinator",
                    action=f"Route -> {task}",
                    summary=summary,
                ).model_dump()
            ],
        }

    def _route_from_coordinator(self, state: CareerPilotState) -> str:
        task = state.get("task_type")
        if task == "study_plan":
            return "planner_node"
        if task == "generate_question":
            return "interviewer_node"
        if task == "evaluate_answer":
            return "reviewer_node"
        if task == "progress_reflection":
            return "reflection_node"
        raise ValidationError(f"Unsupported agent task type: {task}")

    def _planner_node(self, state: CareerPilotState) -> Dict[str, Any]:
        profile = StudentProfile.model_validate(state["student_profile"])
        memory = state.get("memory_snapshot") or {}
        weak_topics = memory.get("weak_topics", [])
        client = self._get_llm_client(state)

        user_prompt = (
            "Create a personalized placement preparation study plan for this student:\n"
            f"- Name: {profile.name}\n"
            f"- Target Job Role: {profile.target_role}\n"
            f"- Current Skill Level: {profile.skill_level}\n"
            f"- Skills to Improve: {', '.join(profile.skills_to_improve)}\n"
            f"- Daily Available Study Hours: {profile.daily_study_hours}\n"
            f"- Preparation Duration: {profile.prep_days} days\n"
            f"- Weak Topics from Practice Memory: {', '.join(weak_topics) if weak_topics else 'None yet'}\n\n"
            "Call `calculate_study_allocation` first, and optionally `lookup_interview_questions`, "
            "then generate the structured daily study plan."
        )

        llm_plan, tool_logs = client.run_agent(
            agent_name="Planner Agent",
            system_instruction=PLANNER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            allowed_tools=["calculate_study_allocation", "lookup_interview_questions"],
            response_schema=StudyPlanLLMOutput,
            require_first_tool_call=True,
            temperature=0.35,
        )

        days = [
            StudyDayPlan(
                day_number=idx,
                day_label=item.day_label,
                topic=item.topic,
                learning_objectives=item.learning_objectives,
                suggested_exercises=item.suggested_exercises,
                practice_tasks=item.practice_tasks,
                estimated_hours=round(float(item.estimated_hours), 1),
                status="Not Started",
            )
            for idx, item in enumerate(llm_plan.days, start=1)
        ]

        plan = StudyPlan(
            plan_title=llm_plan.plan_title,
            overview=llm_plan.overview,
            focus_strategy=llm_plan.focus_strategy,
            total_days=profile.prep_days,
            total_hours=round(profile.daily_study_hours * profile.prep_days, 1),
            days=days,
            generated_at=_utc_now_str(),
        )

        trace = list(state.get("agent_trace") or [])
        trace.append(
            AgentTraceStep(
                agent="Planner Agent",
                action="Generate Personalized Study Plan",
                summary=(
                    f"Built {len(days)} study modules covering {plan.total_days} days "
                    f"({plan.total_hours}h total) using {len(tool_logs)} tool call(s)."
                ),
            ).model_dump()
        )

        return {
            "study_plan": plan.model_dump(),
            "tool_calls": [log.model_dump() for log in tool_logs],
            "agent_trace": trace,
        }

    def _interviewer_node(self, state: CareerPilotState) -> Dict[str, Any]:
        profile = StudentProfile.model_validate(state["student_profile"])
        memory = state.get("memory_snapshot") or {}
        params = state.get("request_params") or {}

        mode: Literal["Technical", "HR"] = (
            "HR" if params.get("mode") == "HR" else "Technical"
        )
        topic = str(params.get("topic") or ("General HR & Career Goals" if mode == "HR" else "Python"))
        difficulty = _normalize_difficulty(str(params.get("difficulty") or profile.skill_level))
        prioritize_weak = bool(params.get("prioritize_weak", True))

        asked_questions: List[str] = memory.get("asked_questions", [])
        weak_topics: List[str] = memory.get("weak_topics", [])
        recent_scores: List[float] = memory.get("recent_scores", [])
        missing_concepts: List[str] = memory.get("frequent_missing_concepts", [])

        client = self._get_llm_client(state)
        user_prompt = (
            f"Generate ONE placement interview question with these constraints:\n"
            f"- Interview Mode: {mode}\n"
            f"- Requested Topic / Focus Area: {topic}\n"
            f"- Difficulty: {difficulty}\n"
            f"- Student Name: {profile.name}\n"
            f"- Target Job Role: {profile.target_role}\n"
            f"- Student Skill Level: {profile.skill_level}\n"
            f"- Prioritize Weak Areas: {prioritize_weak}\n"
            f"- Weak Topics from Memory: {', '.join(weak_topics) if weak_topics else 'None yet'}\n"
            f"- Recent Missing Concepts: {', '.join(missing_concepts) if missing_concepts else 'None yet'}\n"
            f"- Recent Scores: {recent_scores if recent_scores else 'No attempts yet'}\n"
            f"- Previously Asked Questions (DO NOT REPEAT): {json.dumps(asked_questions[-12:])}\n\n"
            f"First call `lookup_interview_questions` with category='{mode}', topic='{topic}', "
            f"difficulty='{difficulty}', target_role='{profile.target_role}', and exclude_questions."
        )

        llm_q, tool_logs = client.run_agent(
            agent_name="Interviewer Agent",
            system_instruction=INTERVIEWER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            allowed_tools=["lookup_interview_questions"],
            response_schema=QuestionLLMOutput,
            require_first_tool_call=True,
            temperature=0.45,
        )

        question = GeneratedQuestion(
            question_id=llm_q.question_id or f"Q-{uuid4().hex[:6].upper()}",
            mode=mode,
            topic=topic if mode == "HR" else (llm_q.topic or topic),
            difficulty=_normalize_difficulty(llm_q.difficulty or difficulty),
            question_text=llm_q.question_text.strip(),
            key_concepts=llm_q.key_concepts,
            hint=llm_q.hint.strip(),
            source_reference=llm_q.source_reference.strip(),
            agent_rationale=llm_q.agent_rationale.strip(),
        )

        trace = list(state.get("agent_trace") or [])
        trace.append(
            AgentTraceStep(
                agent="Interviewer Agent",
                action=f"Select & Craft {mode} Question",
                summary=(
                    f"Prepared {question.difficulty} {question.topic} question "
                    f"(Ref: {question.source_reference or 'CSV-grounded'}) via {len(tool_logs)} tool call(s)."
                ),
            ).model_dump()
        )

        return {
            "generated_question": question.model_dump(),
            "tool_calls": [log.model_dump() for log in tool_logs],
            "agent_trace": trace,
        }

    def _reviewer_node(self, state: CareerPilotState) -> Dict[str, Any]:
        profile = StudentProfile.model_validate(state["student_profile"])
        memory = state.get("memory_snapshot") or {}
        params = state.get("request_params") or {}

        question = GeneratedQuestion.model_validate(params["question"])
        student_answer = str(params["student_answer"]).strip()
        recent_attempts = memory.get("recent_attempts", [])

        client = self._get_llm_client(state)
        user_prompt = (
            f"Evaluate the student's {question.mode} interview answer.\n"
            f"- Student Name: {profile.name}\n"
            f"- Target Job Role: {profile.target_role}\n"
            f"- Skill Level: {profile.skill_level}\n"
            f"- Topic: {question.topic}\n"
            f"- Difficulty: {question.difficulty}\n"
            f"- Question: {question.question_text}\n"
            f"- Expected Key Concepts: {', '.join(question.key_concepts)}\n"
            f"- Student's Written Answer:\n\"\"\"\n{student_answer}\n\"\"\"\n"
            f"- Recent Mistakes/Memory Context: {json.dumps(recent_attempts[-3:])}\n\n"
            f"Evaluate using the 4 rubric criteria (technical_correctness 40%, understanding 25%, "
            f"completeness 20%, clarity 15%). You MUST call `calculate_interview_score` with "
            f"interview_type='{question.mode}' so Python computes the exact weighted total score."
        )

        llm_eval, tool_logs = client.run_agent(
            agent_name="Reviewer Agent",
            system_instruction=REVIEWER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            allowed_tools=["calculate_interview_score"],
            response_schema=EvaluationLLMOutput,
            require_first_tool_call=True,
            temperature=0.2,
        )

        # Always compute/verify deterministic weighted breakdown from Python tool logic.
        calc_result: Optional[Dict[str, Any]] = None
        for log in reversed(tool_logs):
            if log.tool_name == "calculate_interview_score" and log.status == "success":
                calc_result = log.result
                break

        if calc_result is None:
            calc_result = calculate_interview_score(
                technical_correctness=llm_eval.technical_correctness,
                understanding=llm_eval.understanding,
                completeness=llm_eval.completeness,
                clarity=llm_eval.clarity,
                interview_type=question.mode,
            )
            tool_logs.append(
                ToolCallLog(
                    agent="Reviewer Agent",
                    tool_name="calculate_interview_score",
                    arguments={
                        "technical_correctness": llm_eval.technical_correctness,
                        "understanding": llm_eval.understanding,
                        "completeness": llm_eval.completeness,
                        "clarity": llm_eval.clarity,
                        "interview_type": question.mode,
                    },
                    result=calc_result,
                    status="success",
                    timestamp=datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                )
            )

        raw = calc_result["raw_scores"]
        rubric = RubricScores(
            technical_correctness=raw["technical_correctness"],
            understanding=raw["understanding"],
            completeness=raw["completeness"],
            clarity=raw["clarity"],
        )

        report = EvaluationReport(
            rubric_scores=rubric,
            weighted_breakdown=calc_result["weighted_breakdown"],
            total_score=calc_result["total_score"],
            performance_band=calc_result["performance_band"],
            formula_summary=calc_result["formula_summary"],
            strengths=llm_eval.strengths,
            weaknesses=llm_eval.weaknesses,
            missing_concepts=llm_eval.missing_concepts,
            suggestions=llm_eval.suggestions,
            improved_sample_answer=llm_eval.improved_sample_answer,
            hr_communication_note=llm_eval.hr_communication_note,
            hr_relevance_note=llm_eval.hr_relevance_note,
            hr_completeness_note=llm_eval.hr_completeness_note,
        )

        attempt = PracticeAttempt(
            attempt_id=f"ATT-{uuid4().hex[:8].upper()}",
            timestamp=_utc_now_str(),
            mode=question.mode,
            topic=question.topic,
            difficulty=question.difficulty,
            question_text=question.question_text,
            student_answer=student_answer,
            evaluation=report,
            tool_calls=tool_logs,
        )

        trace = list(state.get("agent_trace") or [])
        trace.append(
            AgentTraceStep(
                agent="Reviewer Agent",
                action="Evaluate Answer & Compute Rubric Score",
                summary=(
                    f"Scored {report.total_score:.1f}/100 ({report.performance_band}) via "
                    f"`calculate_interview_score`; found {len(report.missing_concepts)} missing concept(s)."
                ),
            ).model_dump()
        )

        return {
            "evaluation_report": report.model_dump(),
            "practice_attempt": attempt.model_dump(),
            "tool_calls": [log.model_dump() for log in tool_logs],
            "agent_trace": trace,
        }

    def _should_remediate(self, state: CareerPilotState) -> str:
        report = state.get("evaluation_report") or {}
        score = float(report.get("total_score", 100.0))
        missing = report.get("missing_concepts") or []
        if score < 75.0 or len(missing) > 0:
            return "planner_remediation_node"
        return END

    def _planner_remediation_node(self, state: CareerPilotState) -> Dict[str, Any]:
        """Cooperating handoff: Planner Agent updates focus topics from Reviewer's critique."""
        profile = StudentProfile.model_validate(state["student_profile"])
        report_dict = state["evaluation_report"] or {}
        attempt_dict = state["practice_attempt"] or {}
        topic = attempt_dict.get("topic", "Core Concepts")
        score = report_dict.get("total_score", 0)
        missing = report_dict.get("missing_concepts", [])
        weaknesses = report_dict.get("weaknesses", [])

        client = self._get_llm_client(state)
        user_prompt = (
            f"Reviewer Agent flagged gaps after a {topic} interview practice attempt:\n"
            f"- Student: {profile.name} ({profile.target_role}, {profile.skill_level})\n"
            f"- Score: {score}/100\n"
            f"- Weaknesses: {weaknesses}\n"
            f"- Missing Concepts: {missing}\n"
            f"Suggest 1-3 focus topics to queue in memory and one concise next-step remediation note."
        )

        remediation, _ = client.run_agent(
            agent_name="Planner Agent (Remediation)",
            system_instruction=PLANNER_REMEDIATION_PROMPT,
            user_prompt=user_prompt,
            allowed_tools=[],
            response_schema=RemediationLLMOutput,
            temperature=0.25,
        )

        report_dict["remediation_note"] = remediation.remediation_note
        attempt_dict["evaluation"] = report_dict

        remediation_topics = remediation.recommended_focus_topics or (
            [topic] if float(score) < 70.0 else []
        )

        trace = list(state.get("agent_trace") or [])
        trace.append(
            AgentTraceStep(
                agent="Planner Agent",
                action="Reviewer -> Planner Adaptive Handoff",
                summary=(
                    f"Queued focus topic(s): {', '.join(remediation_topics) if remediation_topics else topic} "
                    f"based on Reviewer's gap analysis."
                ),
            ).model_dump()
        )

        return {
            "evaluation_report": report_dict,
            "practice_attempt": attempt_dict,
            "remediation_topics": remediation_topics,
            "agent_trace": trace,
        }

    def _reflection_node(self, state: CareerPilotState) -> Dict[str, Any]:
        memory = state.get("memory_snapshot") or {}
        params = state.get("request_params") or {}
        metrics = params.get("metrics") or {}

        client = self._get_llm_client(state)
        user_prompt = (
            "Generate a progress coaching summary strictly from this student's real session data:\n"
            f"Metrics: {json.dumps(metrics)}\n"
            f"Memory Summary: {json.dumps(memory)}\n"
        )
        reflection_text, tool_logs = client.run_agent(
            agent_name="Reviewer Agent (Reflection)",
            system_instruction=REFLECTION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            allowed_tools=[],
            response_schema=None,
            temperature=0.3,
        )

        trace = list(state.get("agent_trace") or [])
        trace.append(
            AgentTraceStep(
                agent="Reviewer Agent",
                action="Synthesize Progress Reflection",
                summary="Analyzed real session attempts, topic averages, and study progress.",
            ).model_dump()
        )

        return {
            "reflection_markdown": str(reflection_text),
            "tool_calls": [log.model_dump() for log in tool_logs],
            "agent_trace": trace,
        }

    def _build_graph(self):
        graph = StateGraph(CareerPilotState)
        graph.add_node("coordinator_node", self._coordinator_node)
        graph.add_node("planner_node", self._planner_node)
        graph.add_node("interviewer_node", self._interviewer_node)
        graph.add_node("reviewer_node", self._reviewer_node)
        graph.add_node("planner_remediation_node", self._planner_remediation_node)
        graph.add_node("reflection_node", self._reflection_node)

        graph.add_edge(START, "coordinator_node")
        graph.add_conditional_edges(
            "coordinator_node",
            self._route_from_coordinator,
            {
                "planner_node": "planner_node",
                "interviewer_node": "interviewer_node",
                "reviewer_node": "reviewer_node",
                "reflection_node": "reflection_node",
            },
        )
        graph.add_edge("planner_node", END)
        graph.add_edge("interviewer_node", END)
        graph.add_conditional_edges(
            "reviewer_node",
            self._should_remediate,
            {
                "planner_remediation_node": "planner_remediation_node",
                END: END,
            },
        )
        graph.add_edge("planner_remediation_node", END)
        graph.add_edge("reflection_node", END)

        return graph.compile(checkpointer=self._checkpointer)

    def _invoke(
        self,
        thread_id: str,
        initial_state: CareerPilotState,
    ) -> CareerPilotState:
        config = {"configurable": {"thread_id": thread_id}}
        return self._graph.invoke(initial_state, config=config)

    def generate_study_plan(
        self,
        thread_id: str,
        profile: StudentProfile,
        memory_snapshot: Dict[str, Any],
        api_key: Optional[str] = None,
    ) -> tuple[StudyPlan, List[ToolCallLog], List[AgentTraceStep]]:
        final_state = self._invoke(
            thread_id=thread_id,
            initial_state={
                "task_type": "study_plan",
                "student_profile": profile.model_dump(),
                "memory_snapshot": memory_snapshot,
                "request_params": {},
                "api_key": api_key,
            },
        )
        plan = StudyPlan.model_validate(final_state["study_plan"])
        tools = [ToolCallLog.model_validate(t) for t in final_state.get("tool_calls", [])]
        trace = [AgentTraceStep.model_validate(s) for s in final_state.get("agent_trace", [])]
        return plan, tools, trace

    def generate_question(
        self,
        thread_id: str,
        profile: StudentProfile,
        memory_snapshot: Dict[str, Any],
        mode: Literal["Technical", "HR"],
        topic: str,
        difficulty: str,
        prioritize_weak: bool = True,
        api_key: Optional[str] = None,
    ) -> tuple[GeneratedQuestion, List[ToolCallLog], List[AgentTraceStep]]:
        final_state = self._invoke(
            thread_id=thread_id,
            initial_state={
                "task_type": "generate_question",
                "student_profile": profile.model_dump(),
                "memory_snapshot": memory_snapshot,
                "request_params": {
                    "mode": mode,
                    "topic": topic,
                    "difficulty": difficulty,
                    "prioritize_weak": prioritize_weak,
                },
                "api_key": api_key,
            },
        )
        question = GeneratedQuestion.model_validate(final_state["generated_question"])
        tools = [ToolCallLog.model_validate(t) for t in final_state.get("tool_calls", [])]
        trace = [AgentTraceStep.model_validate(s) for s in final_state.get("agent_trace", [])]
        return question, tools, trace

    def evaluate_answer(
        self,
        thread_id: str,
        profile: StudentProfile,
        memory_snapshot: Dict[str, Any],
        question: GeneratedQuestion,
        student_answer: str,
        api_key: Optional[str] = None,
    ) -> tuple[PracticeAttempt, List[str], List[AgentTraceStep]]:
        final_state = self._invoke(
            thread_id=thread_id,
            initial_state={
                "task_type": "evaluate_answer",
                "student_profile": profile.model_dump(),
                "memory_snapshot": memory_snapshot,
                "request_params": {
                    "question": question.model_dump(),
                    "student_answer": student_answer,
                },
                "api_key": api_key,
            },
        )
        attempt = PracticeAttempt.model_validate(final_state["practice_attempt"])
        remediation = list(final_state.get("remediation_topics") or [])
        trace = [AgentTraceStep.model_validate(s) for s in final_state.get("agent_trace", [])]
        return attempt, remediation, trace

    def generate_reflection(
        self,
        thread_id: str,
        profile: Optional[StudentProfile],
        memory_snapshot: Dict[str, Any],
        metrics: Dict[str, Any],
        api_key: Optional[str] = None,
    ) -> tuple[str, List[AgentTraceStep]]:
        safe_profile = (
            profile.model_dump()
            if profile
            else {
                "name": "Student",
                "target_role": "Software Developer",
                "skill_level": "Intermediate",
                "skills_to_improve": ["Python", "DSA"],
                "daily_study_hours": 2.0,
                "prep_days": 14,
            }
        )
        final_state = self._invoke(
            thread_id=thread_id,
            initial_state={
                "task_type": "progress_reflection",
                "student_profile": safe_profile,
                "memory_snapshot": memory_snapshot,
                "request_params": {"metrics": metrics},
                "api_key": api_key,
            },
        )
        reflection = str(final_state.get("reflection_markdown") or "")
        trace = [AgentTraceStep.model_validate(s) for s in final_state.get("agent_trace", [])]
        return reflection, trace
