"""Integration tests for LangGraph workflow, real Python tool calls, error handling, and Streamlit UI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest
from streamlit.testing.v1 import AppTest

from agents.gemini_client import GeminiAgentClient
from agents.workflow import CareerPilotOrchestrator
from core.config import GeminiAPIError, MissingAPIKeyError
from core.models import StudentProfile

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


class _FakeFunctionCall:
    def __init__(self, name: str, args: dict[str, Any]) -> None:
        self.name = name
        self.args = args


class _FakeResponse:
    def __init__(self, text: str = "", function_calls: List[_FakeFunctionCall] | None = None) -> None:
        self.text = text
        self.function_calls = function_calls or []
        self.candidates = []


class _SequencedFakeModels:
    def __init__(self, responses: List[_FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: List[dict[str, Any]] = []

    def generate_content(self, model: str, contents: Any, config: Any) -> _FakeResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._responses:
            raise AssertionError("Unexpected extra Gemini generate_content call in test.")
        return self._responses.pop(0)


class _FakeGenAIClient:
    def __init__(self, responses: List[_FakeResponse]) -> None:
        self.models = _SequencedFakeModels(responses)


def _sample_profile() -> StudentProfile:
    return StudentProfile(
        name="Neha Verma",
        target_role="Data Analyst",
        skill_level="Intermediate",
        skills_to_improve=["SQL", "Python", "Data Analysis"],
        daily_study_hours=2.0,
        prep_days=5,
    )


def test_missing_api_key_raises_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    # Also ensure streamlit secrets fallback doesn't accidentally supply a key in test
    import core.config as cfg

    monkeypatch.setattr(cfg, "get_gemini_api_key", lambda session_override=None: None)
    with pytest.raises(MissingAPIKeyError):
        GeminiAgentClient()


def test_network_error_wrapped_cleanly() -> None:
    class _FailingModels:
        def generate_content(self, **kwargs: Any) -> Any:
            raise TimeoutError("Connection timed out while contacting Gemini")

    fake_client = SimpleNamespace(models=_FailingModels())
    client = GeminiAgentClient(api_key="test-valid-key-12345", client=fake_client)
    with pytest.raises(GeminiAPIError, match="Network error"):
        client.run_agent(
            agent_name="Planner Agent",
            system_instruction="sys",
            user_prompt="usr",
            allowed_tools=[],
        )


def test_gemini_model_404_falls_back_automatically() -> None:
    from google.genai import errors as genai_errors

    class _FallbackModels:
        def __init__(self) -> None:
            self.attempted_models: List[str] = []

        def generate_content(self, model: str, contents: Any, config: Any) -> _FakeResponse:
            self.attempted_models.append(model)
            if model == "gemini-2.5-flash":
                raise genai_errors.APIError(
                    404,
                    {
                        "error": {
                            "code": 404,
                            "message": "This model models/gemini-2.5-flash is no longer available.",
                            "status": "NOT_FOUND",
                        }
                    },
                    None,
                )
            return _FakeResponse(text="Recovered using fallback model.")

        def list(self) -> List[Any]:
            return []

    models_stub = _FallbackModels()
    fake_client = SimpleNamespace(models=models_stub)
    client = GeminiAgentClient(
        api_key="test-valid-key-12345",
        model_name="gemini-2.5-flash",
        client=fake_client,
    )
    out, _ = client.run_agent(
        agent_name="Planner Agent",
        system_instruction="sys",
        user_prompt="usr",
        allowed_tools=[],
    )
    assert out == "Recovered using fallback model."
    assert models_stub.attempted_models == ["gemini-2.5-flash", "gemini-3.5-flash-lite"]
    assert client.model_name == "gemini-3.5-flash-lite"


def test_langgraph_study_plan_invokes_python_tool() -> None:
    fake_plan_json = json.dumps(
        {
            "plan_title": "5-Day Data Analyst Sprint",
            "overview": "Focused SQL and Python preparation.",
            "focus_strategy": "Prioritize SQL joins and Pandas data cleaning.",
            "days": [
                {
                    "day_number": 1,
                    "day_label": "Day 1",
                    "topic": "SQL Joins & Filtering",
                    "learning_objectives": ["Master WHERE vs HAVING", "Practice LEFT JOIN"],
                    "suggested_exercises": ["Write 5 aggregation queries"],
                    "practice_tasks": ["Answer SQL-01 and SQL-02"],
                    "estimated_hours": 2.0,
                }
            ],
        }
    )
    fake_client = _FakeGenAIClient(
        [
            _FakeResponse(
                function_calls=[
                    _FakeFunctionCall(
                        "calculate_study_allocation",
                        {
                            "skills_to_improve": ["SQL", "Python", "Data Analysis"],
                            "daily_hours": 2.0,
                            "prep_days": 5,
                            "weak_topics_from_history": [],
                        },
                    )
                ]
            ),
            _FakeResponse(text=fake_plan_json),
        ]
    )
    orchestrator = CareerPilotOrchestrator(injected_client=fake_client)
    plan, tool_calls, trace = orchestrator.generate_study_plan(
        thread_id="test-thread-1",
        profile=_sample_profile(),
        memory_snapshot={"weak_topics": []},
        api_key="fake-key-123456",
    )

    assert plan.plan_title == "5-Day Data Analyst Sprint"
    assert len(plan.days) == 1
    assert len(tool_calls) == 1
    assert tool_calls[0].tool_name == "calculate_study_allocation"
    assert tool_calls[0].status == "success"
    assert tool_calls[0].result["total_study_hours"] == 10.0
    assert any(step.agent == "Planner Agent" for step in trace)


def test_langgraph_interviewer_calls_csv_lookup_and_reviewer_hands_off() -> None:
    fake_question_json = json.dumps(
        {
            "question_id": "SQL-01",
            "topic": "SQL",
            "difficulty": "Beginner",
            "question_text": "Explain the difference between WHERE and HAVING in SQL.",
            "key_concepts": ["row filtering", "group filtering", "GROUP BY"],
            "hint": "Think about SQL execution order before and after GROUP BY.",
            "source_reference": "CSV ID SQL-01",
            "agent_rationale": "Matches Data Analyst SQL goals.",
        }
    )
    fake_eval_json = json.dumps(
        {
            "technical_correctness": 60,
            "understanding": 65,
            "completeness": 50,
            "clarity": 75,
            "strengths": ["Correctly noted WHERE filters rows."],
            "weaknesses": ["Did not clearly explain HAVING with GROUP BY."],
            "missing_concepts": ["GROUP BY aggregation filtering", "execution order"],
            "suggestions": ["Include a concrete SQL example using GROUP BY and HAVING."],
            "improved_sample_answer": "WHERE filters individual rows before grouping; HAVING filters groups after GROUP BY.",
            "hr_communication_note": "",
            "hr_relevance_note": "",
            "hr_completeness_note": "",
        }
    )
    fake_remediation_json = json.dumps(
        {
            "recommended_focus_topics": ["SQL Aggregation & HAVING"],
            "remediation_note": "Practice 3 queries combining WHERE, GROUP BY, and HAVING.",
        }
    )

    fake_client = _FakeGenAIClient(
        [
            # Turn 1: Interviewer calls lookup_interview_questions
            _FakeResponse(
                function_calls=[
                    _FakeFunctionCall(
                        "lookup_interview_questions",
                        {
                            "topic": "SQL",
                            "difficulty": "Beginner",
                            "category": "Technical",
                            "target_role": "Data Analyst",
                            "max_results": 2,
                        },
                    )
                ]
            ),
            # Turn 2: Interviewer returns structured question
            _FakeResponse(text=fake_question_json),
            # Turn 3: Reviewer calls calculate_interview_score
            _FakeResponse(
                function_calls=[
                    _FakeFunctionCall(
                        "calculate_interview_score",
                        {
                            "technical_correctness": 60,
                            "understanding": 65,
                            "completeness": 50,
                            "clarity": 75,
                            "interview_type": "Technical",
                        },
                    )
                ]
            ),
            # Turn 4: Reviewer returns structured evaluation
            _FakeResponse(text=fake_eval_json),
            # Turn 5: Planner remediation handoff node
            _FakeResponse(text=fake_remediation_json),
        ]
    )

    orchestrator = CareerPilotOrchestrator(injected_client=fake_client)
    q_obj, q_tools, q_trace = orchestrator.generate_question(
        thread_id="test-thread-2",
        profile=_sample_profile(),
        memory_snapshot={"asked_questions": [], "weak_topics": []},
        mode="Technical",
        topic="SQL",
        difficulty="Beginner",
        api_key="fake-key-123456",
    )
    assert q_obj.topic == "SQL"
    assert q_tools[0].tool_name == "lookup_interview_questions"
    assert q_tools[0].result["found_count"] >= 1
    assert any(step.agent == "Interviewer Agent" for step in q_trace)

    attempt, remediation_topics, eval_trace = orchestrator.evaluate_answer(
        thread_id="test-thread-2",
        profile=_sample_profile(),
        memory_snapshot={"recent_attempts": []},
        question=q_obj,
        student_answer="WHERE filters rows in SQL.",
        api_key="fake-key-123456",
    )
    # 0.40*60 + 0.25*65 + 0.20*50 + 0.15*75 = 24 + 16.25 + 10 + 11.25 = 61.5
    assert attempt.evaluation.total_score == 61.5
    assert attempt.tool_calls[0].tool_name == "calculate_interview_score"
    assert "SQL Aggregation & HAVING" in remediation_topics
    assert "Practice 3 queries" in attempt.evaluation.remediation_note
    assert any(step.action == "Reviewer -> Planner Adaptive Handoff" for step in eval_trace)


def test_streamlit_app_startup_and_goal_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception

    # Submitting blank name should trigger validation error cleanly
    save_btn = next(b for b in at.button if "Save Student Goals" in b.label)
    save_btn.click().run()
    assert not at.exception
    assert len(at.error) >= 1

    # Enter valid student name and submit Goal Setup form
    name_input = next(t for t in at.text_input if "Student Name" in t.label)
    name_input.set_value("Rohan Patel")
    save_btn = next(b for b in at.button if "Save Student Goals" in b.label)
    save_btn.click().run()
    assert not at.exception
    assert at.session_state["cp_profile"] is not None
    assert at.session_state["cp_profile"].name == "Rohan Patel"

    # Navigate across all pages and confirm zero runtime exceptions even without API key
    for page_name in [
        "Study Planner",
        "Technical Interview",
        "HR Interview",
        "Progress",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception
        assert len(at.error) == 0

    # Verify all 4 checklist items render cleanly on Progress page
    markdown_text = "\n".join(m.value for m in at.markdown)
    for item in ("1. Goal Setup", "2. Study Plan", "3. Technical Q&A", "4. HR Interview"):
        assert item in markdown_text


def test_streamlit_full_end_to_end_session_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-demo-key-123456")

    plan_json = json.dumps(
        {
            "plan_title": "Rohan's Python Roadmap",
            "overview": "Structured prep for Python Developer interviews.",
            "focus_strategy": "Core Python -> SQL -> DSA.",
            "days": [
                {
                    "day_number": 1,
                    "day_label": "Day 1",
                    "topic": "Python Data Structures",
                    "learning_objectives": ["Lists vs Tuples", "Dict Hashing"],
                    "suggested_exercises": ["Implement LRU dict"],
                    "practice_tasks": ["Solve PY-01"],
                    "estimated_hours": 2.0,
                },
                {
                    "day_number": 2,
                    "day_label": "Day 2",
                    "topic": "SQL Aggregations",
                    "learning_objectives": ["WHERE vs HAVING"],
                    "suggested_exercises": ["Write GROUP BY queries"],
                    "practice_tasks": ["Solve SQL-01"],
                    "estimated_hours": 2.0,
                },
            ],
        }
    )
    tech_q_json = json.dumps(
        {
            "question_id": "PY-01",
            "topic": "Python",
            "difficulty": "Intermediate",
            "question_text": "What is the difference between a list and a tuple in Python?",
            "key_concepts": ["mutability", "hashability", "memory"],
            "hint": "Think about mutability and dictionary keys.",
            "source_reference": "PY-01",
            "agent_rationale": "Foundational Python interview question.",
        }
    )
    tech_eval_json = json.dumps(
        {
            "technical_correctness": 85,
            "understanding": 80,
            "completeness": 75,
            "clarity": 90,
            "strengths": ["Accurate explanation of mutability."],
            "weaknesses": ["Could mention hashability as dict keys."],
            "missing_concepts": ["hashability"],
            "suggestions": ["Mention tuples can be dictionary keys when elements are immutable."],
            "improved_sample_answer": "Lists are mutable dynamic arrays; tuples are immutable and hashable if their elements are immutable.",
            "hr_communication_note": "",
            "hr_relevance_note": "",
            "hr_completeness_note": "",
        }
    )
    tech_remediation_json = json.dumps(
        {
            "recommended_focus_topics": ["Python Hashing & Immutability"],
            "remediation_note": "Review tuple hashability and set/dict key rules.",
        }
    )
    hr_q_json = json.dumps(
        {
            "question_id": "HR-01",
            "topic": "General HR & Career Goals",
            "difficulty": "Intermediate",
            "question_text": "Tell me about yourself and your interest in a Python Developer role.",
            "key_concepts": ["present-past-future", "projects", "role alignment"],
            "hint": "Use Present-Past-Future structure.",
            "source_reference": "HR-01",
            "agent_rationale": "Core HR opener.",
        }
    )
    hr_eval_json = json.dumps(
        {
            "technical_correctness": 88,
            "understanding": 85,
            "completeness": 82,
            "clarity": 90,
            "strengths": ["Clear structure and relevant project highlight."],
            "weaknesses": ["Could quantify project impact further."],
            "missing_concepts": [],
            "suggestions": ["Add one concrete metric from your Python project."],
            "improved_sample_answer": "I am a final-year CS student specializing in Python backend APIs...",
            "hr_communication_note": "Well-paced and clear delivery.",
            "hr_relevance_note": "Strongly connected academic projects to Python Developer duties.",
            "hr_completeness_note": "Covered background, skills, and role motivation cleanly.",
        }
    )

    fake_client = _FakeGenAIClient(
        [
            # Study Planner tool + JSON
            _FakeResponse(
                function_calls=[
                    _FakeFunctionCall(
                        "calculate_study_allocation",
                        {
                            "skills_to_improve": ["Python", "SQL", "DSA"],
                            "daily_hours": 2.0,
                            "prep_days": 14,
                            "weak_topics_from_history": [],
                        },
                    )
                ]
            ),
            _FakeResponse(text=plan_json),
            # Tech Interview question tool + JSON
            _FakeResponse(
                function_calls=[
                    _FakeFunctionCall(
                        "lookup_interview_questions",
                        {"topic": "Python", "difficulty": "Intermediate", "category": "Technical"},
                    )
                ]
            ),
            _FakeResponse(text=tech_q_json),
            # Tech evaluation tool + JSON + remediation handoff
            _FakeResponse(
                function_calls=[
                    _FakeFunctionCall(
                        "calculate_interview_score",
                        {
                            "technical_correctness": 85,
                            "understanding": 80,
                            "completeness": 75,
                            "clarity": 90,
                            "interview_type": "Technical",
                        },
                    )
                ]
            ),
            _FakeResponse(text=tech_eval_json),
            _FakeResponse(text=tech_remediation_json),
            # HR question tool + JSON
            _FakeResponse(
                function_calls=[
                    _FakeFunctionCall(
                        "lookup_interview_questions",
                        {"topic": "General HR & Career Goals", "difficulty": "Intermediate", "category": "HR"},
                    )
                ]
            ),
            _FakeResponse(text=hr_q_json),
            # HR evaluation tool + JSON (no missing_concepts and score >= 75 -> no remediation call)
            _FakeResponse(
                function_calls=[
                    _FakeFunctionCall(
                        "calculate_interview_score",
                        {
                            "technical_correctness": 88,
                            "understanding": 85,
                            "completeness": 82,
                            "clarity": 90,
                            "interview_type": "HR",
                        },
                    )
                ]
            ),
            _FakeResponse(text=hr_eval_json),
        ]
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    at.session_state["cp_orchestrator"] = CareerPilotOrchestrator(injected_client=fake_client)

    # 1. Save Student Goals
    next(t for t in at.text_input if "Student Name" in t.label).set_value("Rohan Patel")
    next(b for b in at.button if "Save Student Goals" in b.label).click().run()
    assert not at.exception

    # 2. Study Planner -> Generate & mark Day 1 Completed
    at.sidebar.radio[0].set_value("Study Planner").run()
    next(b for b in at.button if "Generate Personalized Study Plan" in b.label).click().run()
    assert not at.exception
    assert at.session_state["cp_study_plan"] is not None
    assert len(at.session_state["cp_study_plan"].days) == 2
    at.selectbox[0].set_value("Completed").run()
    assert at.session_state["cp_study_plan"].days[0].status == "Completed"

    # 3. Technical Interview -> Generate Question -> Empty Answer Guard -> Submit Valid Answer
    at.sidebar.radio[0].set_value("Technical Interview").run()
    next(b for b in at.button if "Generate Technical Question" in b.label).click().run()
    assert not at.exception
    assert at.session_state["cp_current_tech_question"] is not None

    # Empty answer warning check
    next(b for b in at.button if "Submit Answer" in b.label).click().run()
    assert not at.exception
    assert len(at.warning) >= 1

    at.text_area[0].set_value("A list is mutable and uses square brackets whereas a tuple is immutable.").run()
    next(b for b in at.button if "Submit Answer" in b.label).click().run()
    assert not at.exception
    assert len(at.session_state["cp_history"]) == 1
    # 0.4*85 + 0.25*80 + 0.20*75 + 0.15*90 = 34 + 20 + 15 + 13.5 = 82.5
    assert at.session_state["cp_history"][0].evaluation.total_score == 82.5

    # 4. HR Interview -> Generate Question -> Submit Answer
    at.sidebar.radio[0].set_value("HR Interview").run()
    next(b for b in at.button if "Generate HR Question" in b.label).click().run()
    assert not at.exception
    at.text_area[0].set_value(
        "I am a computer science undergrad who built FastAPI and data pipelines in Python, aiming to join as a Python Developer."
    ).run()
    next(b for b in at.button if "Submit HR Answer" in b.label).click().run()
    assert not at.exception
    assert len(at.session_state["cp_history"]) == 2
    # 0.4*88 + 0.25*85 + 0.20*82 + 0.15*90 = 35.2 + 21.25 + 16.4 + 13.5 = 86.35
    assert at.session_state["cp_history"][1].evaluation.total_score == 86.35

    # 5. Progress Dashboard -> Verify real calculated KPIs and filter/review controls
    at.sidebar.radio[0].set_value("Progress").run()
    assert not at.exception
    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map["Questions Attempted"] == "2"
    assert metric_map["Average Score"] == "84.4/100"
    assert metric_map["Study Plan Completion"] == "50.0%"
    # Verify filter radio works cleanly
    filter_radio = next(r for r in at.radio if r.label == "Filter by Interview Type")
    filter_radio.set_value("Technical").run()
    assert not at.exception


def test_coach_facade_helpers_do_not_crash_on_import() -> None:
    import coach

    sample_q = coach.csv_lookup("Python", difficulty="Beginner", category="Technical")
    assert sample_q is not None
    assert coach.calculate_score([80.0, 90.0]) == 85.0
    rubric = coach.compute_weighted_rubric(80, 75, 70, 90)
    assert rubric["total_score"] == 78.25


def test_all_google_genai_response_and_tool_schemas_serialize_cleanly() -> None:
    """Verify every LLM response schema and tool declaration passes google-genai serialization."""
    import google.genai as genai
    from google.genai import _transformers, models, types

    from agents.prompts import (
        EvaluationLLMOutput,
        QuestionLLMOutput,
        RemediationLLMOutput,
        StudyPlanLLMOutput,
    )
    from core.config import (
        DEFAULT_GEMINI_MODEL,
        HR_FOCUS_AREAS,
        TECHNICAL_TOPICS,
    )
    from tools.question_bank import lookup_interview_questions
    from tools.registry import get_gemini_tool_declarations

    client = genai.Client(api_key="dummy-key-123456")
    user_msg = [types.Content(role="user", parts=[types.Part.from_text(text="test")])]

    for schema in (
        StudyPlanLLMOutput,
        QuestionLLMOutput,
        EvaluationLLMOutput,
        RemediationLLMOutput,
    ):
        transformed = _transformers.t_schema(client._api_client, schema)
        assert transformed is not None
        cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
        )
        body = models._GenerateContentParameters_to_mldev(
            client._api_client,
            {"model": DEFAULT_GEMINI_MODEL, "contents": user_msg, "config": cfg},
        )
        assert "generationConfig" in body
        assert "responseSchema" in body["generationConfig"]

    for tool_combo in (
        ["calculate_study_allocation", "lookup_interview_questions"],
        ["lookup_interview_questions"],
        ["calculate_interview_score"],
    ):
        tools = get_gemini_tool_declarations(tool_combo)
        cfg = types.GenerateContentConfig(
            tools=tools,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY
                )
            ),
        )
        body = models._GenerateContentParameters_to_mldev(
            client._api_client,
            {"model": DEFAULT_GEMINI_MODEL, "contents": user_msg, "config": cfg},
        )
        assert "tools" in body
        assert "toolConfig" in body

    # Verify all Technical topics and HR focus areas resolve cleanly in CSV lookup
    for topic in TECHNICAL_TOPICS:
        res = lookup_interview_questions(topic=topic, category="Technical", max_results=1)
        assert res["found_count"] >= 1
    for hr_focus in HR_FOCUS_AREAS:
        res = lookup_interview_questions(topic=hr_focus, category="HR", max_results=1)
        assert res["found_count"] >= 1

