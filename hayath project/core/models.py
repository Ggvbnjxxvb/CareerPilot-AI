"""Pydantic data models shared across UI, memory, tools, and LangGraph agents."""

from __future__ import annotations

from typing import Any, Dict, List, Literal
from pydantic import BaseModel, Field


class StudentProfile(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    target_role: str
    skill_level: Literal["Beginner", "Intermediate", "Advanced"]
    skills_to_improve: List[str] = Field(..., min_length=1)
    daily_study_hours: float = Field(..., ge=0.5, le=12.0)
    prep_days: int = Field(..., ge=3, le=180)


class StudyDayPlan(BaseModel):
    day_number: int = Field(..., ge=1)
    day_label: str
    topic: str
    learning_objectives: List[str] = Field(default_factory=list)
    suggested_exercises: List[str] = Field(default_factory=list)
    practice_tasks: List[str] = Field(default_factory=list)
    estimated_hours: float = Field(..., ge=0.1)
    status: Literal["Not Started", "In Progress", "Completed"] = "Not Started"


class StudyPlan(BaseModel):
    plan_title: str
    overview: str
    focus_strategy: str
    total_days: int
    total_hours: float
    days: List[StudyDayPlan] = Field(default_factory=list)
    generated_at: str


class GeneratedQuestion(BaseModel):
    question_id: str
    mode: Literal["Technical", "HR"]
    topic: str
    difficulty: Literal["Beginner", "Intermediate", "Advanced"]
    question_text: str
    key_concepts: List[str] = Field(default_factory=list)
    hint: str = ""
    source_reference: str = ""
    agent_rationale: str = ""


class RubricScores(BaseModel):
    technical_correctness: float = Field(..., ge=0.0, le=100.0)
    understanding: float = Field(..., ge=0.0, le=100.0)
    completeness: float = Field(..., ge=0.0, le=100.0)
    clarity: float = Field(..., ge=0.0, le=100.0)


class EvaluationReport(BaseModel):
    rubric_scores: RubricScores
    weighted_breakdown: Dict[str, float]
    total_score: float = Field(..., ge=0.0, le=100.0)
    performance_band: str
    formula_summary: str
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    missing_concepts: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)
    improved_sample_answer: str
    hr_communication_note: str = ""
    hr_relevance_note: str = ""
    hr_completeness_note: str = ""
    remediation_note: str = ""


class ToolCallLog(BaseModel):
    agent: str
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result: Dict[str, Any] = Field(default_factory=dict)
    status: Literal["success", "error"] = "success"
    timestamp: str


class AgentTraceStep(BaseModel):
    agent: str
    action: str
    summary: str


class PracticeAttempt(BaseModel):
    attempt_id: str
    timestamp: str
    mode: Literal["Technical", "HR"]
    topic: str
    difficulty: str
    question_text: str
    student_answer: str
    evaluation: EvaluationReport
    tool_calls: List[ToolCallLog] = Field(default_factory=list)
