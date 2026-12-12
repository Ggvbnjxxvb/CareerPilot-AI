"""Gemini tool declarations and safe allowlisted tool dispatcher."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

from google.genai import types

from core.config import ToolExecutionError
from tools.question_bank import lookup_interview_questions
from tools.score_calculator import calculate_interview_score, calculate_study_allocation

TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "lookup_interview_questions": lookup_interview_questions,
    "calculate_interview_score": calculate_interview_score,
    "calculate_study_allocation": calculate_study_allocation,
}


def get_gemini_tool_declarations(allowed_names: List[str]) -> List[types.Tool]:
    """Build explicit Gemini FunctionDeclarations for the requested safe Python tools."""
    declarations: Dict[str, types.FunctionDeclaration] = {
        "lookup_interview_questions": types.FunctionDeclaration(
            name="lookup_interview_questions",
            description=(
                "Search the curated local CSV interview question bank by topic, difficulty, "
                "category ('Technical' or 'HR'), and target_role, excluding already-asked questions."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Topic name such as Python, SQL, DSA, OOP, Machine Learning, Data Analysis, System Design, or HR focus.",
                    },
                    "difficulty": {
                        "type": "string",
                        "description": "Difficulty level: Beginner, Intermediate, or Advanced.",
                    },
                    "category": {
                        "type": "string",
                        "description": "Question category: Technical or HR.",
                    },
                    "target_role": {
                        "type": "string",
                        "description": "Student target job role.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of matching sample questions to return (1-10).",
                    },
                    "exclude_questions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Previously asked questions to avoid repeating.",
                    },
                },
                "required": ["topic", "category"],
            },
        ),
        "calculate_interview_score": types.FunctionDeclaration(
            name="calculate_interview_score",
            description=(
                "Compute the deterministic weighted total interview score out of 100 using "
                "rubric weights: technical_correctness (40%), understanding (25%), "
                "completeness (20%), and clarity (15%)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "technical_correctness": {
                        "type": "number",
                        "description": "Score from 0 to 100 for technical accuracy (or role relevance for HR).",
                    },
                    "understanding": {
                        "type": "number",
                        "description": "Score from 0 to 100 for depth of conceptual/situational understanding.",
                    },
                    "completeness": {
                        "type": "number",
                        "description": "Score from 0 to 100 for covering key concepts/STAR components.",
                    },
                    "clarity": {
                        "type": "number",
                        "description": "Score from 0 to 100 for structure, communication, and precision.",
                    },
                    "interview_type": {
                        "type": "string",
                        "description": "Either 'Technical' or 'HR'.",
                    },
                },
                "required": ["technical_correctness", "understanding", "completeness", "clarity"],
            },
        ),
        "calculate_study_allocation": types.FunctionDeclaration(
            name="calculate_study_allocation",
            description=(
                "Compute total study hours, prioritized topic sequence (putting weak history topics first), "
                "daily time splits (40% concepts, 35% exercises, 25% mock practice), and schedule windows."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "skills_to_improve": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of skills the student wants to improve.",
                    },
                    "daily_hours": {
                        "type": "number",
                        "description": "Daily available study hours (0.5 to 12.0).",
                    },
                    "prep_days": {
                        "type": "integer",
                        "description": "Total preparation duration in days (3 to 180).",
                    },
                    "weak_topics_from_history": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Weak topics flagged in session interview history.",
                    },
                },
                "required": ["skills_to_improve", "daily_hours", "prep_days"],
            },
        ),
    }

    selected = [declarations[name] for name in allowed_names if name in declarations]
    if not selected:
        return []
    return [types.Tool(function_declarations=selected)]


def execute_tool_safely(tool_name: str, arguments: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """Execute an allowlisted Python tool safely and return (result_dict, status)."""
    if tool_name not in TOOL_REGISTRY:
        return {"error": f"Tool '{tool_name}' is not in the allowlisted tool registry."}, "error"

    fn = TOOL_REGISTRY[tool_name]
    safe_args = dict(arguments or {})
    try:
        result = fn(**safe_args)
        if not isinstance(result, dict):
            result = {"output": result}
        return result, "success"
    except ToolExecutionError as exc:
        return {"error": str(exc)}, "error"
    except TypeError as exc:
        return {"error": f"Invalid arguments for tool '{tool_name}': {exc}"}, "error"
    except Exception as exc:
        return {"error": f"Tool '{tool_name}' execution failed: {exc}"}, "error"
