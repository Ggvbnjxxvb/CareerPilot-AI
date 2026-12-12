"""CSV-backed interview question bank lookup tool with strict validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from core.config import QUESTION_BANK_PATH, DataFileError, ToolExecutionError
from utils.validators import validate_csv_dataframe


def load_question_bank(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Load and validate the local CSV interview question bank."""
    path = Path(csv_path) if csv_path else QUESTION_BANK_PATH
    if not path.exists() or not path.is_file():
        raise DataFileError(f"Interview question dataset not found at: {path}")

    try:
        df = pd.read_csv(path, dtype=str).fillna("")
    except Exception as exc:
        raise DataFileError(f"Failed to read interview question CSV: {exc}") from exc

    validate_csv_dataframe(df)
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    return df


def lookup_interview_questions(
    topic: str = "",
    difficulty: str = "",
    category: str = "Technical",
    target_role: str = "",
    max_results: int = 3,
    exclude_questions: Optional[List[str]] = None,
    csv_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Safely look up benchmark interview questions from the curated CSV dataset.

    Applies progressive fallback filtering (category + topic + difficulty + role ->
    relax role -> relax difficulty -> category match) while prioritizing unseen questions.
    """
    try:
        limit = max(1, min(int(max_results), 10))
    except (TypeError, ValueError) as exc:
        raise ToolExecutionError("max_results must be an integer between 1 and 10.") from exc

    df = load_question_bank(csv_path=csv_path)
    total_rows = len(df)

    norm_cat = (category or "Technical").strip()
    if norm_cat.lower() not in {"technical", "hr"}:
        norm_cat = "Technical"
    else:
        norm_cat = "HR" if norm_cat.lower() == "hr" else "Technical"

    cat_df = df[df["category"].str.lower() == norm_cat.lower()].copy()
    if cat_df.empty:
        cat_df = df.copy()

    excluded_set = {q.strip().lower() for q in (exclude_questions or []) if str(q).strip()}
    if excluded_set:
        unseen_df = cat_df[~cat_df["question"].str.lower().isin(excluded_set)]
        if not unseen_df.empty:
            cat_df = unseen_df

    norm_topic = (topic or "").strip().lower()
    norm_diff = (difficulty or "").strip().lower()
    norm_role = (target_role or "").strip().lower()

    # For HR mode, topic may be a descriptive focus like "Behavioral & Teamwork"
    # while CSV topic is "HR", so match either topic column or question/concepts keywords.
    if norm_topic:
        exact_topic = cat_df[cat_df["topic"].str.lower() == norm_topic]
        if exact_topic.empty:
            keywords = [w for w in norm_topic.replace("&", " ").split() if len(w) > 2]
            if keywords:
                pattern = "|".join(keywords)
                keyword_match = cat_df[
                    cat_df["topic"].str.lower().str.contains(pattern, regex=True)
                    | cat_df["question"].str.lower().str.contains(pattern, regex=True)
                    | cat_df["key_concepts"].str.lower().str.contains(pattern, regex=True)
                ]
                topic_df = keyword_match if not keyword_match.empty else cat_df
            else:
                topic_df = cat_df
        else:
            topic_df = exact_topic
    else:
        topic_df = cat_df

    filter_used = {"category": norm_cat, "topic": topic or "Any", "difficulty": difficulty or "Any", "target_role": target_role or "Any"}

    diff_df = topic_df[topic_df["difficulty"].str.lower() == norm_diff] if norm_diff else topic_df
    if diff_df.empty:
        diff_df = topic_df
        filter_used["difficulty"] = "Any (fallback)"

    if norm_role:
        role_df = diff_df[
            diff_df["target_roles"].str.lower().str.contains(norm_role, regex=False)
            | (diff_df["target_roles"].str.lower() == "all")
        ]
        if role_df.empty:
            role_df = diff_df
            filter_used["target_role"] = "Any (fallback)"
    else:
        role_df = diff_df

    selected = role_df.head(limit)
    matched_questions = []
    for _, row in selected.iterrows():
        matched_questions.append(
            {
                "id": row["id"],
                "category": row["category"],
                "topic": row["topic"],
                "difficulty": row["difficulty"],
                "target_roles": [r.strip() for r in row["target_roles"].split(";") if r.strip()],
                "question": row["question"],
                "key_concepts": [c.strip() for c in row["key_concepts"].split(";") if c.strip()],
                "sample_hint": row["sample_hint"],
            }
        )

    return {
        "found_count": len(matched_questions),
        "csv_bank_size": total_rows,
        "filter_used": filter_used,
        "matched_questions": matched_questions,
    }
