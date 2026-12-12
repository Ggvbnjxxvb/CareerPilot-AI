# CareerPilot AI – Placement Preparation Coach

An Agentic AI placement preparation coach built with **Streamlit**, **Google Gemini (`google-genai`)**, **LangGraph**, **Pandas**, and deterministic **Python tool calling**. Designed to help students prepare systematically for technical and HR placement interviews.

---

## Project Description

**CareerPilot AI** acts as a structured, multi-agent interview and study coach rather than a generic single-prompt chatbot. After a student sets their target job role, current skill level, focus areas, and available study schedule, three cooperating LangGraph agents (**Planner Agent**, **Interviewer Agent**, and **Reviewer Agent**) coordinate across shared session memory and invoke safe Python tools to generate personalized study roadmaps, select and craft non-repetitive technical/HR questions, calculate deterministic weighted rubric scores, and track real preparation progress.

---

## Key Features

- **Student Goal Setup**: Collects student name, target job role (`Python Developer`, `AI/ML Engineer`, `Data Analyst`, `Software Developer`), current skill level, skills to improve, daily study time, and preparation duration.
- **AI Study Planner**: Generates personalized day/sprint schedules with daily topics, learning objectives, suggested exercises, practice tasks, interactive status tracking (`Not Started`, `In Progress`, `Completed`), and Markdown export.
- **Technical Interview Practice**: Covers `Python`, `SQL`, `DSA`, `OOP`, `Machine Learning`, `Data Analysis`, and `System Design` across `Beginner`, `Intermediate`, and `Advanced` levels — displaying one question at a time with optional hints and adaptive memory targeting.
- **HR Interview Practice**: Generates realistic behavioral and HR questions and evaluates **Communication**, **Role Relevance**, and **Completeness (STAR alignment)** alongside constructive suggestions and an improved sample answer.
- **Weighted Rubric AI Evaluation (40 / 25 / 20 / 15)**:
  - **Technical Correctness / Role Relevance**: 40%
  - **Understanding**: 25%
  - **Completeness**: 20%
  - **Clarity**: 15%
  - Displays total score out of 100, individual rubric breakdowns, strengths, weaknesses, missing concepts, improvement suggestions, and an improved sample answer.
- **Real Agentic Workflow & Python Tool Calling**:
  - Uses Gemini function calling inside LangGraph nodes to select and execute real Python tools (`lookup_interview_questions`, `calculate_interview_score`, `calculate_study_allocation`) and displays the exact tool arguments and outputs in the UI.
- **Short-Term Session Memory**: Tracks active goals, previously asked questions, submitted answers, evaluation scores, weak/strong topics, and Reviewer → Planner remediation notes across interactions.
- **Progress Dashboard**: Computes real session KPIs, strongest/weakest topics, score progression charts, topic averages, study plan completion, and grounded AI progress reflections (zero synthetic/fake metrics).

---

## Architecture

```text
                    +-------------------------------+
                    |   Streamlit UI (app.py +      |
                    |   pages/* + session_state)    |
                    +---------------+---------------+
                                    |
                                    v
                    +-------------------------------+
                    |  LangGraph Coordinator Graph  |
                    |  (StateGraph + MemorySaver)   |
                    +--+------------+------------+--+
                       |            |            |
         study_plan    |  question  |  evaluate  |
                       v            v            v
               +-----------+  +-----------+  +-----------+
               |  Planner  |  |Interviewer|  | Reviewer  |
               |   Agent   |  |   Agent   |  |   Agent   |
               +-----+-----+  +-----+-----+  +-----+-----+
                     |              |              |
                     | Tool Call    | Tool Call    | Tool Call
                     v              v              v
     +-------------------+  +---------------+  +-----------------------+
     |calculate_study_   |  |lookup_        |  |calculate_interview_   |
     |allocation (Python)|  |interview_     |  |score (40/25/20/15)    |
     +-------------------+  |questions (CSV)|  +-----------+-----------+
                            +---------------+              |
                                                           | if score < 75 or
                                                           | missing concepts
                                                           v
                                               +-----------------------+
                                               | Planner Remediation   |
                                               | Handoff (Memory Queue)|
                                               +-----------------------+
```

### Project Structure

```text
.
├── app.py                        # Streamlit entry point & minimal light-theme sidebar shell
├── coach.py                      # Backward-compatible facade over modular agents/tools
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
├── .gitignore                    # Excludes .env, .streamlit/secrets.toml, caches
├── .streamlit/
│   └── config.toml               # Minimal light theme & clean custom sidebar navigation
├── agents/
│   ├── gemini_client.py          # Safe google-genai wrapper + manual tool-calling loop
│   ├── prompts.py                # Agent instructions & Pydantic structured output schemas
│   └── workflow.py               # LangGraph StateGraph + MemorySaver orchestration
├── core/
│   ├── config.py                 # App constants, error classes, API key resolution
│   ├── memory.py                 # Session memory & LangGraph context builder
│   └── models.py                 # Pydantic models for profiles, plans, evaluations
├── data/
│   └── interview_questions.csv   # Curated Technical & HR interview question dataset
├── pages/
│   ├── goal_setup.py             # Student Goal Setup & Overview
│   ├── study_planner.py          # Interactive AI Study Planner
│   ├── technical_interview.py    # Technical Q&A Practice & Rubric Evaluation
│   ├── hr_interview.py           # HR Behavioral Practice & Feedback
│   └── progress_dashboard.py     # Real Progress Metrics, Plotly Charts & Reflection
├── tools/
│   ├── question_bank.py          # Safe CSV validation & progressive question lookup
│   ├── registry.py               # Gemini FunctionDeclarations & allowlisted dispatcher
│   └── score_calculator.py       # Deterministic 40/25/20/15 scorer & study allocator
├── utils/
│   ├── analytics.py              # Real session metrics calculation
│   ├── ui_components.py          # Minimal light-theme UI helpers & rubric report viewer
│   └── validators.py             # Profile, answer, and CSV schema validation
└── tests/
    ├── test_memory_analytics.py  # Unit tests for session memory & progress analytics
    ├── test_tools.py             # Unit tests for Python tools & CSV validation
    ├── test_validators.py        # Unit tests for form and answer validation
    └── test_workflow.py          # Integration tests for LangGraph, tools, errors & UI
```

---

## Technology Stack

- **Frontend / UI**: Streamlit (minimal light theme)
- **LLM SDK**: Google Gemini API via `google-genai` (default model: `gemini-3.5-flash-lite`)
- **Agent Orchestration**: LangGraph (`StateGraph` + `MemorySaver`)
- **Data & Visualization**: Pandas, CSV dataset, Plotly
- **Validation & Schemas**: Pydantic v2, `python-dotenv`
- **Testing**: Pytest + `streamlit.testing.v1.AppTest`

---

## Installation Instructions

1. **Clone the repository** (or open the project folder):
   ```bash
   git clone https://github.com/Ggvbnjxxvb/CareerPilot-AI.git
   cd CareerPilot-AI
   ```
2. **Create and activate a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Configure the Gemini API Key

Obtain a Gemini API key from **Google AI Studio** (`https://aistudio.google.com/apikey`), then configure it using **one** of these methods (never commit secrets to Git):

1. **Local `.env` file** (recommended for local development):
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and replace the placeholder:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
2. **Streamlit Secrets** (recommended for Streamlit Community Cloud):
   Create `.streamlit/secrets.toml` locally (already listed in `.gitignore`):
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
3. **In-App Sidebar Input** (demo convenience):
   Expand **Gemini API Key** in the app sidebar and paste your key for the current active session only.

---

## How to Run Locally

Start the Streamlit application:
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

### Run Automated Tests

```bash
pytest -v
```

---

## Deploying to GitHub & Streamlit Community Cloud

1. **Initialize Git & Push to GitHub**:
   ```bash
   git init
   git add .
   git status   # Verify .env and .streamlit/secrets.toml are NOT listed
   git commit -m "Initial commit: CareerPilot AI Placement Preparation Coach"
   git branch -M main
   git remote add origin https://github.com/Ggvbnjxxvb/CareerPilot-AI.git
   git push -u origin main
   ```
2. **Deploy on Streamlit Community Cloud**:
   - Visit `https://share.streamlit.io` and sign in with GitHub.
   - Click **New app**.
   - Select your repository, branch (`main`), and main file path: `app.py`.
   - Open **Advanced settings → Secrets** and add:
     ```toml
     GEMINI_API_KEY = "your_actual_gemini_api_key"
     GEMINI_MODEL = "gemini-3.5-flash-lite"
     ```
   - Click **Deploy**.

---

## Limitations

- **Session-Scoped Memory**: Memory persists across interactions within the active browser session (`st.session_state` + LangGraph `MemorySaver`). Refreshing or closing the browser session resets progress unless an external database is added later.
- **API Dependency & Rate Limits**: Question generation, study plan synthesis, and answer evaluation require internet access and a valid Gemini API key; free-tier Gemini keys are subject to API rate/quota limits.
- **Text-Based Interview Simulation**: Answers are submitted in written form (no live voice/video or code execution sandbox).
- **LLM Evaluation Nuance**: While final weighted totals (`40% / 25% / 20% / 15%`) are computed deterministically by Python, the underlying four rubric sub-scores rely on Gemini's semantic judgment of the written explanation.
