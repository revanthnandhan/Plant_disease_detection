# 🌿 LeafLens Agent

**An agentic AI farming assistant — Microsoft Agents League Hackathon (Creative Apps track).**

LeafLens diagnoses plant leaf diseases from a single photo and then *acts like an
agent*: it reasons about what it needs, calls a sequence of tools (disease
detection, a knowledge base, a Microsoft Foundry IQ document store, and live
weather), and assembles a weather-aware, document-cited treatment plan for the
farmer — all through **Gemini function calling** in a **ReAct loop**.

It is built as an **agent layer on top of an existing, fully working Flask app**
(the original LeafLens disease classifier), which remains 100% intact.

---

## ✨ What makes it agentic

Instead of a single prompt, the agent **reasons → acts → observes → repeats**:

| Step | Tool (function call) | What it does |
|------|----------------------|--------------|
| 🔍 | `detect_disease(image_path)` | Runs the trained CNN classifier on the leaf photo |
| 📖 | `get_disease_info(disease_index)` | Looks up description, prevention steps, supplement |
| 📚 | `query_foundry_knowledge(disease_name)` | Retrieves **cited** guidance from **Foundry IQ** (farming PDFs) |
| 🌤️ | `get_weather(city)` | Current weather + 2-day forecast for spray timing |
| 📋 | `generate_action_plan(...)` | Synthesises everything into a farmer-friendly plan |

Gemini decides *which* tool to call and *when*; our code executes the real
Python function and feeds the observation back. If any tool is unavailable
(e.g. Foundry or weather keys not set), the agent **degrades gracefully** and
continues with whatever data it has.

---

## 🏗️ Architecture

```
                          ┌─────────────────────────────────────────────┐
                          │            agent_app.py (Streamlit)          │
                          │  chat UI · image upload · city · live tool   │
                          │  status · action-plan box · citations        │
                          └───────────────────────┬─────────────────────┘
                                                  │ run_turn() events
                                                  ▼
        ┌──────────────────────────────────────────────────────────────────┐
        │                      agent.py — LeafLensAgent                      │
        │            Gemini function-calling  ·  ReAct loop                  │
        │   Reason ──► Act (tool call) ──► Observe (result) ──► Reason ...   │
        └───┬───────────┬────────────────┬───────────────┬─────────────┬────┘
            │           │                │               │             │
            ▼           ▼                ▼               ▼             ▼
     detect_disease  get_disease_   query_foundry_   get_weather  generate_
            │         info             knowledge          │       action_plan
            ▼           ▼                ▼               ▼             │
   ┌────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────┐     │
   │ Classifier │ │ KnowledgeBase│ │ Azure AI     │ │ OpenWeather    │
   │  (CNN .pt) │ │  (CSV files) │ │ Foundry IQ   │ │ Map API  │     │
   └────────────┘ └──────────────┘ └──────────────┘ └──────────┘     ▼
        (reused from the existing leaflens/ Flask package)       Gemini LLM

   ───────────────────────────────────────────────────────────────────────
   UNTOUCHED, still fully working:  run.py · leaflens/routes.py · templates/
   (the original Flask web app — run separately with `python run.py`)
```

The agent **reuses** the existing services (`leaflens/classifier.py`,
`leaflens/knowledge.py`) — it does not duplicate or modify them.

---

## 🤖 How Microsoft Foundry IQ is integrated (Microsoft IQ requirement)

`query_foundry_knowledge()` in `agent.py` connects to **Azure AI Foundry** using
the `azure-ai-projects` SDK. A Foundry **Agent** is bound to a **knowledge base**
of uploaded farming/agronomy PDFs (treatment manuals, extension guides). For a
detected disease the agent:

1. Opens a thread and asks the Foundry agent for cited treatment guidance.
2. Receives a grounded answer **with document citations** (file titles).
3. Passes those citations into the final action plan under **CITED SOURCES
   (FOUNDRY IQ)**, so every recommendation is traceable to a source document.

Configure it in `.env`:

```
AZURE_FOUNDRY_ENDPOINT=...   # your Foundry project endpoint
AZURE_FOUNDRY_KEY=...        # API key
AZURE_FOUNDRY_AGENT_ID=...   # the agent bound to your knowledge base
```

If these are absent, the tool returns `None` and the agent proceeds without
external citations — nothing breaks during a demo.

---

## 🧑‍💻 How GitHub Copilot was used in development

- **Scaffolding the tool functions** — Copilot autocompleted the boilerplate for
  the OpenWeatherMap request/forecast parsing and the Azure Foundry thread/run
  calls from a short docstring describing each tool.
- **Gemini function-calling schemas** — Copilot suggested the `protos.Schema`
  declarations from the Python tool signatures, which were then refined by hand.
- **Streamlit UI** — Copilot accelerated the chat-bubble layout, the
  `st.file_uploader` wiring, and the live tool-status rendering loop.
- **Docstrings & comments** — the ReAct-loop explanations were drafted with
  Copilot and edited for accuracy for the demo video.

Copilot sped up the repetitive glue code; the agent design, the ReAct
orchestration, and the graceful-degradation logic were authored deliberately.

---

## 🚀 Setup

> Python 3.11 recommended. A virtual environment already exists at `venv/`.

```bash
# from the repo root
venv/Scripts/python -m pip install -r "Flask Deployed App/requirements.txt"
```

Download the trained model (`plant_disease_model_1_latest.pt`, ~210 MB) into
`Flask Deployed App/data/` if it is not already there:
<https://drive.google.com/drive/folders/1ewJWAiduGuld_9oGSrTuLumg9y62qS6A>

Fill in `Flask Deployed App/.env`:

```
GEMINI_API_KEY=...            # required (agent brain)
FLASK_SECRET_KEY=...          # required for the Flask app
AZURE_FOUNDRY_ENDPOINT=...    # optional (Foundry IQ citations)
AZURE_FOUNDRY_KEY=...
AZURE_FOUNDRY_AGENT_ID=...
OPENWEATHER_API_KEY=...       # optional (spray-timing weather)
```

---

## ▶️ How to run

### The agentic app (new — Streamlit)

```bash
cd "Flask Deployed App"
../venv/Scripts/streamlit run agent_app.py
```

Opens at <http://localhost:8501>. Upload a leaf, type your city, and ask it to
diagnose and plan treatment. Watch the tools fire in real time.

### The original web app (unchanged — Flask)

```bash
cd "Flask Deployed App"
../venv/Scripts/python run.py
```

Opens at <http://localhost:5000>. Completely independent of the agent.

---

## 📁 Project structure

```
plant detect/
├── README.md                     ← this file (hackathon submission)
├── .gitignore                    ← excludes .env, venv, model, caches
├── venv/                         ← virtual environment
└── Flask Deployed App/
    ├── run.py                    ← Flask entry point (UNCHANGED)
    ├── agent.py                  ← NEW: Gemini function-calling ReAct agent
    ├── agent_app.py              ← NEW: standalone Streamlit agent UI
    ├── .env                      ← keys (git-ignored)
    ├── .streamlit/config.toml    ← NEW: Streamlit (torch watcher fix + theme)
    ├── requirements.txt          ← + streamlit, azure-ai-projects, ...
    ├── data/                     ← model + CSV knowledge base
    ├── agent_uploads/            ← leaf photos uploaded via the agent UI
    └── leaflens/                 ← original Flask app package (UNCHANGED)
        ├── classifier.py         ← reused by detect_disease
        ├── knowledge.py          ← reused by get_disease_info
        ├── routes.py · __init__.py · config.py · advisor.py
        ├── templates/  ·  static/
        └── cache/
```

---

## 🧱 Built on

Gemini (function calling) · PyTorch CNN · Azure AI Foundry (Foundry IQ) ·
OpenWeatherMap · Streamlit · Flask · FAISS · pandas.
