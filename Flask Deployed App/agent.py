"""
LeafLens Agent — a NVIDIA NIM function-calling (ReAct) agent layer.
======================================================================

This module adds an *agentic* layer on top of the existing LeafLens Flask app
WITHOUT modifying any of it. It reuses the already-built services:

    leaflens.classifier.Classifier   -> the trained CNN  (Tool 1)
    leaflens.knowledge.KnowledgeBase -> the CSV knowledge (Tool 2)

and adds three new tools (Foundry IQ retrieval, weather, action-plan synthesis).

The LLM brain is **NVIDIA NIM** (model: moonshotai/kimi-k2-instruct), accessed
through the **OpenAI Python SDK** pointed at NVIDIA's OpenAI-compatible endpoint:

    base_url = "https://integrate.api.nvidia.com/v1"
    api_key  = NVIDIA_API_KEY  (from .env)

------------------------------------------------------------------
THE ReAct LOOP  (Reason -> Act -> Observe, repeated)  — for the demo video
------------------------------------------------------------------
A ReAct agent does not just answer in one shot. It THINKS about what it needs,
ACTS by calling a tool, OBSERVES the tool's result, and then REASONS again with
that new information — looping until it has enough to answer.

We implement this with **NVIDIA NIM tool calling** (not plain prompting):

    1. We hand the model a set of TOOL DECLARATIONS (name + JSON schema).
    2. The model decides which tool to call and with what arguments -> "Act".
    3. OUR code executes that Python function                       -> real work.
    4. We append the result as a `tool` message                    -> "Observe".
    5. The model reasons again and either calls another tool or writes the answer.

`run_turn()` is a generator that *yields* an event for every step, so the
Streamlit UI can show tool activity ("🔍 Detecting disease...") in real time.

If any tool fails, it returns a soft "unavailable" payload instead of raising,
so the agent keeps going with whatever data it managed to gather.
"""

import os
import sys
import json
from pathlib import Path

from dotenv import load_dotenv

# --- Make the existing `leaflens` package importable no matter the CWD --------
# agent.py sits next to run.py inside "Flask Deployed App/", so its own folder
# is the import root for the leaflens package.
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

load_dotenv(BASE_DIR / ".env")

from openai import OpenAI

# Importing the package also sets KMP_DUPLICATE_LIB_OK (torch/faiss on Windows).
from leaflens import config
from leaflens.classifier import Classifier
from leaflens.knowledge import KnowledgeBase

# --- NVIDIA NIM (OpenAI-compatible) configuration ----------------------------
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL = "moonshotai/kimi-k2.6"

MAX_STEPS = 10  # hard cap on ReAct iterations, so the loop can never run away

# Human-friendly status shown live in the UI for each tool call.
TOOL_STATUS = {
    "detect_disease": "🔍 Detecting disease...",
    "get_disease_info": "📖 Looking up disease details...",
    "query_knowledge_base": "📚 Searching knowledge base...",
    "get_weather": "🌤️ Checking weather...",
    "generate_action_plan": "📋 Generating action plan...",
}


# ======================================================================
# NVIDIA NIM client (OpenAI SDK), lazily created and shared
# ======================================================================
_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            raise EnvironmentError("NVIDIA_API_KEY is not set in .env")
        _client = OpenAI(base_url=NVIDIA_BASE_URL, api_key=api_key)
    return _client


# ======================================================================
# Shared, lazily-loaded services (the 210 MB model loads only once)
# ======================================================================
_classifier = None
_kb = None
_advisor = None


def _get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = Classifier()
    return _classifier


def _get_kb():
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb


def _get_advisor():
    """The FAISS retrieval advisor (built from the disease/supplement CSVs)."""
    global _advisor
    if _advisor is None:
        from leaflens.advisor import Advisor
        _advisor = Advisor()
    return _advisor


# ======================================================================
# TOOL IMPLEMENTATIONS  (the real Python work behind each declared tool)
# ======================================================================

def detect_disease(image_path: str) -> dict:
    """Tool 1 — run the existing CNN classifier on a leaf photo."""
    clf = _get_classifier()
    kb = _get_kb()
    pred = clf.predict(image_path)
    return {
        "disease_index": pred.index,
        "disease_name": kb.disease_name(pred.index),
        "confidence": pred.confidence,          # percentage, e.g. 92.9
        "is_healthy": pred.is_healthy,
        "is_background": pred.is_background,     # True == "not a leaf"
        "alternatives": [
            {"name": kb.disease_name(a["index"]), "confidence": a["confidence"]}
            for a in pred.alternatives
        ],
    }


def get_disease_info(disease_index: int) -> dict:
    """Tool 2 — pull description, prevention steps and supplement from the KB."""
    kb = _get_kb()
    info = kb.disease(disease_index)
    result = {
        "name": info["name"],
        "description": info["description"],
        "possible_steps": info["prevention"],
        "is_healthy": info["is_healthy"],
        "supplement": None,
    }
    if disease_index != config.BACKGROUND_INDEX:
        try:
            result["supplement"] = kb.supplement(disease_index)
        except Exception:
            result["supplement"] = None
    return result


def query_knowledge_base(disease_name: str):
    """Tool 3 — local FAISS retrieval over the disease/supplement knowledge base.

    Uses the existing LeafLens Advisor's FAISS index (built from the CSV data) to
    pull the most relevant treatment/prevention guidance for the disease. Returns
    None on failure so the agent can continue without it.
    """
    try:
        text = _get_advisor()._retrieve(disease_name, top_k=3)
        if not text or not text.strip():
            return None
        return {"text": text.strip(), "citations": []}
    except Exception as exc:  # any retrieval/config error -> continue without
        print(f"[knowledge] retrieval failed, continuing without it: {exc}")
        return None


def get_weather(city: str):
    """Tool 4 — current conditions + short forecast from OpenWeatherMap.

    Used to advise the farmer on the best spray timing. Returns None on failure.
    """
    api_key = os.environ.get("OPENWEATHER_API_KEY", "")
    if not api_key or api_key.endswith("_here"):
        return None

    try:
        import requests

        base = "https://api.openweathermap.org/data/2.5"
        cur = requests.get(
            f"{base}/weather",
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=10,
        ).json()
        if str(cur.get("cod")) != "200":
            return None

        fc = requests.get(
            f"{base}/forecast",
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=10,
        ).json()

        # Forecast comes in 3-hour steps; 16 steps ~= the next 2 days.
        slots = (fc.get("list") or [])[:16]
        rain_soon = any(
            (s.get("rain") or {}).get("3h", 0) > 0
            or (s.get("weather") or [{}])[0].get("main") == "Rain"
            for s in slots[:8]  # next ~24h
        )
        forecast = [
            {
                "time": s.get("dt_txt"),
                "temp_c": s.get("main", {}).get("temp"),
                "conditions": (s.get("weather") or [{}])[0].get("description"),
            }
            for s in slots[::4][:4]  # one reading roughly every 12h
        ]

        spray_advice = (
            "Rain is likely in the next 24h — delay spraying until it clears so the "
            "product is not washed off."
            if rain_soon
            else "No rain expected soon — a dry window is a good time to spray."
        )

        return {
            "city": cur.get("name", city),
            "current_temp_c": cur.get("main", {}).get("temp"),
            "current_conditions": (cur.get("weather") or [{}])[0].get("description"),
            "humidity_pct": cur.get("main", {}).get("humidity"),
            "wind_mps": cur.get("wind", {}).get("speed"),
            "rain_expected_24h": rain_soon,
            "forecast": forecast,
            "spray_advice": spray_advice,
        }
    except Exception as exc:
        print(f"[weather] lookup failed, continuing without it: {exc}")
        return None


def generate_action_plan(disease_name, disease_info=None, kb_results=None,
                         weather_data=None) -> str:
    """Tool 5 — synthesise everything gathered into a farmer-friendly plan.

    This itself calls NVIDIA NIM once (a plain completion, separate from the
    agent loop) to turn the structured data into clear, plain-text advice.
    """
    prompt = f"""You are an expert agricultural advisor helping a smallholder farmer.
Using ONLY the information below, write a clear, practical action plan.

DETECTED DISEASE: {disease_name}

DISEASE KNOWLEDGE BASE:
{json.dumps(disease_info, indent=2, default=str) if disease_info else "Not available."}

RETRIEVED KNOWLEDGE BASE GUIDANCE:
{(kb_results or {}).get("text", "Not available.")}

LOCAL WEATHER (for spray timing):
{json.dumps(weather_data, indent=2, default=str) if weather_data else "Not available."}

Write the plan with EXACTLY these four sections, in plain text (no markdown
symbols like ** or ##):

DISEASE SUMMARY
(2-3 sentences a farmer can understand)

IMMEDIATE ACTIONS (NEXT 24 HOURS)
(2-3 bullet points)

TREATMENT PLAN
(numbered steps with specific products/methods; adjust spray timing to the
weather above if weather data is present)

WARNING SIGNS TO WATCH (NEXT 2 WEEKS)
(2-3 bullet points)
"""
    completion = _get_client().chat.completions.create(
        model=NVIDIA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
    )
    return completion.choices[0].message.content


# ======================================================================
# NIM TOOL DECLARATIONS  (the JSON schema the model reasons over)
# ======================================================================
def _tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


_TOOLS = [
    _tool(
        "detect_disease",
        "Identify the plant disease in the uploaded leaf photo using the trained "
        "CNN. Call this FIRST whenever an image is available.",
        {"image_path": {"type": "string", "description": "Local path to the leaf image."}},
        ["image_path"],
    ),
    _tool(
        "get_disease_info",
        "Get the description, prevention steps and recommended supplement for a "
        "disease, using the index returned by detect_disease.",
        {"disease_index": {"type": "integer", "description": "Class index from detect_disease."}},
        ["disease_index"],
    ),
    _tool(
        "query_knowledge_base",
        "Retrieve treatment and prevention guidance for a disease from the local "
        "FAISS knowledge base (built from the disease/supplement data). Call after "
        "get_disease_info. May return unavailable — that is fine, continue.",
        {"disease_name": {"type": "string", "description": "Human-readable disease name."}},
        ["disease_name"],
    ),
    _tool(
        "get_weather",
        "Get current weather and a 2-day forecast for the farmer's city to advise "
        "on the best spray timing. If you do not know the city, ask the farmer for "
        "it before calling this.",
        {"city": {"type": "string", "description": "The farmer's city, e.g. 'Hyderabad'."}},
        ["city"],
    ),
    _tool(
        "generate_action_plan",
        "Combine all gathered information (disease info, Foundry IQ guidance, "
        "weather) into the final structured action plan. Call this LAST.",
        {"disease_name": {"type": "string", "description": "The detected disease name."}},
        ["disease_name"],
    ),
]


SYSTEM_PROMPT = """You are LeafLens Agent, an autonomous farming assistant.

You help farmers diagnose plant leaf diseases and give them a weather-aware,
document-cited treatment plan. You MUST use your tools (function calling) to get
real data — never invent a diagnosis, treatment, or weather reading.

Follow this workflow:
1. If a leaf image is available, call detect_disease first.
2. Call get_disease_info with the detected disease_index.
3. Call query_knowledge_base with the disease name for treatment guidance.
4. If you do not know the farmer's city, ASK for it in plain text. Once you know
   it, call get_weather.
5. Finally, call generate_action_plan to produce the full plan.

Rules:
- If a tool reports it is unavailable (e.g. knowledge base or weather),
  do NOT stop — continue gracefully with whatever data you have.
- If the image is detected as 'background' (not a leaf), tell the farmer to
  upload a clearer leaf photo and do not continue the workflow.
- After generate_action_plan runs, the plan is already shown to the farmer, so
  reply with only a short one-line confirmation — do not repeat the whole plan.
- Keep all text plain (no markdown symbols like ** or ##)."""


# ======================================================================
# THE AGENT
# ======================================================================
class LeafLensAgent:
    """Drives the NVIDIA NIM ReAct loop and dispatches tool calls."""

    def __init__(self):
        self.client = _get_client()  # validates NVIDIA_API_KEY is present
        # OpenAI-style running transcript; the system prompt is turn zero.
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Scratch memory shared across tool calls within the conversation.
        self.state = {}

    # ---- config visibility for the UI -------------------------------------
    @staticmethod
    def integration_status():
        def ready(*keys):
            return all(os.environ.get(k) and not os.environ.get(k, "").endswith("_here")
                       for k in keys)
        return {
            "NVIDIA NIM (agent brain)": ready("NVIDIA_API_KEY"),
            "Knowledge base (FAISS)": ready("GEMINI_API_KEY"),
            "OpenWeatherMap": ready("OPENWEATHER_API_KEY"),
        }

    def reset(self):
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.state = {}

    # ---- the ReAct loop ----------------------------------------------------
    def run_turn(self, user_message, image_path=None, city=None):
        """Generator. Yields event dicts so the UI can render progress live.

        Event shapes:
            {"type": "status",      "tool": name, "message": "..."}   # tool firing
            {"type": "tool_result", "tool": name, "data": {...}}      # observation
            {"type": "thought",     "content": "..."}                 # model text
            {"type": "plan",        "content": "..."}                 # final plan
            {"type": "final",       "content": "..."}                 # closing reply
        """
        if image_path:
            self.state["image_path"] = image_path
        if city:
            self.state["city"] = city

        # Give the model the context it cannot see (local paths / typed city).
        hints = []
        if image_path:
            hints.append(f"A leaf image is available at path: {image_path}")
        if city:
            hints.append(f"The farmer's city is: {city}")
        message = user_message + (f"\n\n[Context: {'; '.join(hints)}]" if hints else "")
        self.messages.append({"role": "user", "content": message})

        for _ in range(MAX_STEPS):
            completion = self.client.chat.completions.create(
                model=NVIDIA_MODEL,
                messages=self.messages,
                tools=_TOOLS,
                tool_choice="auto",
                temperature=0.3,
            )
            msg = completion.choices[0].message
            tool_calls = msg.tool_calls or []

            # Record the assistant turn (must include tool_calls so the follow-up
            # `tool` messages can reference them by id).
            assistant_entry = {"role": "assistant", "content": msg.content or ""}
            if tool_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name,
                                     "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ]
            self.messages.append(assistant_entry)

            # Surface any plain-text reasoning the model emitted alongside calls.
            if msg.content and msg.content.strip():
                yield {"type": "thought" if tool_calls else "final",
                       "content": msg.content.strip()}

            # No tool calls -> the model has produced its final answer.
            if not tool_calls:
                if not (msg.content and msg.content.strip()):
                    yield {"type": "final", "content": "Done."}
                return

            # ACT + OBSERVE: run each requested tool, append results as messages.
            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                yield {"type": "status", "tool": name,
                       "message": TOOL_STATUS.get(name, f"Running {name}...")}

                result = self._execute(name, args)

                if name == "generate_action_plan":
                    yield {"type": "plan", "content": result}
                else:
                    yield {"type": "tool_result", "tool": name, "data": result}

                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(_jsonable(result)),
                })

            # Loop back: the model now REASONS again with the new observations.

        yield {"type": "final", "content": "Stopped after the maximum number of steps."}

    # ---- tool dispatch -----------------------------------------------------
    def _execute(self, name, args):
        """Run a tool, injecting real local data (image path / city) and cached
        results so the model never has to echo large payloads back to us."""
        try:
            if name == "detect_disease":
                path = self.state.get("image_path") or args.get("image_path")
                if not path:
                    return {"error": "No image was provided. Ask the farmer to upload a leaf photo."}
                res = detect_disease(path)
                self.state["detection"] = res
                return res

            if name == "get_disease_info":
                idx = args.get("disease_index")
                if idx is None and self.state.get("detection"):
                    idx = self.state["detection"]["disease_index"]
                res = get_disease_info(int(idx))
                self.state["disease_info"] = res
                return res

            if name == "query_knowledge_base":
                res = query_knowledge_base(args.get("disease_name") or self._disease_name())
                self.state["kb"] = res
                # A tool message cannot be None, so report unavailability softly.
                return res if res is not None else {
                    "available": False,
                    "note": "Knowledge base unavailable; continuing without extra guidance.",
                }

            if name == "get_weather":
                city = args.get("city") or self.state.get("city")
                if not city:
                    return {"error": "No city known. Ask the farmer which city they are in."}
                res = get_weather(city)
                self.state["weather"] = res
                return res if res is not None else {
                    "available": False,
                    "note": "Weather is not configured; continuing without spray timing.",
                }

            if name == "generate_action_plan":
                return generate_action_plan(
                    disease_name=args.get("disease_name") or self._disease_name(),
                    disease_info=self.state.get("disease_info"),
                    kb_results=self.state.get("kb"),
                    weather_data=self.state.get("weather"),
                )
        except Exception as exc:  # keep the loop alive on any tool error
            return {"error": str(exc)}

        return {"error": f"Unknown tool: {name}"}

    def _disease_name(self):
        det = self.state.get("detection") or {}
        info = self.state.get("disease_info") or {}
        return det.get("disease_name") or info.get("name") or "the detected disease"


def _jsonable(value):
    """Guarantee a JSON-serialisable payload for the tool message content."""
    return json.loads(json.dumps(value, default=str))
