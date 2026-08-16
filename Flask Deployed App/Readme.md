# LeafLens 🌿

Plant disease detection from a single leaf photo — with an AI treatment advisor.

Upload (or snap) a picture of a leaf and LeafLens identifies the disease across
**39 conditions and 14 crops**, scores its confidence, explains what's going on,
and generates a practical, season-aware treatment plan you can chat with.

## How it works

1. **Capture** — drag in a photo or use your camera.
2. **Diagnose** — a PyTorch CNN classifies the leaf and shows confidence + alternatives.
3. **Treat** — a Gemini-powered, retrieval-augmented advisor produces a four-part plan,
   plus matched remedy/fertilizer recommendations and a live Q&A chat.

## Project layout

```
Flask Deployed App/
├── run.py                # entry point (python run.py)
├── requirements.txt
├── data/                 # model weights + disease/supplement CSVs
│   ├── plant_disease_model_1_latest.pt
│   ├── disease_info.csv
│   └── supplement_info.csv
└── leaflens/             # application package
    ├── __init__.py       # app factory (create_app)
    ├── config.py         # paths + constants
    ├── classifier.py     # CNN architecture + inference
    ├── knowledge.py      # disease/supplement lookups
    ├── advisor.py        # Gemini + FAISS retrieval advisor
    ├── routes.py         # all HTTP routes (blueprint)
    ├── static/           # css, js, uploads
    └── templates/        # home, scan, result, market, about
```

## Setup

```bash
# from the repo root
python -m venv venv
venv/Scripts/activate            # Windows
pip install -r "Flask Deployed App/requirements.txt"
```

Create `Flask Deployed App/.env`:

```
GEMINI_API_KEY=your_key_here
FLASK_SECRET_KEY=any_random_string
```

> The AI advisor and chat need `GEMINI_API_KEY`. Without it the app still runs —
> classification works, the advisory simply degrades gracefully.

The model weights (`plant_disease_model_1_latest.pt`, ~200 MB) live in `data/`.

## Run

```bash
cd "Flask Deployed App"
python run.py
```

Then open http://localhost:5000.

## Tech

Flask · PyTorch · Google Gemini · FAISS · hand-built CSS (no UI framework).
