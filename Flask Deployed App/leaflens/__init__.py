"""LeafLens application factory.

Builds the Flask app, wires up the heavy services (CNN classifier, knowledge
base, and AI advisor) once at startup, and registers the routes blueprint.
"""
import os
from pathlib import Path

# torch and faiss each bundle an OpenMP runtime; on Windows the two collide on
# import. Allow the duplicate so both can coexist. Must run before either loads.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from flask import Flask

from .config import Config
from .classifier import Classifier
from .knowledge import KnowledgeBase


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)

    # Services loaded once and shared across requests.
    app.classifier = Classifier()
    app.knowledge = KnowledgeBase()
    app.advisor = _try_load_advisor()

    from .routes import bp
    app.register_blueprint(bp)
    return app


def _try_load_advisor():
    """The advisor needs a Gemini key; degrade gracefully if it is missing."""
    try:
        from .advisor import Advisor
        return Advisor()
    except Exception as exc:  # noqa: BLE001 - any failure means "no advisor"
        print(f"[LeafLens] AI advisor disabled: {exc}")
        return None
