"""All HTTP routes for LeafLens, grouped in a single blueprint."""
import os
import uuid

from flask import (
    Blueprint, current_app, jsonify, render_template, request, session, url_for,
)
from werkzeug.utils import secure_filename

from . import config

bp = Blueprint("main", __name__)


def _allowed(filename):
    ext = os.path.splitext(filename)[1].lower()
    return ext in current_app.config["ALLOWED_EXTENSIONS"]


@bp.route("/")
def home():
    return render_template("home.html", plants=config.SUPPORTED_PLANTS)


@bp.route("/scan")
def scan():
    return render_template("scan.html")


@bp.route("/market")
def market():
    return render_template("market.html", supplements=current_app.knowledge.all_supplements())


@bp.route("/about")
def about():
    return render_template("about.html")


@bp.route("/diagnose", methods=["POST"])
def diagnose():
    upload = request.files.get("image")
    if not upload or upload.filename == "":
        return render_template("scan.html", error="Please choose an image first."), 400
    if not _allowed(upload.filename):
        return render_template("scan.html", error="Unsupported file type. Use JPG, PNG or WEBP."), 400

    # Store under a unique name so repeated uploads never collide.
    safe = secure_filename(upload.filename)
    filename = f"{uuid.uuid4().hex[:8]}_{safe}"
    save_path = os.path.join(current_app.config["UPLOAD_FOLDER"], filename)
    upload.save(save_path)

    pred = current_app.classifier.predict(save_path)
    kb = current_app.knowledge
    disease = kb.disease(pred.index)

    # Build the alternative-diagnoses list with readable names attached.
    alternatives = [
        {**alt, "name": kb.disease_name(alt["index"])}
        for alt in pred.alternatives
    ]

    advisory, advisory_error = _generate_advisory(disease["name"], pred)

    session["disease_name"] = disease["name"]
    session["disease_index"] = pred.index
    session["chat_history"] = []

    supplement = None if pred.is_background else kb.supplement(pred.index)

    return render_template(
        "result.html",
        prediction=pred,
        disease=disease,
        alternatives=alternatives,
        supplement=supplement,
        uploaded_image=url_for("static", filename=f"uploads/{filename}"),
        advisory=advisory,
        advisory_error=advisory_error,
    )


@bp.route("/chat", methods=["POST"])
def chat():
    advisor = current_app.advisor
    if advisor is None:
        return jsonify(error="AI advisor is not available.", response=""), 503
    if "disease_name" not in session:
        return jsonify(error="Scan a plant first to start a conversation.", response=""), 400

    message = (request.get_json(silent=True) or {}).get("message", "").strip()
    if not message:
        return jsonify(error="Message is empty.", response=""), 400

    history = session.get("chat_history", [])
    try:
        reply = advisor.chat(message, session["disease_name"], history)
    except Exception as exc:  # noqa: BLE001
        current_app.logger.warning("Chat failed: %s", exc)
        return jsonify(error="The advisor is busy. Please try again.", response=""), 500

    history += [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    session["chat_history"] = history[-12:]
    session.modified = True
    return jsonify(error="", response=reply)


def _generate_advisory(disease_name, prediction):
    """Return (advisory_text, error_message); only one is ever non-empty."""
    advisor = current_app.advisor
    if advisor is None or prediction.is_background:
        return "", ""
    try:
        return advisor.initial_advisory(disease_name, prediction.index), ""
    except Exception as exc:  # noqa: BLE001
        current_app.logger.warning("Advisory failed: %s", exc)
        return "", "AI advisory is unavailable right now."
