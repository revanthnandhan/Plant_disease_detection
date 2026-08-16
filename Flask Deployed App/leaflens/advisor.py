"""Gemini-powered agricultural advisor with a small FAISS retrieval layer.

On first use it embeds every disease document and caches the index to disk, so
subsequent startups are instant. All Gemini calls are isolated here.
"""
import os
import pickle

import faiss
import numpy as np
import pandas as pd
import google.generativeai as genai

from . import config

GEMINI_MODEL = "models/gemini-flash-latest"
EMBED_MODEL = "models/gemini-embedding-001"
TOP_K = 3

_INDEX_PATH = config.CACHE_DIR / "disease_index.faiss"
_META_PATH = config.CACHE_DIR / "disease_meta.pkl"


def _document(disease_row, supplement_row):
    return (
        f"Disease: {disease_row['disease_name']}\n"
        f"Description: {disease_row['description']}\n"
        f"Prevention Steps: {disease_row['Possible Steps']}\n"
        f"Recommended Supplement: {supplement_row['supplement name']}\n"
    )


class Advisor:
    """Retrieval-augmented advisor. Lazily builds its index on construction."""

    def __init__(self):
        self._configure()
        self.index, self.documents = self._load_or_build_index()

    @staticmethod
    def _configure():
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY is not set.")
        genai.configure(api_key=api_key)

    def _load_or_build_index(self):
        if _INDEX_PATH.exists() and _META_PATH.exists():
            index = faiss.read_index(str(_INDEX_PATH))
            with open(_META_PATH, "rb") as f:
                return index, pickle.load(f)
        return self._build_index()

    def _build_index(self):
        diseases = pd.read_csv(config.DISEASE_CSV, encoding="cp1252")
        supplements = pd.read_csv(config.SUPPLEMENT_CSV, encoding="cp1252")

        documents, embeddings = [], []
        for i in range(len(diseases)):
            text = _document(diseases.iloc[i], supplements.iloc[i])
            documents.append({"index": i, "name": diseases["disease_name"].iloc[i], "text": text})
            embeddings.append(genai.embed_content(model=EMBED_MODEL, content=text)["embedding"])

        matrix = np.array(embeddings, dtype="float32")
        index = faiss.IndexFlatL2(matrix.shape[1])
        index.add(matrix)

        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(_INDEX_PATH))
        with open(_META_PATH, "wb") as f:
            pickle.dump(documents, f)
        return index, documents

    def _retrieve(self, query, top_k=TOP_K):
        vec = np.array([genai.embed_content(model=EMBED_MODEL, content=query)["embedding"]], dtype="float32")
        _, idx = self.index.search(vec, top_k)
        hits = [self.documents[i] for i in idx[0] if i < len(self.documents)]
        return "\n\n---\n\n".join(d["text"] for d in hits)

    def initial_advisory(self, disease_name, disease_index):
        context = self._retrieve(self.documents[disease_index]["text"])
        prompt = f"""You are an expert agricultural advisor helping smallholder farmers.
A plant disease has been detected by an AI image classifier.

DETECTED DISEASE: {disease_name}

KNOWLEDGE BASE:
{context}

Based on this information, provide a practical advisory with exactly these four sections:

IMMEDIATE ACTIONS
(2-3 bullet points: what the farmer should do today)

TREATMENT PLAN
(numbered steps with specific product or method names)

PREVENTION FOR NEXT SEASON
(2-3 bullet points)

WARNING SIGNS
(what to watch for over the next 2 weeks)

Keep language simple and actionable. Do not use markdown symbols like ** or ##. Use plain text only."""
        return genai.GenerativeModel(GEMINI_MODEL).generate_content(prompt).text

    def chat(self, user_message, disease_name, history):
        context = self._retrieve(f"{disease_name}: {user_message}", top_k=2)
        transcript = "".join(
            f"{'Farmer' if t['role'] == 'user' else 'Advisor'}: {t['content']}\n"
            for t in history[-6:]
        )
        prompt = f"""You are an expert agricultural advisor. The farmer's plant has been diagnosed with: {disease_name}

RELEVANT KNOWLEDGE:
{context}

CONVERSATION HISTORY:
{transcript}Farmer: {user_message}

Respond as the Advisor. Be concise (3-5 sentences), practical, and friendly.
If the question is unrelated to plants or agriculture, politely redirect the farmer.
Do not use markdown. Use plain text only."""
        return genai.GenerativeModel(GEMINI_MODEL).generate_content(prompt).text
