"""Thin wrappers over Gemini API (when GEMINI_API_KEY is set) or Ollama. FAKE_MODELS=1 gives an offline stand-in."""
import hashlib, re, httpx, numpy as np
from . import config as C

DIM = 256
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype="float32")
    for w in re.findall(r"[a-z]+", text.lower()):
        if len(w) < 3:
            continue
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    return v


def _gemini_embed(texts: list[str]) -> np.ndarray:
    requests = []
    for t in texts:
        if t.startswith("search_query: "):
            task_type, clean = "RETRIEVAL_QUERY", t[len("search_query: "):]
        elif t.startswith("search_document: "):
            task_type, clean = "RETRIEVAL_DOCUMENT", t[len("search_document: "):]
        else:
            task_type, clean = "RETRIEVAL_DOCUMENT", t
        requests.append({
            "model": f"models/{C.GEMINI_EMBED_MODEL}",
            "content": {"parts": [{"text": clean}]},
            "taskType": task_type,
        })
    r = httpx.post(
        f"{GEMINI_BASE}/{C.GEMINI_EMBED_MODEL}:batchEmbedContents",
        headers={"x-goog-api-key": C.GEMINI_API_KEY},
        json={"requests": requests},
        timeout=120,
    )
    r.raise_for_status()
    return np.array([e["values"] for e in r.json()["embeddings"]], dtype="float32")


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised float32 matrix (n, d)."""
    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    elif C.GEMINI_API_KEY:
        m = _gemini_embed(texts)
    else:
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/embed",
            json={"model": C.EMBED_MODEL, "input": texts},
            timeout=120,
        )
        r.raise_for_status()
        m = np.array(r.json()["embeddings"], dtype="float32")
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def chat(system: str, user: str) -> str:
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]
    if C.GEMINI_API_KEY:
        r = httpx.post(
            f"{GEMINI_BASE}/{C.GEMINI_CHAT_MODEL}:generateContent",
            headers={"x-goog-api-key": C.GEMINI_API_KEY},
            json={
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0.2},
            },
            timeout=180,
        )
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    r = httpx.post(
        f"{C.OLLAMA_URL}/api/chat",
        timeout=180,
        json={
            "model": C.CHAT_MODEL,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()
