"""Optional local LLM (Ollama) for a narrative answer. The structured answer never depends on it.

The narrative is generated ONLY from the verified facts/evidence, and every sentence of it is then
checked by the verifier; unsupported sentences are flagged (not silently kept).
Install: https://ollama.com  then  `ollama pull qwen2.5:3b-instruct`  (or :1.5b for the size experiment).
"""
from __future__ import annotations

import time

import requests

PROMPT = """You are a financial analyst. Answer the QUESTION using ONLY the EVIDENCE.
Rules: cite evidence ids like [E1]; do not add numbers that are not in the evidence; if the evidence
is insufficient, say so. Keep it under 120 words.

QUESTION: {question}

VERIFIED FACTS:
{facts}

EVIDENCE:
{evidence}

ANSWER:"""


def generate(cfg, question: str, facts: list[str], evidence: list[tuple[str, str]],
             model: str | None = None, max_chunks: int | None = None) -> dict:
    max_chunks = max_chunks or cfg.get_path("llm.max_context_chunks", 6)
    ev = evidence[:max_chunks]
    prompt = PROMPT.format(question=question, facts="\n".join(f"- {f}" for f in facts) or "- (none)",
                           evidence="\n\n".join(f"[E{i + 1}] {t[:1500]}" for i, (_, t) in enumerate(ev)))
    t0 = time.perf_counter()
    r = requests.post(cfg.get_path("llm.url"), json={
        "model": model or cfg.get_path("llm.model"), "prompt": prompt, "stream": False,
        "options": {"temperature": 0.0, "num_ctx": 8192,
                    "num_predict": cfg.get_path("llm.max_output_tokens", 250)}},
        timeout=cfg.get_path("llm.timeout_s", 120))
    r.raise_for_status()
    data = r.json()
    return {"text": data.get("response", "").strip(), "latency_s": round(time.perf_counter() - t0, 2),
            "prompt_tokens": data.get("prompt_eval_count"), "output_tokens": data.get("eval_count"),
            "evidence_ids": [cid for cid, _ in ev], "n_chunks": len(ev)}


def unload(cfg, model: str) -> None:
    """Remove the model from Ollama's memory (and with it the prompt cache), then load it again with a tiny
    prompt, so the next measured call pays neither the loading time nor gets a cached prompt prefix."""
    url = cfg.get_path("llm.url")
    try:
        requests.post(url, json={"model": model, "prompt": "", "keep_alive": 0, "stream": False}, timeout=60)
        requests.post(url, json={"model": model, "prompt": "Hello", "stream": False,
                                 "options": {"num_predict": 1}}, timeout=300)
    except requests.RequestException:
        pass
