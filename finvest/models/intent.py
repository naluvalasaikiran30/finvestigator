"""Query-intent classification: fine-tuned DistilBERT vs. TF-IDF+LogReg vs. keyword-rule baseline.

Architecture justification (report): intent detection on short queries needs contextual word
meaning ("higher" in a comparison vs. "higher risk"), which a bag-of-words model cannot capture.
DistilBERT (66M params, 6 layers) keeps ~97% of BERT-base quality at 60% of the cost and fine-tunes
in ~1 minute on a consumer RTX GPU. The [CLS] representation feeds a linear softmax layer over
6 intents; we fine-tune all weights with AdamW (lr 5e-5, 4 epochs, linear warm-up/decay).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..retrieval.query_analysis import INTENTS, analyze, rule_intent_scores


def load_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


# --------------------------------------------------------------------------- baselines
class RuleIntent:
    name = "keyword_rules"

    def predict_proba(self, q: str) -> dict[str, float]:
        return rule_intent_scores(analyze(q))


class TfidfIntent:
    name = "tfidf_logreg"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        self.pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                  LogisticRegression(max_iter=2000, C=5.0))

    def fit(self, texts, labels):
        self.pipe.fit(texts, labels)
        return self

    def predict_proba(self, q: str) -> dict[str, float]:
        p = self.pipe.predict_proba([q])[0]
        return {c: float(v) for c, v in zip(self.pipe.classes_, p)}


# --------------------------------------------------------------------------- transformer
class TransformerIntent:
    name = "distilbert_finetuned"

    def __init__(self, model_dir: str | Path, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    def predict_proba(self, q: str) -> dict[str, float]:
        with self.torch.no_grad():
            enc = self.tok([q], return_tensors="pt", truncation=True, max_length=64).to(self.device)
            p = self.torch.softmax(self.model(**enc).logits, dim=-1)[0].cpu().numpy()
        return {l: float(v) for l, v in zip(self.labels, p)}


def train_transformer(train: list[dict], val: list[dict], out_dir: str | Path, base: str = "distilbert-base-uncased",
                      epochs: int = 4, lr: float = 5e-5, batch_size: int = 32, seed: int = 42) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    l2i = {l: i for i, l in enumerate(INTENTS)}
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(INTENTS), id2label=dict(enumerate(INTENTS)), label2id=l2i).to(device)

    def collate(batch):
        enc = tok([b["text"] for b in batch], padding=True, truncation=True, max_length=64, return_tensors="pt")
        enc["labels"] = torch.tensor([l2i[b["intent"]] for b in batch])
        return enc

    dl = DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(dl)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    t0 = time.time()
    history = []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item()
        model.eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, len(val), 64):
                b = collate(val[i:i + 64])
                b = {k: v.to(device) for k, v in b.items()}
                correct += (model(**b).logits.argmax(-1) == b["labels"]).sum().item()
        history.append({"epoch": ep + 1, "train_loss": tot / len(dl), "val_acc": correct / max(1, len(val))})
        print(f"[intent] epoch {ep + 1}: loss={tot / len(dl):.4f} val_acc={history[-1]['val_acc']:.3f}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    return {"train_seconds": round(time.time() - t0, 1), "device": device, "history": history,
            "n_params": sum(p.numel() for p in model.parameters())}


def evaluate(model, rows: list[dict]) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    if not rows:
        return {}
    t0 = time.perf_counter()
    preds = [max((p := model.predict_proba(r["text"])), key=p.get) for r in rows]
    ms = 1000 * (time.perf_counter() - t0) / len(rows)
    gold = [r["intent"] for r in rows]
    return {"accuracy": accuracy_score(gold, preds), "macro_f1": f1_score(gold, preds, average="macro"),
            "latency_ms_per_query": round(ms, 2), "n": len(rows),
            "report": classification_report(gold, preds, output_dict=True, zero_division=0),
            "errors": [{"text": r["text"], "gold": g, "pred": p} for r, g, p in zip(rows, gold, preds) if g != p][:30]}


def load_intent_model(cfg) -> Optional[object]:
    d = cfg.path("models.intent_model_dir")
    if (d / "config.json").exists():
        try:
            return TransformerIntent(d)
        except Exception as e:  # pragma: no cover
            print(f"[intent] could not load fine-tuned model: {e}")
    return None
