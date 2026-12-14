"""Natural language inference (entailment / neutral / contradiction) with a cross-encoder.

Cross-encoder = premise and hypothesis are fed *jointly* through the transformer
([CLS] premise [SEP] hypothesis [SEP]), so every token can attend to every token of the other text.
This is slower than a bi-encoder but much more accurate for fine-grained support checks, which is
why it is used for verification (few pairs) while bi-encoders are used for retrieval (many pairs).
Default: cross-encoder/nli-deberta-v3-small (trained on SNLI+MultiNLI). A domain fine-tuned
version (scripts/train_nli.py, LoRA) is loaded automatically if present.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


class NLIModel:
    def __init__(self, model_name_or_dir: str, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name_or_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_dir).to(self.device).eval()
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.idx = {name: next(i for i, l in id2label.items() if l.startswith(name[:5]))
                    for name in ("entailment", "neutral", "contradiction")}
        self.name = str(model_name_or_dir)

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> list[dict[str, float]]:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                b = pairs[i:i + batch_size]
                enc = self.tok([p for p, _ in b], [h for _, h in b], padding=True, truncation=True,
                               max_length=320, return_tensors="pt").to(self.device)
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy()
                out += [{n: float(p[j]) for n, j in self.idx.items()} for p in probs]
        return out


def load_nli(cfg) -> Optional[NLIModel]:
    ft = cfg.path("models.nli_finetuned_dir")
    try:
        if (ft / "config.json").exists():
            return NLIModel(str(ft))
        return NLIModel(cfg.get_path("models.nli_model"))
    except Exception as e:  # pragma: no cover
        print(f"[nli] unavailable ({e.__class__.__name__}: {e}); verification falls back to numeric/lexical checks")
        return None


class LexicalNLI:
    """Baseline: token-overlap 'entailment' + numeric mismatch 'contradiction'."""
    name = "lexical_overlap_baseline"

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 0) -> list[dict[str, float]]:
        from ..text_utils import numbers_in, tokenize, values_match

        out = []
        for prem, hyp in pairs:
            ht, pt = set(tokenize(hyp)), set(tokenize(prem))
            overlap = len(ht & pt) / max(1, len(ht))
            hn, pn = numbers_in(hyp), numbers_in(prem)
            num_ok = all(any(values_match(a, b, 0.01) for b in pn) for a in hn) if hn else True
            if hn and pn and not num_ok and overlap > 0.5:
                out.append({"entailment": 0.1, "neutral": 0.2, "contradiction": 0.7})
            else:
                e = overlap if num_ok else overlap * 0.3
                out.append({"entailment": e, "neutral": 1 - e, "contradiction": 0.0})
        return out
