"""Fine-tune the NLI cross-encoder on financial claim/evidence pairs (requirement C, optional 2nd fine-tune).

    python scripts/train_nli.py              # full fine-tune of DeBERTa-v3-small
    python scripts/train_nli.py --lora       # parameter-efficient (LoRA r=8 on attention projections)

Silver training pairs are built automatically from extracted text claims:
  premise   = the real sentence from a filing
  entail    = a templated restatement of the claim ("JPMorgan Chase net income for fiscal 2024 was $58.47 billion")
  contradict= same statement with the value perturbed (±8..40%) or the fiscal year shifted
  neutral   = statement about a metric that the sentence does not mention
Split BY COMPANY (last 2 tickers held out) to avoid leakage. If eval/nli_test.jsonl exists
(hand-labelled {premise, hypothesis, label}), it is used as the main test set.
"""
import json
import random
import time

from _common import ROOT, base_parser, cfg_from, write_json

from finvest.models.nli import LexicalNLI, NLIModel
from finvest.store import Store
from finvest.text_utils import DISPLAY, METRICS, fmt_value

LABELS = ["entailment", "neutral", "contradiction"]


def period(fy, fp):
    return f"fiscal {fy}" if fp in (None, "FY") else f"{fp} of fiscal {fy}"


def build_pairs(store: Store, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = store.q("SELECT * FROM claims WHERE origin='text' AND fiscal_year IS NOT NULL")
    pairs = []
    for r in rows:
        name = DISPLAY.get(r["entity"], r["entity"])
        m = r["metric"].replace("_", " ")
        sc = "" if r["scope"] == "total" else f" {r['scope'].split(':')[1]}"
        good = f"{name}{sc} {m} for {period(r['fiscal_year'], r['fiscal_period'])} was {fmt_value(r['value'], r['unit'])}."
        pairs.append({"premise": r["sentence"], "hypothesis": good, "label": "entailment", "company": r["entity"]})
        if rng.random() < 0.5:
            f = rng.choice([-1, 1]) * rng.uniform(0.08, 0.4)
            bad = good.replace(fmt_value(r["value"], r["unit"]), fmt_value(r["value"] * (1 + f), r["unit"]))
        else:
            bad = good.replace(f"fiscal {r['fiscal_year']}", f"fiscal {r['fiscal_year'] + rng.choice([-2, -1, 1])}")
        pairs.append({"premise": r["sentence"], "hypothesis": bad, "label": "contradiction", "company": r["entity"]})
        other = rng.choice([x for x in METRICS if x != r["metric"] and METRICS[x]["phrases"][-1] not in r["sentence"].lower()])
        neu = f"{name} {other.replace('_', ' ')} for {period(r['fiscal_year'], r['fiscal_period'])} was {fmt_value(r['value'], r['unit'])}."
        pairs.append({"premise": r["sentence"], "hypothesis": neu, "label": "neutral", "company": r["entity"]})
    rng.shuffle(pairs)
    return pairs


def evaluate(model, rows):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    if not rows:
        return {}
    t0 = time.perf_counter()
    probs = model.predict([(r["premise"], r["hypothesis"]) for r in rows])
    ms = 1000 * (time.perf_counter() - t0) / len(rows)
    pred = [max(p, key=p.get) for p in probs]
    gold = [r["label"] for r in rows]
    gb = [g == "entailment" for g in gold]
    pb = [p == "entailment" for p in pred]
    return {"n": len(rows), "accuracy": accuracy_score(gold, pred), "macro_f1": f1_score(gold, pred, average="macro"),
            "supported_precision": precision_score(gb, pb, zero_division=0),
            "supported_recall": recall_score(gb, pb, zero_division=0), "latency_ms_per_pair": round(ms, 2)}


def finetune(base: str, train: list[dict], out_dir, lora: bool, epochs: int = 2, lr: float = 2e-5, seed: int = 42):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(base)
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    l2i = {name: next(i for i, l in id2label.items() if l.startswith(name[:5])) for name in LABELS}
    if lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16, lora_dropout=0.1,
                                                 target_modules=["query_proj", "value_proj"]))
        model.print_trainable_parameters()
        lr = 2e-4
    model.to(device)

    def collate(b):
        enc = tok([x["premise"] for x in b], [x["hypothesis"] for x in b], padding=True, truncation=True,
                  max_length=256, return_tensors="pt")
        enc["labels"] = torch.tensor([l2i[x["label"]] for x in b])
        return enc

    dl = DataLoader(train, batch_size=16, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * epochs * len(dl)), epochs * len(dl))
    t0 = time.time()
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
        print(f"[nli] epoch {ep + 1} loss={tot / len(dl):.4f}")
    if lora:
        model = model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    return {"seconds": round(time.time() - t0, 1), "device": device, "lora": lora, "n_train": len(train)}


def main():
    p = base_parser(__doc__)
    p.add_argument("--lora", action="store_true")
    p.add_argument("--epochs", type=int, default=1)          # CPU default; use 2 on a GPU
    p.add_argument("--max-train", type=int, default=800)     # CPU default; use 3000 on a GPU
    a = p.parse_args()
    cfg = cfg_from(a)
    store = Store(cfg.path("paths.db"))
    pairs = build_pairs(store, cfg["seed"])
    comps = sorted({x["company"] for x in pairs})
    held = set(comps[-2:])
    train = [x for x in pairs if x["company"] not in held][:a.max_train]
    test_silver = [x for x in pairs if x["company"] in held][:1500]
    test_file = ROOT / "eval" / "nli_test.jsonl"
    test_gold = [json.loads(l) for l in test_file.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if test_file.exists() else []
    print(f"[nli] train={len(train)} silver_test={len(test_silver)} (held-out {held}) gold_test={len(test_gold)}")

    res = {"lexical_baseline": {"silver": evaluate(LexicalNLI(), test_silver), "gold": evaluate(LexicalNLI(), test_gold)}}
    pre = NLIModel(cfg.get_path("models.nli_model"))
    res["pretrained"] = {"silver": evaluate(pre, test_silver), "gold": evaluate(pre, test_gold)}
    out_dir = cfg.path("models.nli_finetuned_dir")
    res["training"] = finetune(cfg.get_path("models.nli_model"), train, out_dir, a.lora, a.epochs, seed=cfg["seed"])
    ft = NLIModel(str(out_dir))
    res["finetuned"] = {"silver": evaluate(ft, test_silver), "gold": evaluate(ft, test_gold)}
    for k in ("lexical_baseline", "pretrained", "finetuned"):
        print(k, {s: {m: round(v, 3) for m, v in r.items() if isinstance(v, float)} for s, r in res[k].items() if r})
    write_json(ROOT / cfg.get_path("paths.results_dir") / "nli_results.json", res)


if __name__ == "__main__":
    main()
