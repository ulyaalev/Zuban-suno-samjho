"""Real ML models trained on data, from scratch, stdlib only.

Two TF-IDF + multinomial logistic-regression classifiers (gradient
descent): URGENCY (emergency/urgent/normal) and CONTEXT (hospital,
pharmacy, bank, market, transport, job, greetings, emergency).
No pip installs — runs on MSYS2 Python.

    python train_model.py   # trains on data/training.csv -> model/model.json
"""
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from core import normalize

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "training.csv"
MODEL_PATH = BASE / "model" / "model.json"


def tokens(text):
    words = normalize(text).split()
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


class TfidfLogReg:
    def __init__(self):
        self.labels, self.vocab, self.idf = [], {}, []
        self.weights, self.bias = [], []

    def _fit_vocab(self, docs):
        df = Counter()
        for doc in docs:
            df.update(set(tokens(doc)))
        vocab = sorted(w for w, c in df.items() if c >= 2)
        self.vocab = {w: i for i, w in enumerate(vocab)}
        n = len(docs)
        self.idf = [math.log((1 + n) / (1 + df[w])) + 1 for w in vocab]

    def _features(self, text):
        counts = Counter(t for t in tokens(text) if t in self.vocab)
        vec = {self.vocab[t]: (1 + math.log(c)) * self.idf[self.vocab[t]]
               for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {i: v / norm for i, v in vec.items()}

    def fit(self, texts, labels, epochs=150, lr=0.5, l2=1e-4):
        self.labels = sorted(set(labels))
        self._fit_vocab(texts)
        X = [self._features(t) for t in texts]
        y = [self.labels.index(label) for label in labels]
        k, d = len(self.labels), len(self.vocab)
        self.weights = [[0.0] * d for _ in range(k)]
        self.bias = [0.0] * k
        rng = random.Random(42)
        order = list(range(len(X)))
        for epoch in range(epochs):
            rng.shuffle(order)
            step = lr / (1 + epoch * 0.02)
            for i in order:
                probs = self._softmax(X[i])
                for c in range(k):
                    grad = probs[c] - (1.0 if c == y[i] else 0.0)
                    if abs(grad) < 1e-9:
                        continue
                    w = self.weights[c]
                    for j, v in X[i].items():
                        w[j] -= step * (grad * v + l2 * w[j])
                    self.bias[c] -= step * grad
        return self

    def _softmax(self, feats):
        scores = [self.bias[c] + sum(self.weights[c][j] * v
                                     for j, v in feats.items())
                  for c in range(len(self.labels))]
        top = max(scores)
        exps = [math.exp(s - top) for s in scores]
        total = sum(exps)
        return [e / total for e in exps]

    def predict(self, text):
        feats = self._features(text)
        probs = self._softmax(feats)
        ranked = sorted(zip(self.labels, probs), key=lambda p: -p[1])
        label, prob = ranked[0]
        c = self.labels.index(label)
        inv = {i: w for w, i in self.vocab.items()}
        contrib = sorted(((inv[j], self.weights[c][j] * v)
                          for j, v in feats.items()), key=lambda p: -p[1])
        return {"label": label, "confidence": round(prob * 100, 1),
                "probabilities": {l: round(p * 100, 1) for l, p in ranked},
                "supporting_words": [w for w, s in contrib if s > 0][:5]}

    def accuracy(self, texts, labels):
        return (sum(self.predict(t)["label"] == l
                    for t, l in zip(texts, labels)) / len(texts)
                if texts else 0.0)

    def to_dict(self):
        return {"labels": self.labels, "vocab": self.vocab, "idf": self.idf,
                "weights": self.weights, "bias": self.bias}

    @classmethod
    def from_dict(cls, data):
        model = cls()
        model.labels, model.vocab, model.idf = (
            data["labels"], data["vocab"], data["idf"])
        model.weights, model.bias = data["weights"], data["bias"]
        return model


class AwazModels:
    """Urgency + context models with honest held-out metrics."""

    def __init__(self, urgency=None, context=None, metrics=None):
        self.urgency, self.context = urgency, context
        self.metrics = metrics or {}

    def predict(self, text):
        return {"urgency": self.urgency.predict(text),
                "context": self.context.predict(text)}

    def save(self, path=MODEL_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"urgency": self.urgency.to_dict(),
             "context": self.context.to_dict(), "metrics": self.metrics},
            ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path=MODEL_PATH):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(TfidfLogReg.from_dict(data["urgency"]),
                   TfidfLogReg.from_dict(data["context"]),
                   data.get("metrics", {}))


def load_dataset(path=DATA_PATH):
    with Path(path).open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows


def train_and_evaluate():
    rows = load_dataset()
    texts = [r["text"] for r in rows]
    groups = [r["group"] for r in rows]
    # group split: variants of one base phrase never in both train+test
    rng = random.Random(7)
    group_context = {}
    for r in rows:
        group_context[r["group"]] = r["context"]
    by_context = defaultdict(list)
    for group, context in group_context.items():
        by_context[context].append(group)
    test_groups = set()
    for group_list in by_context.values():
        rng.shuffle(group_list)
        test_groups.update(group_list[:max(1, int(len(group_list) * 0.2))])
    train_idx = [i for i, g in enumerate(groups) if g not in test_groups]
    test_idx = [i for i, g in enumerate(groups) if g in test_groups]
    metrics = {"dataset_rows": len(rows), "train_rows": len(train_idx),
               "test_rows": len(test_idx),
               "data_note": "Synthetic labelled phrases (data/training.csv); "
                            "replace with consented native-speaker data."}
    shipped = {}
    for task in ("urgency", "context"):
        labels = [r[task] for r in rows]
        eval_model = TfidfLogReg().fit([texts[i] for i in train_idx],
                                       [labels[i] for i in train_idx])
        metrics[f"{task}_test_accuracy"] = round(
            eval_model.accuracy([texts[i] for i in test_idx],
                                [labels[i] for i in test_idx]) * 100, 1)
        metrics[f"{task}_features"] = len(eval_model.vocab)
        shipped[task] = TfidfLogReg().fit(texts, labels)  # all data
    models = AwazModels(shipped["urgency"], shipped["context"], metrics)
    models.save()
    return models
