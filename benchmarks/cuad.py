"""Clause-type benchmark on CUAD v1, using its official contract-level split.

Task: given a clause a lawyer highlighted, is it mainly a permission (0), an
obligation (1) or a prohibition (2)?

CUAD does not contain these labels. TYPE maps 20 of its 41 clause categories to
them. That mapping is our own reading and has not been reviewed by a lawyer.

    git clone https://github.com/TheAtticusProject/cuad
    unzip cuad/data.zip -d cuad_data
    pip install -e ".[benchmark]"
    python benchmarks/cuad.py cuad_data
"""

import argparse
import json
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from diffddl import TrainableDDLReasoner

HERE = Path(__file__).parent
FACTS = json.loads((HERE / "clause_facts.json").read_text(encoding="utf-8"))
IDS = [f["id"] for f in FACTS]
# re.ASCII keeps \b and \w identical to JavaScript, which the demo runs on.
PATTERNS = [re.compile(f["pattern"], re.I | re.ASCII) for f in FACTS]

PERMISSION, OBLIGATION, PROHIBITION = 0, 1, 2
TYPE = {
    "License Grant": PERMISSION,
    "Termination For Convenience": PERMISSION,
    "Audit Rights": PERMISSION,
    "Irrevocable Or Perpetual License": PERMISSION,
    "Affiliate License-Licensee": PERMISSION,
    "Affiliate License-Licensor": PERMISSION,
    "Unlimited/All-You-Can-Eat-License": PERMISSION,
    "Insurance": OBLIGATION,
    "Minimum Commitment": OBLIGATION,
    "Revenue/Profit Sharing": OBLIGATION,
    "Post-Termination Services": OBLIGATION,
    "Ip Ownership Assignment": OBLIGATION,
    "Source Code Escrow": OBLIGATION,
    "Anti-Assignment": PROHIBITION,
    "Non-Compete": PROHIBITION,
    "No-Solicit Of Customers": PROHIBITION,
    "No-Solicit Of Employees": PROHIBITION,
    "Non-Disparagement": PROHIBITION,
    "Covenant Not To Sue": PROHIBITION,
    "Non-Transferable License": PROHIBITION,
}

# Chosen by 5-fold cross-validation on the training contracts only.
RULES, MAX_FACTS, SPARSITY = 12, 6, 2e-4
SEEDS = 5


def load(path):
    """Unique clauses of at least 30 characters that map to a single type."""
    types, contract = defaultdict(set), {}
    for doc in json.loads(Path(path).read_text(encoding="utf-8"))["data"]:
        for qa in doc["paragraphs"][0]["qas"]:
            category = re.sub(r"_\d+$", "", qa["id"].split("__")[-1])
            if category not in TYPE:
                continue
            for answer in qa["answers"]:
                text = re.sub(r"\s+", " ", answer["text"]).strip()
                if len(text) >= 30:
                    types[text].add(TYPE[category])
                    contract.setdefault(text, doc["title"])
    texts = [t for t in types if len(types[t]) == 1]
    return (
        texts,
        np.array([min(types[t]) for t in texts]),
        np.array([contract[t] for t in texts]),
        len(types) - len(texts),
    )


def to_facts(texts):
    return np.array([[bool(p.search(t)) for p in PATTERNS] for t in texts], dtype=np.float32)


def keyword_baseline(facts):
    """A fixed if-then policy: prohibition words, then permission words, else obligation."""
    has = lambda *names: facts[:, [IDS.index(n) for n in names]].any(axis=1)
    out = np.full(len(facts), OBLIGATION)
    out[has("may", "right_to", "hereby_grants", "entitled")] = PERMISSION
    out[has("shall_not", "agrees_not", "neither_nor", "no_party", "without_consent")] = PROHIBITION
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    parser.add_argument("--demo-rules", type=Path, help="also write the first model's rules for the demo page")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)

    train, y_train, g_train, mixed_train = load(args.data / "train_separate_questions.json")
    test, y_test, g_test, mixed_test = load(args.data / "test.json")
    assert not set(g_train) & set(g_test), "a contract appears in both splits"
    seen = set(train)
    new = np.array([t not in seen for t in test])
    test, y_test, g_test = [t for t in test if t not in seen], y_test[new], g_test[new]
    x_train, x_test = to_facts(train), to_facts(test)

    def logistic(a, b):
        folds = list(GroupKFold(5).split(a, y_train, g_train))
        grid = GridSearchCV(LogisticRegression(max_iter=3000), {"C": [0.1, 0.3, 1, 3, 10]}, cv=folds, scoring="f1_macro")
        return grid.fit(a, y_train).predict(b)

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    words = tfidf.fit_transform(train)
    runs = {
        "Always the commonest type": [np.full(len(test), np.bincount(y_train).argmax())],
        "Fixed keyword rules": [keyword_baseline(x_test)],
        "DiffDDL": [],
        "Logistic regression, same facts": [logistic(x_train, x_test)],
        "Logistic regression, full text": [logistic(words, tfidf.transform(test))],
    }
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        model = TrainableDDLReasoner(len(FACTS), RULES).fit(
            torch.tensor(x_train), torch.tensor(y_train), sparsity=SPARSITY, max_facts=MAX_FACTS
        )
        runs["DiffDDL"].append(model(torch.tensor(x_test)).decision.numpy())
        if seed == 0:
            first = model

    # Clauses from one contract resemble each other, so resample whole contracts.
    rng = np.random.default_rng(0)
    contracts = sorted(set(g_test))
    rows = {c: np.where(g_test == c)[0] for c in contracts}
    samples = [np.concatenate([rows[c] for c in rng.choice(contracts, len(contracts))]) for _ in range(1000)]

    results = {}
    for name, predictions in runs.items():
        right = np.mean([p == y_test for p in predictions], axis=0)
        low, high = np.percentile([right[s].mean() for s in samples], [2.5, 97.5])
        results[name] = {
            "accuracy": round(float(right.mean()), 4),
            "ci95": [round(float(low), 4), round(float(high), 4)],
            "macro_f1": round(float(np.mean([f1_score(y_test, p, average="macro") for p in predictions])), 4),
            "accuracy_by_seed": [round(float((p == y_test).mean()), 4) for p in predictions],
        }
        print(f"{name:34s} {right.mean():6.1%}  [{low:.1%}, {high:.1%}]")

    data = {
        "train_clauses": len(train),
        "test_clauses": len(test),
        "test_contracts": len(contracts),
        "test_by_type": np.bincount(y_test).tolist(),
        "dropped_mixed_type": [mixed_train, mixed_test],
        "dropped_test_seen_in_train": int((~new).sum()),
        "test_clauses_with_no_facts": int((x_test.sum(axis=1) == 0).sum()),
        "diffddl_confusion_seed0": confusion_matrix(y_test, runs["DiffDDL"][0]).tolist(),
    }
    print(json.dumps(data, indent=1))
    args.out.write_text(json.dumps({"data": data, "results": results}, indent=1) + "\n")
    if args.demo_rules:
        payload = {"facts": FACTS, "rules": first.reasoner.export_rules(IDS), "accuracy": {k: v["accuracy"] for k, v in results.items()}}
        args.demo_rules.write_text(
            "// Written by benchmarks/cuad.py. Do not edit by hand.\nwindow.DIFFDDL = "
            + json.dumps(payload, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
