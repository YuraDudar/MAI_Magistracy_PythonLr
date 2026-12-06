"""Сверяет парные прогнозы и измеряет локальную стоимость вывода."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from school_lab.config import load_similarity_config
from school_lab.experiment import SEED, load_corpus, run_experiment
from school_lab.pair_model import ReviewClassifier, pair_vector
from school_lab.parsing import load_assignments
from school_lab.similarity import TfidfCosine, TokenJaccard


def compare(reference: dict[str, Any], final: dict[str, Any]) -> dict[str, Any]:
    for key in ("seed", "split", "config", "corpus_version"):
        if reference[key] != final[key]:
            raise ValueError(f"Изменилась основа сравнения: {key}")
    methods = {}
    for name, old in reference["methods"].items():
        before = reference["predictions"][name]
        after = final["predictions"][name]
        for left, right in zip(before, after, strict=True):
            if any(left[k] != right[k] for k in ("left_id", "right_id", "label", "template_only")):
                raise ValueError("Изменились пары или метки")
        current = final["methods"][name]["eval"]
        delta = {k: round(current[k] - old["eval"][k], 5) for k in current}
        methods[name] = {
            "reference": old["eval"],
            "final": current,
            "delta": delta,
            "changed_decisions": sum(
                left["review_required"] != right["review_required"]
                for left, right in zip(before, after, strict=True)
            ),
            "threshold": final["methods"][name]["threshold"],
            "regression": any(delta[k] < 0 for k in ("precision", "recall", "f1")),
        }
    return methods


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/lab4_canary.json"))
    args = parser.parse_args()
    root = Path("data/lab2")
    cfg = load_similarity_config(Path("configs/similarity.toml"))
    assignments = {a.assignment_id: a for a in load_assignments(Path("data/assignments.json"))}
    reference = json.loads(Path("reports/lab2_experiment.json").read_text(encoding="utf-8"))
    final = run_experiment(cfg, assignments, root, seed=SEED, rounds=reference["bootstrap_rounds"])
    methods = compare(reference, final)
    corpus = load_corpus(root, assignments, cfg)
    features = {f.submission_id: f for f in corpus.all_features()}
    tfidf = TfidfCosine(corpus.features["tune"])
    train = [
        (v, p.derivation_relation)
        for p in corpus.pairs["tune"]
        if (v := pair_vector(features[p.left_id], features[p.right_id], tfidf)) is not None
    ]
    classifier = ReviewClassifier(SEED)
    classifier.fit([v for v, _ in train], [y for _, y in train])
    pairs = [(features[p.left_id], features[p.right_id]) for p in corpus.pairs["eval"]]
    for name, method in (("token_jaccard", TokenJaccard()), ("tfidf_cosine", tfidf), ("logreg", None)):
        times = []
        for _ in range(7):
            start = perf_counter()
            if method is None:
                classifier.scores([pair_vector(a, b, tfidf) for a, b in pairs])
            else:
                [method.score(a, b) for a, b in pairs]
            times.append(round((perf_counter() - start) * 1000, 4))
        methods[name]["batch_ms"] = times
        methods[name]["median_ms"] = median(times)
    result = {
        "seed": SEED,
        "schema": final["methods"]["logreg"]["feature_schema"],
        "reference_commit": reference["environment"]["git_commit"],
        "split": final["split"],
        "methods": methods,
        "sha256": {str(p): sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*"))},
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if any(m["regression"] for m in methods.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
