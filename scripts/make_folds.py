"""Builds 4 cross-validation folds over the 672 train+val records, for OUT-OF-FOLD extractor predictions.

  python3 scripts/make_folds.py

Why: the reply data must be built from extractor output on records the extractor was NOT trained on (a model's
predictions on its own training data are too good and would make the reply contexts look better than at inference).
A fold holds out whole (scenario, language, phrasing) groups, and the two phrasings of one (scenario, language) go to
DIFFERENT folds, so every training part still contains each scenario in each language, and a held-out record is
always a new phrasing of a known scenario: the same situation as the test set.
Test records are not involved.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
K = 4


def main():
    recs = json.loads((ROOT / "data/sft/split_manifest_v1.json").read_text(encoding="utf-8"))["records"]
    intents = {}
    for line in (ROOT / "data/full/train_extraction_v1.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        intents[e["id"]] = e["label"]["intent"]
    pairs = sorted({(r["scenario"], r["language"]) for r in recs.values()})
    gidx = {p: i for i, p in enumerate(pairs)}
    fold_of = {rid: (gidx[(r["scenario"], r["language"])] + r["phrasing"]) % K for rid, r in recs.items()}
    folds = {}
    for k in range(K):
        held = sorted(i for i, f in fold_of.items() if f == k)
        folds[str(k)] = {"heldout_ids": held, "train_ids": sorted(i for i, f in fold_of.items() if f != k)}
    # checks
    assert sum(len(v["heldout_ids"]) for v in folds.values()) == len(recs) == 672
    for k, v in folds.items():
        assert not set(v["heldout_ids"]) & set(v["train_ids"])
        tr_pairs = {(recs[i]["scenario"], recs[i]["language"]) for i in v["train_ids"]}
        assert tr_pairs == set(pairs), "a (scenario, language) pair is missing from a fold's training part"
        tr_groups = {(recs[i]["scenario"], recs[i]["language"], recs[i]["phrasing"]) for i in v["train_ids"]}
        ho_groups = {(recs[i]["scenario"], recs[i]["language"], recs[i]["phrasing"]) for i in v["heldout_ids"]}
        assert not tr_groups & ho_groups
    summary = {k: {"heldout": len(v["heldout_ids"]), "train": len(v["train_ids"]),
                   "languages": dict(Counter(recs[i]["language"] for i in v["heldout_ids"])),
                   "intents": dict(Counter(intents[i] for i in v["heldout_ids"]))} for k, v in folds.items()}
    (ROOT / "data/sft/folds_v1.json").write_text(json.dumps({"k": K, "rule": "fold = (index of (scenario, language) pair + phrasing) % 4",
                                                              "summary": summary, "folds": folds}, indent=1), encoding="utf-8")
    for k, s in summary.items():
        print(k, s["heldout"], s["train"], s["languages"])


if __name__ == "__main__":
    main()
