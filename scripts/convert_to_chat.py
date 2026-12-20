"""Converts the BhashaOps TRAIN data into chat-format SFT files with a train/validation split.

Run from the project root:   python3 scripts/convert_to_chat.py

Reads only train_*_v1.jsonl (the test files are never opened here). Writes to data/sft/:
  train_extraction_chat_v1.jsonl   val_extraction_chat_v1.jsonl
  train_response_chat_v1.jsonl     val_response_chat_v1.jsonl
  split_manifest_v1.json           (id -> split, scenario, language, phrasing; the group definition)

Prompts are imported from eval_lib, so training prompts are identical to the evaluation prompts.
The assistant text is copied unchanged from the source records (label JSON / reply), so no new
information is introduced.

Validation split = held-out PHRASINGS. Every train record comes from (scenario, language, phrasing),
and a random record split would put near-identical sentences on both sides. So whole
(scenario, language, phrasing) groups are held out: for each of the 56 scenarios exactly one group
(language rotates bn/en/banglish, phrasing alternates 0/1), which gives 112 validation records.
Every scenario still appears in train in all three languages.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib as E
import gen_full_dataset as G
import validate_dataset as V
from gen_lib import LANGS

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data/full"
OUT = ROOT / "data/sft"
FORMAT_VERSION = "chat_v1"


def recover_groups(train_ext):
    """Replays the (deterministic) generator to find which scenario / language / phrasing made each train record."""
    index = {}
    for sc in G.SCENARIOS:
        for lang in LANGS:
            for i in range(G.TRAIN_PER):
                for attempt in range(60):
                    ext, _ = G.make_candidate(sc, lang, "train", i, attempt)
                    index.setdefault(ext["message"].lower(), (sc["id"], sc["intent"], lang, i % 2))
    groups = {}
    for e in train_ext:
        hit = index.get(e["message"].lower())
        if hit is None:
            raise RuntimeError(f"could not recover scenario for {e['id']}")
        if hit[1] != e["label"]["intent"] or hit[2] != e["label"]["language"]:
            raise RuntimeError(f"recovered group disagrees with labels for {e['id']}")
        groups[e["id"]] = {"scenario": hit[0], "language": hit[2], "phrasing": hit[3]}
    return groups


def choose_validation_groups():
    """One (language, phrasing) per scenario, rotating so languages and phrasings stay balanced."""
    held = {}
    for g, sc in enumerate(G.SCENARIOS):
        held[sc["id"]] = (LANGS[g % 3], g % 2)
    return held


def common_meta(src_ext, split, task):
    return {"source_id": src_ext["id"], "source_file": f"train_{'extraction' if task == 'extraction' else 'response'}_v1.jsonl",
            "split": split, "task": task, "language": src_ext["label"]["language"], "intent": src_ext["label"]["intent"],
            "difficulty": src_ext["meta"]["difficulty"], "case_type": src_ext["meta"]["case_type"],
            "needs_support": src_ext["meta"]["needs_support"], "prompt_version": E.PROMPT_VERSION,
            "format_version": FORMAT_VERSION, "review_status": "unreviewed"}


def build_extraction(e, split):
    label = e["label"]
    answer = json.dumps(label, ensure_ascii=False)
    msgs = E.extraction_messages(e["message"]) + [{"role": "assistant", "content": answer}]
    meta = common_meta(e, split, "extraction")
    return {"id": e["id"], "messages": msgs, "meta": meta}


def build_response(e, r, split):
    msgs = E.response_messages(r) + [{"role": "assistant", "content": r["reply"]}]
    meta = common_meta(e, split, "response")
    meta.update({"source_extraction_id": e["id"], "reply_type": r["meta"]["reply_type"], "gold_kb_ids": e["gold_kb_ids"],
                 "cites_kb_ids": r["meta"]["cites_kb_ids"], "distractor_kb_ids": r["meta"]["distractor_kb_ids"]})
    return {"id": r["id"], "messages": msgs, "meta": meta}


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ext = V.load_jsonl(FULL / "train_extraction_v1.jsonl")
    rsp = V.load_jsonl(FULL / "train_response_v1.jsonl")
    assert len(ext) == len(rsp) and all(e["split"] == "train" for e in ext)
    assert all(r["extraction_id"] == e["id"] for e, r in zip(ext, rsp))
    groups = recover_groups(ext)
    held = choose_validation_groups()
    split_of = {}
    for e in ext:
        gr = groups[e["id"]]
        split_of[e["id"]] = "val" if held[gr["scenario"]] == (gr["language"], gr["phrasing"]) else "train"
    rows = {"train": {"extraction": [], "response": []}, "val": {"extraction": [], "response": []}}
    for e, r in zip(ext, rsp):
        s = split_of[e["id"]]
        rows[s]["extraction"].append(build_extraction(e, s))
        rows[s]["response"].append(build_response(e, r, s))
    for s in ("train", "val"):
        for t in ("extraction", "response"):
            write(OUT / f"{s}_{t}_chat_v1.jsonl", rows[s][t])
    manifest = {"format_version": FORMAT_VERSION, "prompt_version": E.PROMPT_VERSION,
                "split_rule": "hold out one (scenario, language, phrasing) group per scenario; language = LANGS[g % 3], phrasing = g % 2, g = scenario index",
                "counts": {s: len(rows[s]["extraction"]) for s in rows},
                "records": {e["id"]: {"split": split_of[e["id"]], **groups[e["id"]]} for e in ext}}
    (OUT / "split_manifest_v1.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print("train", len(rows["train"]["extraction"]), "val", len(rows["val"]["extraction"]))
    print("val languages", dict(Counter(r["meta"]["language"] for r in rows["val"]["extraction"])))


if __name__ == "__main__":
    main()
