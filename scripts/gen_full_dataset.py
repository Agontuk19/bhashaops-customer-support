"""Generates the full BhashaOps dataset (spec v2) in batches, validating every candidate.

Run from the project root:   python3 scripts/gen_full_dataset.py

Batches: one per (intent, split). Every candidate record is validated before it is accepted.
Nothing is silently dropped: rejected candidates go to data/full/rejected_candidates.jsonl with
the reason, and the per-batch counts go to data/full/generation_log.md.
Writes: data/full/{train,test}_{extraction,response}_v1.jsonl, rejected_candidates.jsonl, generation_log.md
"""
import difflib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenarios_a
import scenarios_b
import validate_dataset as V
from gen_lib import ROOT, LANGS, kb_of, render_message, render_reply

SEED = 20261220
SCENARIOS = scenarios_a.SCENARIOS + scenarios_b.SCENARIOS
TRAIN_PER, TEST_PER = 4, 1          # samples per scenario per language
NEAR_DUP = 0.85
MAX_ATTEMPTS = 80
OUT = ROOT / "data" / "full"
KB = V.load_kb()
CATS = {i: c["category"] for i, c in KB.items()}


def chunk(cid):
    c = KB[cid]
    return {"id": cid, "title": c["title"], "text": c["text"]}


def make_candidate(sc, lang, split, i, attempt):
    rng = random.Random(f"{SEED}|{sc['id']}|{lang}|{split}|{i}|{attempt}")
    core_idx = (i % 2) if split == "train" else 2
    msg, ents, ctx, ntags = render_message(sc, lang, split, core_idx, rng)
    pl = sc["plan"](ctx)
    support = pl["support"]
    rtype = "answer_with_handoff" if support else pl["kind"]
    reply = render_reply(lang, pl["atoms"], ctx, emp=sc["emp"], rng=rng)
    cites = kb_of(pl["atoms"])
    gold = cites + [g for g in pl["gold_extra"] if g not in cites]
    dis = []
    if rng.random() < 0.33:
        gold_cats = {CATS[g] for g in gold}
        pool = [k for k in KB if CATS[k] not in gold_cats]
        dis = [rng.choice(pool)]
    ctx_chunks = [chunk(g) for g in gold]
    for d in dis:
        ctx_chunks.insert(rng.randint(0, len(ctx_chunks)), chunk(d))
    tags = []
    for t in list(sc["tags"]) + list(pl["tags"]) + ntags:
        if t not in tags:
            tags.append(t)
    ext = {"id": "tmp", "split": split, "message": msg,
           "label": {"language": lang, "intent": sc["intent"], "entities": ents, "search_query": pl["query"]},
           "gold_kb_ids": gold,
           "meta": {"difficulty": sc["diff"], "case_type": sc["case"], "needs_support": support,
                    "style_tags": tags, "review_status": "unreviewed"}}
    rsp = {"id": "tmp", "extraction_id": "tmp",
           "input": {"message": msg, "language": lang, "intent": sc["intent"], "entities": ents, "context": ctx_chunks},
           "reply": reply,
           "meta": {"reply_type": rtype, "cites_kb_ids": cites, "distractor_kb_ids": dis,
                    "difficulty": sc["diff"], "needs_support": support, "review_status": "unreviewed"}}
    return ext, rsp


def too_similar(msg, accepted):
    m = msg.lower()
    for a in accepted:
        if m == a:
            return 1.0
        sm = difflib.SequenceMatcher(None, m, a)
        if sm.real_quick_ratio() >= NEAR_DUP and sm.quick_ratio() >= NEAR_DUP and sm.ratio() >= NEAR_DUP:
            return sm.ratio()
    return 0.0


def run_batch(intent, split, accepted_msgs, rejects):
    scs = [s for s in SCENARIOS if s["intent"] == intent]
    n_per = TRAIN_PER if split == "train" else TEST_PER
    exts, rsps = [], []
    stat = {"batch": f"{split}:{intent}", "requested": len(scs) * len(LANGS) * n_per, "accepted": 0,
            "attempts": 0, "rej_dup": 0, "rej_invalid": Counter(), "failed": []}
    for sc in scs:
        for lang in LANGS:
            for i in range(n_per):
                ok = False
                for attempt in range(MAX_ATTEMPTS):
                    stat["attempts"] += 1
                    ext, rsp = make_candidate(sc, lang, split, i, attempt)
                    errs = [x for x in V.validate([ext], [rsp], KB) if x[0] == "error"]
                    if errs:
                        for x in errs:
                            stat["rej_invalid"][x[2]] += 1
                        rejects.append({"batch": stat["batch"], "scenario": sc["id"], "lang": lang, "reason": "invalid",
                                        "errors": [f"{x[2]}: {x[3]}" for x in errs], "message": ext["message"], "reply": rsp["reply"]})
                        continue
                    sim = too_similar(ext["message"], accepted_msgs[split])
                    if sim:
                        stat["rej_dup"] += 1
                        rejects.append({"batch": stat["batch"], "scenario": sc["id"], "lang": lang, "reason": "near_duplicate",
                                        "similarity": round(sim, 2), "message": ext["message"]})
                        continue
                    accepted_msgs[split].append(ext["message"].lower())
                    ext["_scenario"] = sc["id"]
                    exts.append(ext)
                    rsps.append(rsp)
                    ok = True
                    break
                if not ok:
                    stat["failed"].append(f"{sc['id']}/{lang}/{i}")
    stat["accepted"] = len(exts)
    # batch-level validation (also catches problems that only show up across the batch)
    for k, (e, r) in enumerate(zip(exts, rsps)):
        e["id"] = r["extraction_id"] = f"tmp-{k:04d}"
        r["id"] = f"tmp-{k:04d}"
    issues = V.validate(exts, rsps, KB)
    stat["batch_errors"] = sum(1 for x in issues if x[0] == "error")
    stat["batch_warnings"] = sum(1 for x in issues if x[0] == "warning")
    stat["warning_detail"] = Counter(x[2] for x in issues if x[0] == "warning")
    return exts, rsps, stat


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    accepted_msgs = {"train": [], "test": []}
    rejects, stats = [], []
    data = {"train": ([], []), "test": ([], [])}
    for split in ("train", "test"):
        for intent in V.INTENTS:
            e, r, st = run_batch(intent, split, accepted_msgs, rejects)
            data[split][0].extend(e)
            data[split][1].extend(r)
            stats.append(st)
            print(f"{st['batch']:<32} accepted {st['accepted']}/{st['requested']}  attempts {st['attempts']}  "
                  f"dup-rejects {st['rej_dup']}  invalid-rejects {sum(st['rej_invalid'].values())}  "
                  f"batch errors {st['batch_errors']} warnings {st['batch_warnings']}")
    # final ids
    for split in ("train", "test"):
        exts, rsps = data[split]
        for n, (e, r) in enumerate(zip(exts, rsps), 1):
            e.pop("_scenario", None)
            e["id"] = f"{split}-ext-{n:04d}"
            r["id"] = f"{split}-rsp-{n:04d}"
            r["extraction_id"] = e["id"]
        with open(OUT / f"{split}_extraction_v1.jsonl", "w", encoding="utf-8") as fe, \
                open(OUT / f"{split}_response_v1.jsonl", "w", encoding="utf-8") as fr:
            for e, r in zip(exts, rsps):
                fe.write(json.dumps(e, ensure_ascii=False) + "\n")
                fr.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT / "rejected_candidates.jsonl", "w", encoding="utf-8") as f:
        for x in rejects:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    # progress log
    lines = ["# Full dataset generation log (v1)", "",
             f"Seed {SEED}. Spec: `docs/generation_spec_v2.md`. Near-duplicate threshold {NEAR_DUP}. "
             f"Up to {MAX_ATTEMPTS} attempts per record.", "",
             "Every candidate is validated before it is accepted. Rejected candidates are kept in "
             "`rejected_candidates.jsonl` with the reason; none are dropped silently.", "",
             "| batch | requested | accepted | attempts | near-dup rejects | invalid rejects | failed slots | batch errors | batch warnings |",
             "|---|---|---|---|---|---|---|---|---|"]
    for st in stats:
        lines.append(f"| {st['batch']} | {st['requested']} | {st['accepted']} | {st['attempts']} | {st['rej_dup']} | "
                     f"{sum(st['rej_invalid'].values())} {dict(st['rej_invalid']) if st['rej_invalid'] else ''} | "
                     f"{len(st['failed'])} {st['failed'] if st['failed'] else ''} | {st['batch_errors']} | {st['batch_warnings']} {dict(st['warning_detail']) if st['warning_detail'] else ''} |")
    tot = lambda k: sum(s[k] for s in stats)
    lines += ["", f"Totals: requested {tot('requested')}, accepted {tot('accepted')}, attempts {tot('attempts')}, "
              f"near-duplicate rejects {tot('rej_dup')}, invalid rejects {sum(sum(s['rej_invalid'].values()) for s in stats)}, "
              f"failed slots {sum(len(s['failed']) for s in stats)}."]
    (OUT / "generation_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("done:", tot("accepted"), "records accepted of", tot("requested"))


if __name__ == "__main__":
    main()
