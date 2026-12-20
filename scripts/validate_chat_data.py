"""Independent validation of the chat-format SFT files (data/sft/) against the source data.

Run from the project root:   python3 scripts/validate_chat_data.py [--tokenizer MODEL_ID]
Writes data/sft/data_validation_report_v1.md and exits non-zero if any check fails.

It rebuilds every expected prompt from the SOURCE records (not from the converter's output) and compares,
so a converter bug cannot hide itself. --tokenizer (optional, needs the .venv with transformers and a
cached tokenizer) renders each record through the model's chat template to check the format and measure
token lengths; it does not choose a model.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib as E
import validate_dataset as V

ROOT = Path(__file__).resolve().parent.parent
FULL, SFT = ROOT / "data/full", ROOT / "data/sft"
KB = V.load_kb()
LANGS = V.LANGS
problems = []
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    if not ok:
        problems.append(f"{name}: {detail}")


def load(name):
    return V.load_jsonl(SFT / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=None)
    args = ap.parse_args()

    # ---- sources (train for conversion, test only for separation checks, never converted)
    s_ext = {e["id"]: e for e in V.load_jsonl(FULL / "train_extraction_v1.jsonl")}
    s_rsp = {r["id"]: r for r in V.load_jsonl(FULL / "train_response_v1.jsonl")}
    t_ext = V.load_jsonl(FULL / "test_extraction_v1.jsonl")
    t_rsp = V.load_jsonl(FULL / "test_response_v1.jsonl")
    manifest = json.loads((SFT / "split_manifest_v1.json").read_text(encoding="utf-8"))

    files = {(s, t): load(f"{s}_{t}_chat_v1.jsonl") for s in ("train", "val") for t in ("extraction", "response")}
    counts = {f"{s}_{t}": len(v) for (s, t), v in files.items()}

    # ---- 0. locked test files untouched
    try:
        E.verify_locked([FULL / "test_extraction_v1.jsonl", FULL / "test_response_v1.jsonl"], FULL / "test_checksums.sha256")
        check("locked test files match recorded SHA-256", True)
    except RuntimeError as ex:
        check("locked test files match recorded SHA-256", False, str(ex))

    # ---- 1-4. per-record checks
    bad = defaultdict(list)
    for (split, task), rows in files.items():
        seen = set()
        for rec in rows:
            rid = rec.get("id", "?")
            def fail(code, msg):
                bad[(split, task)].append((rid, code, msg))
            if set(rec) != {"id", "messages", "meta"}:
                fail("keys", f"keys {sorted(rec)}")
                continue
            if rid in seen:
                fail("dup_id", "duplicate id")
            seen.add(rid)
            msgs = rec["messages"]
            if [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
                fail("roles", f"roles {[m.get('role') for m in msgs]}")
                continue
            if any(set(m) != {"role", "content"} or not isinstance(m["content"], str) or not m["content"].strip() for m in msgs):
                fail("content", "empty or malformed message")
                continue
            meta = rec["meta"]
            if meta["split"] != split or meta["task"] != task or meta["review_status"] != "unreviewed":
                fail("meta", "split/task/review_status wrong")
            src_id = meta["source_id"]
            if src_id not in s_ext:
                fail("source", f"{src_id} is not a train source id")
                continue
            e = s_ext[src_id]
            if task == "extraction":
                rsp_src = None
                expect = E.extraction_messages(e["message"])
                if rid != src_id:
                    fail("id", "id must equal source extraction id")
            else:
                rsp_src = s_rsp[rid] if rid in s_rsp else None
                if rsp_src is None or rsp_src["extraction_id"] != src_id:
                    fail("source", "response id / extraction link wrong")
                    continue
                expect = E.response_messages(rsp_src)
            if msgs[0] != expect[0]:
                fail("system", "system prompt differs from eval prompt")
            if msgs[1] != expect[1]:
                fail("user", "user message differs from the one rebuilt from source")
            if task == "extraction":
                try:
                    obj = json.loads(msgs[2]["content"])
                except json.JSONDecodeError:
                    fail("json", "assistant output is not valid JSON")
                    continue
                if not E.schema_ok(obj):
                    fail("schema", "assistant JSON fails the strict schema")
                if obj != e["label"]:
                    fail("label", "assistant JSON differs from the source label")
                if list(obj) != ["language", "intent", "entities", "search_query"] or list(obj["entities"]) != V.ENT_KEYS:
                    fail("key_order", "key order differs from the prompt format")
                if "\n" in msgs[2]["content"]:
                    fail("format", "assistant JSON is not single-line")
                if e["message"] not in msgs[1]["content"]:
                    fail("message", "customer message missing from user turn")
            else:
                if msgs[2]["content"] != rsp_src["reply"]:
                    fail("reply", "assistant reply differs from the source reply")
                user = msgs[1]["content"]
                for c in rsp_src["input"]["context"]:
                    k = KB.get(c["id"])
                    if k is None or f"[{c['id']}] {k['title']}\n{k['text']}" not in user:
                        fail("context", f"KB chunk {c['id']} missing or altered in the user turn")
                for cid in meta["gold_kb_ids"]:
                    if f"[{cid}]" not in user:
                        fail("context", f"gold chunk {cid} not in the user turn")
                ids_in_user = set(re.findall(r"^\[(KB-\d+)\] ", user, flags=re.M))
                if ids_in_user != set(meta["gold_kb_ids"]) | set(meta["distractor_kb_ids"]):
                    fail("context", f"context ids {sorted(ids_in_user)} != gold+distractors")
                if e["message"] not in user:
                    fail("message", "customer message missing from user turn")
                if not set(meta["cites_kb_ids"]) <= set(meta["gold_kb_ids"]):
                    fail("cites", "cites not a subset of gold")
                # the assistant reply must itself pass the dataset rules against its source record
                q = json.loads(json.dumps(rsp_src))
                q["reply"] = msgs[2]["content"]
                for i in V.validate([e], [q], KB):
                    if i[0] == "error":
                        fail("rules", f"{i[2]}: {i[3]}")
            if meta["language"] != e["label"]["language"] or meta["intent"] != e["label"]["intent"]:
                fail("meta", "language/intent metadata differs from source")
    for k, rows in files.items():
        n_bad = len({x[0] for x in bad[k]})
        check(f"{k[0]}_{k[1]}: all {len(rows)} records valid (roles, prompts, assistant output, KB context)", n_bad == 0,
              f"{n_bad} bad records, e.g. {bad[k][:3]}")

    # ---- 5. language distribution preserved
    src_lang = Counter(e["label"]["language"] for e in s_ext.values())
    got_lang = Counter()
    lang_tbl = {}
    for (s, t), rows in files.items():
        c = Counter(r["meta"]["language"] for r in rows)
        lang_tbl[(s, t)] = c
        if t == "extraction":
            got_lang += c
    check("train+val language counts equal the source train counts", got_lang == src_lang, f"{dict(got_lang)} vs {dict(src_lang)}")
    for t in ("extraction", "response"):
        check(f"{t}: train and val have the same ids as each other's task counterpart",
              sorted(r["meta"]["source_id"] for r in files[("train", t)]) == sorted(r["meta"]["source_id"] for r in files[("train", "extraction")]) and
              sorted(r["meta"]["source_id"] for r in files[("val", t)]) == sorted(r["meta"]["source_id"] for r in files[("val", "extraction")]))

    # ---- 6. separation
    tr_ids = {r["meta"]["source_id"] for r in files[("train", "extraction")] if "meta" in r}
    va_ids = {r["meta"]["source_id"] for r in files[("val", "extraction")] if "meta" in r}
    te_ids = {e["id"] for e in t_ext}
    check("train and val are disjoint", not (tr_ids & va_ids))
    check("train + val cover every source train record exactly once", (tr_ids | va_ids) == set(s_ext) and len(tr_ids) + len(va_ids) == len(s_ext))
    check("no test id in any training/validation file", not ((tr_ids | va_ids) & te_ids) and
          not any(r["id"] in {x["id"] for x in t_rsp} for k in files for r in files[k]))
    msg = lambda ids: {s_ext[i]["message"].lower() for i in ids}
    te_msgs = {e["message"].lower() for e in t_ext}
    check("no exact message overlap train/val/test", not (msg(tr_ids) & msg(va_ids)) and not (msg(tr_ids | va_ids) & te_msgs))
    def turn(rec, k):
        m = rec.get("messages")
        return m[k]["content"] if isinstance(m, list) and len(m) > k and isinstance(m[k], dict) and "content" in m[k] else None
    train_val_users = {turn(rec, 1) for (s_, t_), rows in files.items() if t_ == "response" for rec in rows} - {None}
    test_users = {E.response_messages(r)[1]["content"] for r in t_rsp}
    check("no test response-prompt (message + context) appears in train/val", not (train_val_users & test_users))
    tv_replies = {turn(rec, 2) for (s_, t_), rows in files.items() if t_ == "response" for rec in rows} - {None}
    reply_overlap = sum(1 for r in t_rsp if r["reply"] in tv_replies)
    # informational, disclosed property (replies are assembled from shared KB-tied sentences): not a pass/fail check
    g_tr = {(manifest["records"][i]["scenario"], manifest["records"][i]["language"], manifest["records"][i]["phrasing"]) for i in tr_ids}
    g_va = {(manifest["records"][i]["scenario"], manifest["records"][i]["language"], manifest["records"][i]["phrasing"]) for i in va_ids}
    check("validation (scenario, language, phrasing) groups never occur in train", not (g_tr & g_va), f"{len(g_tr & g_va)} shared")
    sc_lang_tr = {(manifest["records"][i]["scenario"], manifest["records"][i]["language"]) for i in tr_ids}
    sc_all = {manifest["records"][i]["scenario"] for i in s_ext}
    check("every scenario still has train data in all 3 languages", len(sc_lang_tr) == len(sc_all) * 3)
    check("every scenario has exactly one held-out group in val", len({manifest["records"][i]["scenario"] for i in va_ids}) == len(sc_all) and len(g_va) == len(sc_all))
    near_tv = V.near_duplicates([s_ext[i] for i in sorted(tr_ids)], [s_ext[i] for i in sorted(va_ids)])
    near_tt = V.near_duplicates([s_ext[i] for i in sorted(tr_ids | va_ids)], t_ext)
    check("no train/val near-duplicate messages (>= 0.85)", not near_tv, f"{len(near_tv)} pairs, e.g. {near_tv[:2]}")
    check("no train+val / test near-duplicate messages (>= 0.85)", not near_tt, f"{len(near_tt)} pairs")
    oid = lambda ids: {s_ext[i]["label"]["entities"]["order_id"] for i in ids} - {None}
    oid_overlap = (oid(tr_ids | va_ids) & {e["label"]["entities"]["order_id"] for e in t_ext}) - {None}
    check("no order id shared between train/val and test (informational)", not oid_overlap, f"{sorted(oid_overlap)[:3]}")

    # ---- optional tokenizer render
    tok_note = "not run (pass --tokenizer to measure token lengths and check the chat template)"
    tok_rows = []
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        okc = True
        for (s, t), rows in files.items():
            lens = []
            for rec in rows:
                full = tok.apply_chat_template(rec["messages"], tokenize=False)
                prompt = tok.apply_chat_template(rec["messages"][:2], tokenize=False, add_generation_prompt=True)
                if not full.startswith(prompt) or not full.rstrip().endswith("<|im_end|>") and "<|im_end|>" not in full[len(prompt):]:
                    okc = False
                lens.append(len(tok(full)["input_ids"]))
            lens.sort()
            tok_rows.append((s, t, len(lens), lens[len(lens) // 2], lens[int(len(lens) * 0.95)], lens[-1]))
        check("chat template: prompt is an exact prefix of the full text and the assistant turn ends with <|im_end|>", okc)
        tok_note = f"tokenizer `{args.tokenizer}` (used only to measure; not a model decision)"

    # ---- report
    L = ["# Chat-data validation report v1", "",
         f"Format `chat_v1`, prompts `{E.PROMPT_VERSION}`. Source: `data/full/train_*_v1.jsonl` (672 records). Test files were not converted and were only read for separation checks.", "",
         "## Record counts", "", "| file | records |", "|---|---|"]
    for k, v in counts.items():
        L.append(f"| {k}_chat_v1.jsonl | {v} |")
    L += ["", "Rejected / problematic records: " + (str(sum(len({x[0] for x in v}) for v in bad.values())) if bad else "0") +
          ". The converter drops nothing: train + val = all 672 source records.", "",
          "## Checks", "", "| check | result |", "|---|---|"]
    for name, ok, detail in checks:
        L.append(f"| {name} | {'PASS' if ok else 'FAIL ' + detail} |")
    L += ["", "## Language distribution", "", "| file | bn | en | banglish |", "|---|---|---|---|"]
    for (s, t), c in lang_tbl.items():
        L.append(f"| {s}_{t} | {c['bn']} | {c['en']} | {c['banglish']} |")
    L += ["", f"Source train: bn {src_lang['bn']}, en {src_lang['en']}, banglish {src_lang['banglish']}.", ""]
    for key, title in (("intent", "Intent"), ("reply_type", "Reply type (response files)")):
        L += [f"## {title} distribution", "", "| file | " + " | ".join(sorted({r["meta"].get(key) for k in files for r in files[k] if r["meta"].get(key)})) + " |"]
        cols = sorted({r["meta"].get(key) for k in files for r in files[k] if r["meta"].get(key)})
        L.append("|---|" + "---|" * len(cols))
        for (s, t), rows in files.items():
            if key == "reply_type" and t != "response":
                continue
            c = Counter(r["meta"].get(key) for r in rows)
            L.append(f"| {s}_{t} | " + " | ".join(str(c.get(x, 0)) for x in cols) + " |")
        L.append("")
    L += ["## Separation", "",
          f"- train ids {len(tr_ids)}, val ids {len(va_ids)}, test ids {len(te_ids)} (test not converted).",
          f"- train/val near-duplicate pairs (>= 0.85): {len(near_tv)}; train+val / test: {len(near_tt)}.",
          f"- test gold replies that also occur word-for-word as a train/val reply: {reply_overlap} of {len(t_rsp)} "
          f"({reply_overlap / len(t_rsp):.0%}). Replies are assembled from shared KB-tied sentences, so the same reply text recurs across "
          f"scenarios. The inputs differ (no prompt overlap); but a high test score for Task 2 can partly be memorised reply text.",
          f"- validation groups: {len(g_va)} (one per scenario); groups shared with train: {len(g_tr & g_va)}.", "",
          "## Token lengths", "", tok_note, ""]
    if tok_rows:
        L += ["| split | task | n | median | p95 | max |", "|---|---|---|---|---|---|"]
        L += [f"| {a} | {b} | {c} | {d} | {e} | {f} |" for a, b, c, d, e, f in tok_rows]
        L.append("")
    L += ["## Result", "", "ALL CHECKS PASSED" if not problems else "FAILURES:\n" + "\n".join(f"- {p}" for p in problems), ""]
    (SFT / "data_validation_report_v1.md").write_text("\n".join(L), encoding="utf-8")
    print(f"{sum(1 for c in checks if c[1])}/{len(checks)} checks passed")
    for p in problems:
        print("PROBLEM", p[:400])
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
