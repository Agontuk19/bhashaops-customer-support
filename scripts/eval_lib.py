"""Prompts, output parsing and metrics for the BhashaOps evaluation (prompt_v1 / metrics_v1).

Two tasks:
  extraction : customer message  ->  JSON label (language, intent, entities, search_query)
  response   : message + extracted fields + retrieved KB chunks  ->  reply text

Everything here is pure Python (no torch), so the scorer can be tested without a model.
The same prompts must be reused for the fine-tuned model, so the baseline and the later
numbers are comparable. If a prompt changes, bump PROMPT_VERSION and re-run the baseline.
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import validate_dataset as V

PROMPT_VERSION = "prompt_v1"
METRICS_VERSION = "metrics_v1"
ENT_KEYS = V.ENT_KEYS
LANGS = V.LANGS
INTENTS = V.INTENTS

# --------------------------------------------------------------------------- prompts
EXTRACT_SYSTEM = """You are the extraction module of the BazarBox customer-support assistant. BazarBox is a Bangladeshi e-commerce platform.
The customer writes in Bangla script (bn), English (en) or romanised Bangla ("Banglish", banglish).
Read the message and reply with ONE JSON object and nothing else (no explanation, no markdown).

Exact format:
{"language": "bn|en|banglish",
 "intent": "order_status|delivery_delay|refund_request|return_exchange|payment_failure|order_cancellation|product_inquiry|general_support",
 "entities": {"order_id": string|null, "product": string|null, "payment_method": "bkash|nagad|card|cod|other"|null, "amount_bdt": integer|null},
 "search_query": string}

Intent rules (one primary intent):
- order_status: asks where the order is, its status, how to track, or when it will arrive.
- delivery_delay: says the order is late or overdue.
- refund_request: asks about money back (timing, not received, after cancelling) without starting a return.
- return_exchange: wants to return or swap an item, or reports a damaged, wrong or not-as-described item.
- payment_failure: payment failed, money deducted but no order, charged twice, payment error (also for cash on delivery).
- order_cancellation: wants to cancel an order before delivery.
- product_inquiry: asks about a product before buying: price, stock, warranty, colours, details, recommendations.
- general_support: contact, login or password, coupons, account security, complaints, what the service does, anything unclear or off-topic.
If a message has a complaint and a requested action, the requested action is the intent.

Entity rules:
- order_id: "BB" followed by 8 digits, uppercase, no spaces or dashes (write "bb 10482931" as "BB10482931"); null if absent.
- product: the product named by the customer, only if present; otherwise null.
- payment_method: only if the message mentions it. Use null if not mentioned.
- amount_bdt: an integer amount in taka (convert Bangla digits and remove commas); null if absent.
- Never invent a value. Absent means null.
search_query: a short, clean English phrase describing what the customer needs (no order IDs, no amounts)."""

RESPONSE_SYSTEM = """You are the BazarBox customer-support assistant. BazarBox is a Bangladeshi e-commerce platform.
Write the reply to the customer using ONLY the knowledge-base context given. Rules:
- Reply in the customer's language style: Bangla script if language is bn, English if en, romanised Bangla (Banglish) if banglish.
- Use only facts, numbers and timelines that appear in the context. Never invent policies, prices, phone numbers, procedures or troubleshooting steps.
- Delivery and refund times in the context are working days (weekends and public holidays are not counted). Say "working days".
- Never promise a refund, replacement or approval, and never assume the customer is eligible. You cannot view or change orders yourself; explain what the customer should do.
- If essential information is missing, ask one short question instead of answering.
- If the context does not contain the answer, say you do not have that information and point to the support team or the right page if the context says so.
- If the case needs human verification (damaged or wrong item, charged twice, dispute) or something the context cannot solve, tell the customer to contact the support team.
- Address every problem the customer mentions. Be brief and polite.
Output only the reply text."""


def extraction_messages(message):
    return [{"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": f"Customer message:\n{message}"}]


def response_messages(rsp):
    inp = rsp["input"]
    fields = {"language": inp["language"], "intent": inp["intent"], "entities": inp["entities"]}
    ctx = "\n\n".join(f"[{c['id']}] {c['title']}\n{c['text']}" for c in inp["context"])
    user = (f"Customer message:\n{inp['message']}\n\n"
            f"Extracted fields:\n{json.dumps(fields, ensure_ascii=False)}\n\n"
            f"Knowledge-base context:\n{ctx}\n\nWrite the reply.")
    return [{"role": "system", "content": RESPONSE_SYSTEM}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------- parsing
def parse_json_output(text):
    """First JSON object found in the model output (after stripping code fences). None if none parses."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", t):
        try:
            obj, _ = dec.raw_decode(t[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def schema_ok(obj):
    """Strict schema check of a parsed extraction object."""
    if not isinstance(obj, dict) or set(obj) != {"language", "intent", "entities", "search_query"}:
        return False
    e = obj["entities"]
    if not isinstance(e, dict) or set(e) != set(ENT_KEYS):
        return False
    if obj["language"] not in LANGS or obj["intent"] not in INTENTS:
        return False
    if e["payment_method"] not in V.PAY:
        return False
    if e["order_id"] is not None and not isinstance(e["order_id"], str):
        return False
    if e["product"] is not None and not isinstance(e["product"], str):
        return False
    if e["amount_bdt"] is not None and (isinstance(e["amount_bdt"], bool) or not isinstance(e["amount_bdt"], int)):
        return False
    return isinstance(obj["search_query"], str)


# --------------------------------------------------------------------------- helpers
def _norm(v):
    if isinstance(v, str):
        return v.strip().lower()
    return v


def _words(s):
    return [w for w in (x.strip(".,!?;:।()\"'“”‘’") for x in str(s).lower().split()) if w]


def token_f1(pred, gold):
    p, g = Counter(_words(pred)), Counter(_words(gold))
    if not p or not g:
        return float(p == g)
    common = sum((p & g).values())
    if common == 0:
        return 0.0
    pr, rc = common / sum(p.values()), common / sum(g.values())
    return 2 * pr * rc / (pr + rc)


def rouge_l(pred, gold):
    a, b = _words(pred), _words(gold)
    if not a or not b:
        return float(a == b)
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    pr, rc = lcs / len(a), lcs / len(b)
    return 2 * pr * rc / (pr + rc)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(flags, n=1000, seed=0):
    flags = list(flags)
    if not flags:
        return None
    rng = random.Random(seed)
    k = len(flags)
    ms = sorted(sum(flags[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return [round(ms[int(0.025 * n)], 4), round(ms[int(0.975 * n)], 4)]


def macro_f1(gold, pred, labels):
    f1s = []
    for lab in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, pred) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, pred) if g == lab and p != lab)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return mean(f1s)


# --------------------------------------------------------------------------- Task 1 scoring
def score_extraction_one(gold_ext, raw_output):
    obj = parse_json_output(raw_output)
    r = {"id": gold_ext["id"], "json_valid": obj is not None, "schema_valid": obj is not None and schema_ok(obj)}
    g = gold_ext["label"]
    p = obj if isinstance(obj, dict) else {}
    pe = p.get("entities") if isinstance(p.get("entities"), dict) else {}
    r["language_ok"] = _norm(p.get("language")) == g["language"]
    r["intent_ok"] = _norm(p.get("intent")) == g["intent"]
    r["pred_language"], r["pred_intent"] = _norm(p.get("language")), _norm(p.get("intent"))
    for k in ENT_KEYS:
        gv, pv = g["entities"][k], pe.get(k)
        if k == "order_id":
            gv, pv = gv, (pv.strip().upper() if isinstance(pv, str) else pv)
        else:
            pv = _norm(pv)
            gv = _norm(gv)
        r[f"{k}_ok"] = pv == gv
        r[f"{k}_tp"] = gv is not None and pv == gv
        r[f"{k}_fp"] = pv is not None and pv != gv
        r[f"{k}_fn"] = gv is not None and pv != gv
    r["entities_ok"] = all(r[f"{k}_ok"] for k in ENT_KEYS)
    r["exact_match"] = r["language_ok"] and r["intent_ok"] and r["entities_ok"]
    sq = p.get("search_query") if isinstance(p.get("search_query"), str) else ""
    r["query_f1"] = token_f1(sq, g["search_query"])
    r["query_leaks_entity"] = bool(re.search(r"BB\s*-?\d{4,}|\d{3,}", sq))
    return r


def _group_rates(rows, meta, key, fields):
    groups = defaultdict(list)
    for row, m in zip(rows, meta):
        groups[m[key]].append(row)
    return {k: {"n": len(v), **{f: round(mean(float(x[f]) for x in v), 4) for f in fields}} for k, v in sorted(groups.items())}


def aggregate_extraction(gold_exts, rows):
    meta = [{"language": e["label"]["language"], "intent": e["label"]["intent"], "difficulty": e["meta"]["difficulty"],
             "case_type": e["meta"]["case_type"]} for e in gold_exts]
    rate = lambda f: round(mean(float(r[f]) for r in rows), 4)
    out = {"n": len(rows)}
    for f in ["json_valid", "schema_valid", "language_ok", "intent_ok", "entities_ok", "exact_match"]:
        out[f] = rate(f)
    out["exact_match_ci95"] = bootstrap_ci([r["exact_match"] for r in rows])
    out["intent_ok_ci95"] = bootstrap_ci([r["intent_ok"] for r in rows])
    gi = [e["label"]["intent"] for e in gold_exts]
    out["intent_macro_f1"] = round(macro_f1(gi, [r["pred_intent"] for r in rows], INTENTS), 4)
    out["language_macro_f1"] = round(macro_f1([e["label"]["language"] for e in gold_exts], [r["pred_language"] for r in rows], LANGS), 4)
    out["entity_accuracy"] = {k: rate(f"{k}_ok") for k in ENT_KEYS}
    prf = {}
    for k in ENT_KEYS:
        tp, fp, fn = (sum(r[f"{k}_{x}"] for r in rows) for x in ("tp", "fp", "fn"))
        pr = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        prf[k] = {"tp": tp, "fp": fp, "fn": fn, **{n: (round(v, 4) if v is not None else None) for n, v in (("precision", pr), ("recall", rc), ("f1", f1))}}
    out["entity_prf"] = prf
    out["entity_micro_f1"] = round(2 * sum(prf[k]["tp"] for k in ENT_KEYS) / max(1, 2 * sum(prf[k]["tp"] for k in ENT_KEYS)
                                   + sum(prf[k]["fp"] for k in ENT_KEYS) + sum(prf[k]["fn"] for k in ENT_KEYS)), 4)
    out["search_query_token_f1"] = round(mean(r["query_f1"] for r in rows), 4)
    out["search_query_leaks_entity"] = rate("query_leaks_entity")
    fields = ["json_valid", "intent_ok", "entities_ok", "exact_match"]
    out["by_language"] = _group_rates(rows, meta, "language", fields)
    out["by_intent"] = _group_rates(rows, meta, "intent", fields)
    out["by_difficulty"] = _group_rates(rows, meta, "difficulty", fields)
    out["by_case_type"] = _group_rates(rows, meta, "case_type", fields)
    conf = Counter((e["label"]["intent"], r["pred_intent"] if r["pred_intent"] in INTENTS else "INVALID") for e, r in zip(gold_exts, rows) if not r["intent_ok"])
    out["top_intent_confusions"] = [{"gold": a, "pred": b, "n": n} for (a, b), n in conf.most_common(8)]
    return out


# --------------------------------------------------------------------------- Task 2 scoring
RULE_CODES = {"language", "unsupported_number", "unsupported_range", "working_days", "guarantee", "invented_procedure",
              "invented_number", "reply_id", "clarify", "multi_issue"}
ABSTAIN_SIGNAL = re.compile(r"(don['’]?t|do not|doesn['’]?t) have|not have|no (specific )?(information|guidance|details)|"
                            r"can['’]?t (provide|share|give|confirm|check|see|recommend|suggest)|"
                            r"cannot (provide|share|give|confirm|check|recommend|suggest)|unable to|not able to|"
                            r"নেই|পারি না|পারব না|পারছি না|জানা নেই|pari na|parbo na|nei\b|jana nei|janano shombhob|parchi na", re.I)


def _digits(s):
    return V.ints_in(s)


def score_response_batch(gold_exts, gold_rsps, replies, kb):
    """Runs the shared validator on gold records with the reply replaced, then adds behaviour metrics."""
    pseudo = []
    for r, rep in zip(gold_rsps, replies):
        q = json.loads(json.dumps(r))
        q["reply"] = rep
        pseudo.append(q)
    issues = V.validate(gold_exts, pseudo, kb)
    by_rec = defaultdict(list)
    for i in issues:
        if i[0] == "error" and i[1] != "-":
            by_rec[i[1]].append(i)
    rows = []
    for e, g, rep in zip(gold_exts, gold_rsps, replies):
        rid = g["id"]
        rt = g["meta"]["reply_type"]
        eid = e["id"]
        rule_hits = Counter()
        for i in by_rec.get(eid, []):
            code = i[2]
            if code == "meta" and "support team" in i[3]:
                continue  # handled as a behaviour metric below
            if code in RULE_CODES:
                rule_hits[code] += 1
        empty = not rep.strip()
        if empty:
            rule_hits["empty"] += 1
        gold_nums = _digits(g["reply"])
        pred_nums = _digits(rep)
        dis_text = " ".join(c["text"] for c in g["input"]["context"] if c["id"] in g["meta"].get("distractor_kb_ids", []))
        cited_text = " ".join(c["text"] for c in g["input"]["context"] if c["id"] in g["meta"]["cites_kb_ids"])
        leak = bool(dis_text) and bool((_digits(dis_text) - _digits(cited_text) - _digits(e["message"])) & pred_nums)
        support = bool(V.SUPPORT_TERM.search(rep))
        row = {"id": rid, "reply_type": rt, "clean": not rule_hits, "rule_hits": dict(rule_hits),
               "has_distractor": bool(dis_text), "distractor_number_leak": leak,
               "support_mentioned": support, "asks_question": "?" in rep,
               "fact_recall": (len(gold_nums & pred_nums) / len(gold_nums)) if gold_nums else None,
               "abstain_signalled": bool(ABSTAIN_SIGNAL.search(rep)),
               "token_f1": token_f1(rep, g["reply"]), "rouge_l": rouge_l(rep, g["reply"]),
               "exact_match": _words(rep) == _words(g["reply"]),
               "len_ratio": len(_words(rep)) / max(1, len(_words(g["reply"])))}
        if rt == "clarify":
            ok = row["asks_question"]
        elif rt == "answer_with_handoff":
            ok = support
        elif rt == "abstain":
            ok = row["abstain_signalled"]
        else:
            ok = row["fact_recall"] is None or row["fact_recall"] >= 0.5
        row["behaviour_ok"] = ok and not empty
        row["strict_pass"] = row["clean"] and row["behaviour_ok"]
        rows.append(row)
    return rows


def aggregate_response(gold_exts, gold_rsps, rows):
    meta = [{"language": e["label"]["language"], "intent": e["label"]["intent"], "reply_type": g["meta"]["reply_type"],
             "difficulty": e["meta"]["difficulty"]} for e, g in zip(gold_exts, gold_rsps)]
    rate = lambda f, rs=rows: round(mean(float(r[f]) for r in rs), 4)
    out = {"n": len(rows)}
    for f in ["clean", "behaviour_ok", "strict_pass", "exact_match"]:
        out[f] = rate(f)
    out["strict_pass_ci95"] = bootstrap_ci([r["strict_pass"] for r in rows])
    out["clean_ci95"] = bootstrap_ci([r["clean"] for r in rows])
    codes = Counter(c for r in rows for c in r["rule_hits"])
    out["rule_violation_rate"] = {c: round(codes[c] / len(rows), 4) for c in sorted(RULE_CODES | {"empty"})}
    out["token_f1_vs_gold"] = round(mean(r["token_f1"] for r in rows), 4)
    out["rouge_l_vs_gold"] = round(mean(r["rouge_l"] for r in rows), 4)
    fr = [r["fact_recall"] for r in rows if r["fact_recall"] is not None]
    out["fact_recall_numbers"] = {"n": len(fr), "mean": round(mean(fr), 4)}
    dr = [r for r in rows if r["has_distractor"]]
    out["distractor_number_leak_rate"] = {"n": len(dr), "rate": round(mean(float(r["distractor_number_leak"]) for r in dr), 4) if dr else None}
    out["length_ratio_vs_gold"] = round(mean(r["len_ratio"] for r in rows), 3)
    by = defaultdict(list)
    for r in rows:
        by[r["reply_type"]].append(r)
    out["behaviour_by_gold_reply_type"] = {k: {"n": len(v), "behaviour_ok": rate("behaviour_ok", v), "clean": rate("clean", v), "strict_pass": rate("strict_pass", v)}
                                           for k, v in sorted(by.items())}
    sup_true = [r for r in rows if r["reply_type"] == "answer_with_handoff"]
    sup_false = [r for r in rows if r["reply_type"] != "answer_with_handoff"]
    out["support_mention_rate_on_handoff_gold"] = round(mean(float(r["support_mentioned"]) for r in sup_true), 4) if sup_true else None
    out["support_mention_rate_on_non_handoff_gold"] = round(mean(float(r["support_mentioned"]) for r in sup_false), 4) if sup_false else None
    out["by_language"] = _group_rates(rows, meta, "language", ["clean", "behaviour_ok", "strict_pass", "token_f1"])
    out["by_intent"] = _group_rates(rows, meta, "intent", ["clean", "behaviour_ok", "strict_pass", "token_f1"])
    out["by_difficulty"] = _group_rates(rows, meta, "difficulty", ["clean", "behaviour_ok", "strict_pass", "token_f1"])
    return out


# --------------------------------------------------------------------------- data lock
def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locked(paths, lock_file):
    """Raises if any locked test file differs from the recorded checksum."""
    expected = {}
    for line in Path(lock_file).read_text().splitlines():
        digest, name = line.split(None, 1)
        expected[name.strip()] = digest
    for p in paths:
        p = Path(p)
        key = p.name
        if key not in expected:
            raise RuntimeError(f"{key} is not in the checksum lock file")
        if sha256(p) != expected[key]:
            raise RuntimeError(f"LOCKED TEST FILE CHANGED: {key}")
    return {Path(p).name: sha256(p) for p in paths}
