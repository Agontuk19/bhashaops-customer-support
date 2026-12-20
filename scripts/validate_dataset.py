"""Validator for BhashaOps extraction/response datasets (spec v2).

Usage (from the project root):
    python3 scripts/validate_dataset.py --ext data/pilot/pilot_extraction_v2.jsonl \
        --rsp data/pilot/pilot_response_v2.jsonl --report data/pilot/pilot_quality_report_v2.md

It can be imported too: `validate(ext_records, rsp_records, kb)` returns a list of Issue tuples.
Severity "error" = the record breaks a spec rule. "warning" = a heuristic flag a human should look at.
"""
import argparse
import difflib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGS = ["bn", "en", "banglish"]
INTENTS = ["order_status", "delivery_delay", "refund_request", "return_exchange",
           "payment_failure", "order_cancellation", "product_inquiry", "general_support"]
PAY = ["bkash", "nagad", "card", "cod", "other", None]
DIFF = ["easy", "medium", "hard"]
CASES = ["standard", "ambiguous", "multi_intent", "missing_info", "noisy", "out_of_scope"]
RTYPES = ["answer", "answer_with_handoff", "clarify", "abstain"]
ENT_KEYS = ["order_id", "product", "payment_method", "amount_bdt"]
PAY_RE = {"bkash": r"bkash|বিকাশ", "nagad": r"nagad|নগদ", "card": r"card|কার্ড",
          "cod": r"\bcod\b|cash on delivery|ক্যাশ অন ডেলিভারি"}
BN = re.compile(r"[\u0980-\u09FF]")
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
WD_TERM = re.compile(r"working day|কর্মদিবস", re.I)
SUPPORT_TERM = re.compile(r"support|সাপোর্ট", re.I)
BL_STRONG = {"korun", "korte", "ache", "ase", "jay", "hobe", "apni", "tobe", "tai", "pari", "thake",
             "diye", "dhora", "deya", "paben", "jogajog", "moddhe", "shorto", "ar", "er", "hoy", "kore",
             "ki", "na", "janan", "dekhe", "nin", "paren", "korben", "korle", "pele"}
BL_ONLY = {"korun", "ache", "jay", "hobe", "apni", "tobe", "moddhe", "jogajog", "shorto", "janan",
           "paren", "korben", "pari", "dhora", "thake", "deya", "tai", "naki", "apnar", "hoyeche",
           "nei", "ami", "amar", "somossha", "korechen", "korbo", "er", "ar"}

GUARANTEE = [
    r"\bwill be (refunded|replaced|approved|cancelled|processed)\b",
    r"\bwe will (refund|replace|approve|process)\b",
    r"\bguarantee", r"\byou will (get|receive) (a |your )?(refund|replacement)",
    r"obossoi", r"nishchit", r"nishchoy", r"নিশ্চিত(ভাবে)?\s*(ফেরত|রিফান্ড)", r"অবশ্যই\s*(ফেরত|রিফান্ড)",
]
INVENTED_PROC = [r"restart", r"re-?install", r"clear (the )?cache", r"update the app", r"force stop",
                 r"রিস্টার্ট", r"রিইনস্টল", r"ক্যাশ ক্লিয়ার", r"\bcache\b", r"uninstall"]
ELIGIBLE = [r"(?<!not )(?<!n't )\byou(?: are|'re) eligible\b", r"(?<!not )(?<!n't )\byou qualify\b",
            r"\beligible\b(?!.*\bif\b)", r"যোগ্য"]


class Issue(tuple):
    """(severity, record_id, code, message)"""
    __slots__ = ()

    def __new__(cls, sev, rid, code, msg):
        return tuple.__new__(cls, (sev, rid, code, msg))


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                out.append({"__bad_json__": f"{path}:{i}: {exc}"})
    return out


def load_kb(path=None):
    path = path or ROOT / "data" / "kb_v1.json"
    return {c["id"]: c for c in json.load(open(path, encoding="utf-8"))}


def bn_ratio(s):
    letters = [c for c in s if c.isalpha()]
    return sum(1 for c in letters if BN.match(c)) / max(1, len(letters))


def norm_digits(s):
    s = s.translate(BN_DIGITS)
    return re.sub(r"(?<=\d),(?=\d)", "", s)


def ints_in(s):
    return {int(x) for x in re.findall(r"\d+", norm_digits(s))}


def ranges_in(s):
    return set(re.findall(r"(\d+)\s*-\s*(\d+)", norm_digits(s)))


def words(s):
    return re.findall(r"[a-z']+", s.lower())


def validate(ext, rsp, kb):
    issues = []

    def err(rid, code, msg):
        issues.append(Issue("error", rid, code, msg))

    def warn(rid, code, msg):
        issues.append(Issue("warning", rid, code, msg))

    if len(ext) != len(rsp):
        err("-", "count", f"{len(ext)} extraction vs {len(rsp)} response records")
    seen = set()
    for e, r in zip(ext, rsp):
        if "__bad_json__" in e or "__bad_json__" in r:
            err("-", "json", (e.get("__bad_json__") or r.get("__bad_json__")))
            continue
        rid = e.get("id", "?")
        if rid in seen:
            err(rid, "dup_id", "duplicate id")
        seen.add(rid)
        if r.get("extraction_id") != rid:
            err(rid, "link", "response record not linked to extraction record")
        # --- schema
        lab = e.get("label", {})
        if set(lab) != {"language", "intent", "entities", "search_query"}:
            err(rid, "schema", "label keys wrong")
            continue
        ents = lab["entities"]
        if set(ents) != set(ENT_KEYS):
            err(rid, "schema", "entity keys wrong")
            continue
        if lab["language"] not in LANGS:
            err(rid, "enum", "bad language")
        if lab["intent"] not in INTENTS:
            err(rid, "enum", "bad intent")
        if ents["payment_method"] not in PAY:
            err(rid, "enum", "bad payment_method")
        m = e["meta"]
        rm = r["meta"]
        if m["difficulty"] not in DIFF or m["case_type"] not in CASES:
            err(rid, "enum", "bad difficulty/case_type")
        if rm["reply_type"] not in RTYPES:
            err(rid, "enum", "bad reply_type")
        if m.get("review_status") != "unreviewed" or rm.get("review_status") != "unreviewed":
            err(rid, "review_status", "review_status must be 'unreviewed'")
        if ents["order_id"] is not None and not re.fullmatch(r"BB\d{8}", ents["order_id"]):
            err(rid, "entity", "order_id format")
        if ents["amount_bdt"] is not None and not isinstance(ents["amount_bdt"], int):
            err(rid, "entity", "amount not int")
        # --- KB ids
        gold = e["gold_kb_ids"]
        cites = rm["cites_kb_ids"]
        dis = rm.get("distractor_kb_ids", [])
        for g in gold + cites + dis:
            if g not in kb:
                err(rid, "kb_id", f"{g} not in KB")
        ctx = {c["id"]: c for c in r["input"]["context"]}
        for g in gold + dis:
            if g not in ctx or ctx[g]["text"] != kb[g]["text"] or ctx[g]["title"] != kb[g]["title"]:
                err(rid, "context", f"context mismatch for {g}")
        for c in cites:
            if c not in gold:
                err(rid, "cites", f"{c} cited but not in gold_kb_ids")
        if set(ctx) != set(gold) | set(dis):
            err(rid, "context", "context ids != gold + distractors")
        if set(dis) & set(gold):
            err(rid, "context", "distractor overlaps gold")
        # --- entities appear in message
        msg = e["message"]
        nmsg = norm_digits(msg)
        compact = re.sub(r"[\s\-#]", "", msg).upper()
        found_ids = re.findall(r"BB\d{8}", compact)
        if ents["order_id"] is None and found_ids:
            err(rid, "entity", "order id in message but entity null")
        if ents["order_id"] is not None and ents["order_id"] not in found_ids:
            err(rid, "entity", "order_id not found in message")
        if ents["product"] is not None and ents["product"].lower() not in msg.lower():
            err(rid, "entity", "product not in message")
        pm = ents["payment_method"]
        if pm is not None and pm != "other" and not re.search(PAY_RE[pm], msg, re.I):
            err(rid, "entity", "payment_method not in message")
        if pm is None:
            for k, pat in PAY_RE.items():
                if re.search(pat, msg, re.I):
                    err(rid, "entity", f"{k} mentioned but payment_method null")
        if ents["amount_bdt"] is not None:
            if str(ents["amount_bdt"]) not in re.findall(r"\d+", nmsg):
                err(rid, "entity", "amount not in message")
        elif re.search(r"\b\d{3,}\b", re.sub(r"BB\s*-?\d{8}", "", nmsg, flags=re.I)) and re.search(r"tk|taka|টাকা|৳", msg, re.I):
            err(rid, "entity", "amount in message but entity null")
        # --- language
        rep = r["reply"]
        lang = lab["language"]
        if lang == "bn":
            if bn_ratio(msg) < 0.5:
                err(rid, "language", f"bn message not Bangla-dominant ({bn_ratio(msg):.2f})")
            if bn_ratio(rep) < 0.4:
                err(rid, "language", "bn reply not Bangla-dominant")
        else:
            if BN.search(msg):
                err(rid, "language", "Latin-script message contains Bangla characters")
            if BN.search(rep):
                err(rid, "language", "Latin-script reply contains Bangla characters")
            rw = set(words(rep))
            if lang == "banglish" and not (rw & BL_ONLY):
                err(rid, "language", "banglish reply has no Banglish marker words")
            if lang == "en" and (rw & BL_ONLY - {"tai", "thake", "tobe"}):
                err(rid, "language", f"English reply contains Banglish words {sorted(rw & BL_ONLY)}")
        if not lab["search_query"].isascii() or not lab["search_query"].strip():
            err(rid, "search_query", "search_query must be non-empty English/ASCII")
        # --- metadata consistency
        if rm["needs_support"] != m["needs_support"]:
            err(rid, "meta", "needs_support differs between files")
        rt = rm["reply_type"]
        if m["needs_support"] != (rt == "answer_with_handoff"):
            err(rid, "meta", "needs_support must equal (reply_type == answer_with_handoff)")
        if m["needs_support"] and not SUPPORT_TERM.search(rep):
            err(rid, "meta", "handoff reply does not mention the support team")
        if rt == "clarify":
            if "?" not in rep:
                err(rid, "clarify", "clarify reply has no question")
            if cites:
                err(rid, "clarify", "clarify reply should cite no KB chunk")
            if m["case_type"] not in ("missing_info", "ambiguous"):
                warn(rid, "clarify", "clarify usually pairs with missing_info/ambiguous")
        if rt != "clarify" and not cites and rt != "abstain":
            warn(rid, "cites", "non-clarify reply cites no KB chunk")
        # --- numbers and timelines must come from cited chunks / the message
        cited_text = " ".join(kb[c]["text"] for c in cites if c in kb)
        allowed = ints_in(cited_text) | ints_in(msg)
        if ents["order_id"]:
            allowed |= ints_in(ents["order_id"])
        if ents["amount_bdt"]:
            allowed.add(ents["amount_bdt"])
        for n in ints_in(rep) - allowed:
            err(rid, "unsupported_number", f"reply contains {n}, not in cited chunks or message")
        allowed_ranges = ranges_in(cited_text)
        for a, b in ranges_in(rep):
            if (a, b) not in allowed_ranges:
                err(rid, "unsupported_range", f"reply range {a}-{b} not in cited chunks")
        if ranges_in(rep) and not WD_TERM.search(rep):
            err(rid, "working_days", "timeline range without 'working days' wording")
        if WD_TERM.search(rep) and not ranges_in(rep) and not re.search(r"weekend|ছুটি|chutir", rep, re.I):
            warn(rid, "working_days", "mentions working days without the weekend/holiday note or a range")
        # --- forbidden content
        for pat in GUARANTEE:
            if re.search(pat, rep, re.I):
                err(rid, "guarantee", f"possible guaranteed outcome: /{pat}/")
        for pat in INVENTED_PROC:
            if re.search(pat, rep, re.I):
                err(rid, "invented_procedure", f"possible invented procedure: /{pat}/")
        for pat in ELIGIBLE:
            if re.search(pat, rep, re.I):
                warn(rid, "eligibility", f"possible assumed eligibility: /{pat}/")
        if re.search(r"\b\d{6,}\b", re.sub(r"BB\d{8}", "", norm_digits(rep))):
            err(rid, "invented_number", "reply contains a long number (phone/ID-like)")
        for oid in re.findall(r"BB\d{8}", rep):
            if oid != ents["order_id"] and not (set(cites) & {"KB-09"}):
                err(rid, "reply_id", f"reply mentions order id {oid} not in entities")
        # conditional support (English heuristic): no immediate handoff wording unless needs_support
        if not m["needs_support"] and lang == "en" and SUPPORT_TERM.search(rep) \
                and not re.search(r"\bif\b|\bwhen\b|\bonce\b|\bunless\b|can contact|can reach|verif|handled by|how to", rep, re.I):
            warn(rid, "conditional", "support mentioned without conditional wording although needs_support is false")
        # tags
        tags = m.get("style_tags", [])
        if "app_crash" in tags and not re.search(r"\bapp\b|অ্যাপ", rep, re.I):
            err(rid, "multi_issue", "app_crash record: reply does not address the app problem")
        if "multi_issue" in tags and len(re.findall(r"[.?!।]", rep)) < 2:
            err(rid, "multi_issue", "multi_issue record: reply too short to address two issues")
    return issues


def near_duplicates(ext_a, ext_b=None, threshold=0.85):
    """Pairs of messages that are (near) identical. ext_b given = cross-split leakage check."""
    out = []
    A = [(e["id"], e["message"].lower()) for e in ext_a]
    B = A if ext_b is None else [(e["id"], e["message"].lower()) for e in ext_b]
    for i, (ia, ma) in enumerate(A):
        start = i + 1 if ext_b is None else 0
        for ib, mb in B[start:]:
            if abs(len(ma) - len(mb)) > 0.4 * max(len(ma), len(mb)):
                continue
            sm = difflib.SequenceMatcher(None, ma, mb)
            if sm.real_quick_ratio() < threshold or sm.quick_ratio() < threshold:
                continue
            ratio = sm.ratio()
            if ratio >= threshold:
                out.append((ia, ib, round(ratio, 2)))
    return out


def stats(ext, rsp, kb):
    ct = Counter
    s = {}
    s["n"] = len(ext)
    s["by_intent"] = ct(e["label"]["intent"] for e in ext)
    s["by_lang"] = ct(e["label"]["language"] for e in ext)
    s["intent_lang"] = ct((e["label"]["intent"], e["label"]["language"]) for e in ext)
    s["by_diff"] = ct(e["meta"]["difficulty"] for e in ext)
    s["by_case"] = ct(e["meta"]["case_type"] for e in ext)
    s["by_rtype"] = ct(r["meta"]["reply_type"] for r in rsp)
    s["support"] = ct(e["label"]["intent"] for e in ext if e["meta"]["needs_support"])
    s["with_entity"] = sum(1 for e in ext if any(v is not None for v in e["label"]["entities"].values()))
    s["distractor"] = sum(1 for r in rsp if r["meta"].get("distractor_kb_ids"))
    s["tags"] = ct(t for e in ext for t in e["meta"]["style_tags"])
    s["kb_cited"] = ct(c for r in rsp for c in r["meta"]["cites_kb_ids"])
    s["kb_gold"] = ct(g for e in ext for g in e["gold_kb_ids"])
    s["kb_unused"] = sorted(set(kb) - set(s["kb_gold"]))
    s["distinct_msgs"] = len({e["message"].lower() for e in ext})
    s["distinct_replies"] = len({r["reply"] for r in rsp})
    return s


def md_table(counter_rows, cols, rowname):
    lines = [f"| {rowname} | " + " | ".join(cols) + " | total |", "|---|" + "---|" * (len(cols) + 1)]
    for rk, vals in counter_rows:
        lines.append(f"| {rk} | " + " | ".join(str(vals.get(c, 0)) for c in cols) + f" | {sum(vals.values())} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--rsp", required=True)
    ap.add_argument("--report")
    ap.add_argument("--title", default="Dataset validation")
    a = ap.parse_args()
    kb = load_kb()
    ext, rsp = load_jsonl(a.ext), load_jsonl(a.rsp)
    iss = validate(ext, rsp, kb)
    errs = [i for i in iss if i[0] == "error"]
    warns = [i for i in iss if i[0] == "warning"]
    print(f"{len(ext)} records, {len(errs)} errors, {len(warns)} warnings")
    for i in errs[:50]:
        print("ERROR", i[1], i[2], i[3])
    for i in warns[:50]:
        print("WARN ", i[1], i[2], i[3])


if __name__ == "__main__":
    main()
