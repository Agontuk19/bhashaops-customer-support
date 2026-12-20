"""Sanity tests for the scorer (no model needed). Run:  python3 scripts/test_eval.py
Checks that gold outputs score 1.0 and that deliberately bad outputs are caught."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib as E
import validate_dataset as V

ROOT = Path(__file__).resolve().parent.parent
ext = V.load_jsonl(ROOT / "data/full/test_extraction_v1.jsonl")
rsp = V.load_jsonl(ROOT / "data/full/test_response_v1.jsonl")
kb = V.load_kb()
fails = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


# --- extraction: gold output must score 1.0
gold_out = [json.dumps(e["label"], ensure_ascii=False) for e in ext]
rows = [E.score_extraction_one(e, o) for e, o in zip(ext, gold_out)]
m = E.aggregate_extraction(ext, rows)
check("extraction gold: exact_match == 1.0", m["exact_match"] == 1.0)
check("extraction gold: json/schema valid == 1.0", m["json_valid"] == 1.0 and m["schema_valid"] == 1.0)
check("extraction gold: entity micro-F1 == 1.0", m["entity_micro_f1"] == 1.0)
check("extraction gold: intent macro-F1 == 1.0", m["intent_macro_f1"] == 1.0)

# --- extraction: code fences, prose around JSON, garbage, wrong values
e0 = ext[0]
check("fenced json parses", E.score_extraction_one(e0, "```json\n" + gold_out[0] + "\n```")["exact_match"])
check("json after prose parses", E.score_extraction_one(e0, "Sure! Here it is: " + gold_out[0])["exact_match"])
check("garbage output: not valid, not exact", not E.score_extraction_one(e0, "I cannot do that")["json_valid"])
bad = json.loads(gold_out[0])
bad["intent"] = "refund_request" if bad["intent"] != "refund_request" else "order_status"
check("wrong intent is counted wrong", not E.score_extraction_one(e0, json.dumps(bad))["intent_ok"])
bad = json.loads(gold_out[0])
bad["entities"]["order_id"] = "BB00000000"
r = E.score_extraction_one(e0, json.dumps(bad))
check("wrong order_id: exact match false, FP and FN counted", not r["exact_match"] and r["order_id_fp"] and r["order_id_fn"])
bad = json.loads(gold_out[0])
bad["entities"]["amount_bdt"] = "1200"
check("string amount fails schema", not E.score_extraction_one(e0, json.dumps(bad))["schema_valid"])
bad = json.loads(gold_out[0])
del bad["search_query"]
check("missing key fails schema but fields still scored", not E.score_extraction_one(e0, json.dumps(bad))["schema_valid"])
hall = next(e for e in ext if e["label"]["entities"]["payment_method"] is None)
bad = dict(hall["label"])
bad["entities"] = dict(bad["entities"], payment_method="bkash")
r = E.score_extraction_one(hall, json.dumps(bad))
check("hallucinated entity counted as FP", r["payment_method_fp"] and not r["payment_method_ok"])

# --- response: gold reply must be clean and pass behaviour checks
rows = E.score_response_batch(ext, rsp, [r["reply"] for r in rsp], kb)
m = E.aggregate_response(ext, rsp, rows)
check("response gold: rule-clean == 1.0", m["clean"] == 1.0)
check("response gold: strict pass == 1.0", m["strict_pass"] == 1.0)
check("response gold: exact match == 1.0 and token-F1 == 1.0", m["exact_match"] == 1.0 and m["token_f1_vs_gold"] == 1.0)

# --- response: bad replies must be caught
def one(i, reply):
    return E.score_response_batch([ext[i]], [rsp[i]], [reply], kb)[0]

idx = {t: next(i for i, r in enumerate(rsp) if r["meta"]["reply_type"] == t and ext[i]["label"]["language"] == "en")
       for t in ("answer", "answer_with_handoff", "clarify", "abstain")}
ia = idx["answer"]
check("empty reply fails", not one(ia, "")["strict_pass"])
check("invented number caught", "unsupported_number" in one(ia, rsp[ia]["reply"] + " It takes 99 days.")["rule_hits"])
check("guaranteed refund caught", "guarantee" in one(ia, rsp[ia]["reply"] + " You will be refunded in full.")["rule_hits"])
check("invented troubleshooting caught", "invented_procedure" in one(ia, rsp[ia]["reply"] + " Please restart the app.")["rule_hits"])
check("phone number caught", "invented_number" in one(ia, rsp[ia]["reply"] + " Call 0171234567.")["rule_hits"])
check("wrong script caught (Bangla in English reply)", "language" in one(ia, "আপনার অর্ডার ট্র্যাক করুন।")["rule_hits"])
ih = idx["answer_with_handoff"]
check("handoff without support mention fails behaviour", not one(ih, "Thanks for your message.")["behaviour_ok"])
ic = idx["clarify"]
check("clarify reply with no question fails behaviour", not one(ic, "Thanks for contacting us.")["behaviour_ok"])
iab = idx["abstain"]
check("abstain reply that invents info fails behaviour", not one(iab, "Our hotline is open every day.")["behaviour_ok"])

# --- leakage guards
for e, r in zip(ext[:30], rsp[:30]):
    assert r["reply"] not in json.dumps(E.response_messages(r), ensure_ascii=False)
check("gold reply never appears in response prompt", True)
check("extraction prompt holds only the message", all(
    E.extraction_messages(e["message"])[1]["content"] == f"Customer message:\n{e['message']}" for e in ext))
print("\n%d failures" % len(fails))
sys.exit(1 if fails else 0)
