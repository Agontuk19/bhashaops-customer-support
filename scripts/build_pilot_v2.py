"""Builds pilot v2 from pilot v1 by applying audited corrections (v1 files are never modified).

Reads : data/pilot/pilot_extraction_v1.jsonl, data/pilot/pilot_response_v1.jsonl, data/kb_v1.json
Writes: data/pilot/pilot_extraction_v2.jsonl, data/pilot/pilot_response_v2.jsonl,
        data/pilot/pilot_changes_v1_to_v2.json  (machine-readable change list used by the report)
Only records listed in FIX are changed. Everything else is copied unchanged.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIL = ROOT / "data" / "pilot"
KB = {c["id"]: c for c in json.load(open(ROOT / "data" / "kb_v1.json", encoding="utf-8"))}
ext1 = [json.loads(l) for l in open(PIL / "pilot_extraction_v1.jsonl", encoding="utf-8")]
rsp1 = [json.loads(l) for l in open(PIL / "pilot_response_v1.jsonl", encoding="utf-8")]

A, H, C, AB = "answer", "answer_with_handoff", "clarify", "abstain"

# n -> dict(why=..., reply=?, support=?, rtype=?, gold=?, cites=?, tags=?)   (n = record number 1..72)
FIX = {
    # ---- the five records flagged in review -------------------------------------------------------
    27: dict(why="Customer only says they want money back. Replaced the list of refund scenarios with one focused question.",
             reply="Apni ki kono prepaid order cancel korechen, naki delivery paoa kono item return korechen?",
             support=False, rtype=C, cites=[]),
    35: dict(why="Reply assumed all exchange conditions were met. The customer said they tried the item on, so 'unused' is unconfirmed.",
             reply="Size na mille delivery r 7 din er moddhe My Orders er Return/Exchange diye exchange er request korte paren. Tag ar packaging thaka bhalo, kintu ar ekta shorto ache: item ta unused hote hobe. Apni pore dekhechen bolechen, tai item ta unused obosthay ache kina seta apnake dekhe nite hobe. Shob shorto mille request korte paren.",
             support=False, rtype=A),
    36: dict(why="Reply implied a refund. Now: submit Return/Exchange within 7 days, support verifies the claim, no outcome promised.",
             reply="Bhul color pele delivery r 7 din er moddhe My Orders e giye order select kore Return/Exchange e click kore request korte hobe. Support team ei claim ta verify kore. Kon resolution hobe seta ami ekhane confirm korte pari na.",
             support=True, rtype=H, cites=["KB-25", "KB-22"]),
    42: dict(why="Message had two issues (money deducted, app crashing). Reply ignored the app problem and treated a calendar week as passed working days.",
             reply="I'm sorry about both problems. If money was deducted but no order was created, the amount is automatically reversed within 3-5 working days (weekends and public holidays aren't counted). If it hasn't been returned after that time, please contact the support team with your transaction ID so they can verify the payment. For the app crashing, I don't have troubleshooting steps, so please contact the support team through the Help section of the BazarBox app or website and describe the problem.",
             support=True, rtype=H, gold=["KB-13", "KB-14", "KB-41", "KB-42"], tags=["multi_issue", "app_crash", "kb_gap"]),
    63: dict(why="Reply did not claim colour availability is on the product page (KB does not say so). Dynamic stock/price pointers are a supported answer, not an abstain.",
             reply="Ami stock check korte pari na, dam o bolte pari na, ar kon kon color ache ta-o confirm korte pari na. Stock, dam, specification ar onnanno details protita product er page e deya thake, tai page ta dekhe nin.",
             support=False, rtype=A, cites=["KB-35", "KB-36"], tags=["kb_gap"]),
    # ---- found while auditing all 72 records against the v2 rules ----------------------------------
    6: dict(why="Contact-support sentence is conditional ('if it is past that time'), so no immediate handoff.", support=False, rtype=A),
    10: dict(why="8 calendar days, location unknown: not provably past 3-5 working days. Reply is already conditional.", support=False, rtype=A),
    13: dict(why="8 calendar days, location unknown: not provably past the window. Reply is already conditional.", support=False, rtype=A),
    14: dict(why="6 calendar days outside Dhaka can still be within 3-5 working days. Reply no longer implies the order is late.",
             reply="Orders outside Dhaka usually arrive within 3-5 working days, and weekends and public holidays aren't counted, so 6 days may still be within the standard delivery time. I can't see your order. If it hasn't arrived after 3-5 working days, please contact the support team with your order ID BB40219875 so they can look into it.",
             support=False, rtype=A),
    15: dict(why="3 calendar days in Dhaka is not provably late. Reply is already conditional.", support=False, rtype=A),
    16: dict(why="7 calendar days, location unknown: not provably past the window. Reply is already conditional.", support=False, rtype=A),
    20: dict(why="Refund time counts from when BazarBox receives the returned item, not from sending. Receipt is unconfirmed, so the support instruction is conditional.",
             reply="Nagad পেমেন্টের রিফান্ড BazarBox রিটার্ন করা পণ্য হাতে পাওয়ার পর ৩-৫ কর্মদিবসের মধ্যে ইস্যু করা হয় (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)। সময় গণনা শুরু হয় BazarBox পণ্যটি হাতে পাওয়ার দিন থেকে, আপনি যেদিন পাঠিয়েছেন সেদিন থেকে নয়। পণ্য পৌঁছানোর পর ৩-৫ কর্মদিবস পার হয়ে গেলে অনুগ্রহ করে অর্ডার আইডি BB66021348 দিয়ে সাপোর্ট টিমের সাথে যোগাযোগ করুন। আমি রিফান্ডের অবস্থা দেখতে পারি না।",
             support=False, rtype=A, gold=["KB-30", "KB-33", "KB-41"]),
    26: dict(why="'12 days since return' is calendar days since sending. Refund time counts working days from receipt, so the support instruction is conditional.",
             reply="Card payment er refund returned item BazarBox e pouchanor por 7-10 working day er moddhe deya hoy (weekend ar sorkari chutir din dhora hoy na). Somoy gona shuru hoy BazarBox item ta pawar por theke, apni jedin pathiyechen sedin theke noy. Item pouchanor por 7-10 working day par hoye gele order ID BB77310425 soho support team er sathe jogajog korun. Ami refund status dekhte pari na.",
             support=False, rtype=A),
    38: dict(why="8 calendar days is not provably past 3-5 working days. Support instruction made conditional.",
             reply="অর্ডার তৈরি না হলে কেটে নেওয়া টাকা ৩-৫ কর্মদিবসের মধ্যে স্বয়ংক্রিয়ভাবে ফেরত যাওয়ার কথা (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)। ৩-৫ কর্মদিবস পার হয়েও টাকা না এলে অনুগ্রহ করে আপনার bKash ট্রানজ্যাকশন আইডিসহ সাপোর্ট টিমের সাথে যোগাযোগ করুন, তারা পেমেন্ট যাচাই করবে।",
             support=False, rtype=A),
    45: dict(why="6 calendar days is not provably past 3-5 working days. Reply is already conditional.", support=False, rtype=A),
    48: dict(why="Message had a secondary complaint (5 days, not arrived). Added the delivery-time policy so it is not silently ignored.",
             reply="শিপ হওয়ার আগে হলে My Orders থেকে Cancel-এ ক্লিক করে বিনামূল্যে অর্ডার ক্যানসেল করতে পারবেন, আর প্রিপেইড অর্ডারের টাকা মূল পেমেন্ট মাধ্যমে ফেরত যায়। শিপ হয়ে গেলে অর্ডার ক্যানসেল করা যায় না; ডেলিভারির পর ৭ দিনের মধ্যে রিটার্ন করা যায়। আমি নিজে ক্যানসেল করতে পারি না। ডেলিভারি দেরির বিষয়ে: ঢাকার ভেতরে সাধারণত ১-২ কর্মদিবস এবং ঢাকার বাইরে ৩-৫ কর্মদিবসের মধ্যে অর্ডার পৌঁছায় (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
             gold=["KB-17", "KB-19", "KB-18", "KB-37", "KB-04", "KB-05", "KB-41"], tags=["multi_issue"]),
    55: dict(why="Directing to the product page for a dynamic price is a supported answer (KB-36), not an abstain.", rtype=A),
    57: dict(why="Directing to the product page for live stock is a supported answer (KB-35), not an abstain.", rtype=A),
    58: dict(why="Reply assumed this specific product counts as electronics and is covered. Now hedged and points to product details.",
             reply="Electronics products come with a 6-month seller warranty. I can't confirm whether this specific product is covered, so please check its product page for its details.",
             gold=["KB-34", "KB-36"]),
    60: dict(why="Directing to the product page for live stock is a supported answer (KB-35), not an abstain.", rtype=A),
    62: dict(why="Reply assumed this specific product is covered. Now hedged and points to product details.",
             reply="Electronics product e 6 mash er seller warranty thake. Apnar headphone ta ei warranty r moddhe pore kina ami confirm korte pari na; product er page e product details deya thake, shekhane dekhe nin.",
             gold=["KB-34", "KB-36"]),
    66: dict(why="Reply claimed a verification policy for unauthorized orders that the KB does not state. Now says no specific guidance exists, escalates, and flags the KB gap.",
             reply="অ্যাকাউন্টের নিরাপত্তা নিয়ে আমার কাছে কোনো নির্দিষ্ট নির্দেশনা নেই। যাচাইয়ের প্রয়োজন হয় এমন বিষয় BazarBox সাপোর্ট টিমের কাছে পাঠানো হয়, তাই অনুগ্রহ করে অ্যাপ বা ওয়েবসাইটের Help সেকশনের মাধ্যমে সাপোর্ট টিমের সাথে যোগাযোগ করুন এবং অর্ডার আইডি হাতের কাছে রাখুন।",
             tags=["kb_gap", "account_security"]),
    30: dict(why="No wording change. Flagged a KB gap: nothing says what to do for a wrong item reported after the 7-day window.", tags=["kb_gap"]),
    72: dict(why="No wording change. Flagged a KB gap: no hotline number or support hours in the KB.", tags=["kb_gap"]),
}

DISTRACT_FALLBACK = "KB-01"


def chunk(cid):
    c = KB[cid]
    return {"id": cid, "title": c["title"], "text": c["text"]}


out_e, out_r, changes = [], [], []
for n, (e1, r1) in enumerate(zip(ext1, rsp1), 1):
    e, r = copy.deepcopy(e1), copy.deepcopy(r1)
    fx = FIX.get(n)
    old = dict(reply=r1["reply"], reply_type=r1["meta"]["reply_type"], needs_support=e1["meta"]["needs_support"],
               gold=e1["gold_kb_ids"], cites=r1["meta"]["cites_kb_ids"])
    if fx:
        if "gold" in fx:
            e["gold_kb_ids"] = fx["gold"]
        if "reply" in fx:
            r["reply"] = fx["reply"]
        if "support" in fx:
            e["meta"]["needs_support"] = fx["support"]
            r["meta"]["needs_support"] = fx["support"]
        if "rtype" in fx:
            r["meta"]["reply_type"] = fx["rtype"]
        if "tags" in fx:
            e["meta"]["style_tags"] = e["meta"]["style_tags"] + [t for t in fx["tags"] if t not in e["meta"]["style_tags"]]
    # cites default to gold unless overridden (v1 convention); keep ids in gold order
    r["meta"]["cites_kb_ids"] = (fx or {}).get("cites", e["gold_kb_ids"])
    # rebuild the context so it always equals gold + (distractor, same position as v1)
    dis = [d for d in r1["meta"]["distractor_kb_ids"] if d not in e["gold_kb_ids"]]
    if r1["meta"]["distractor_kb_ids"] and not dis:
        dis = [DISTRACT_FALLBACK]
    front = bool(r1["input"]["context"]) and r1["input"]["context"][0]["id"] in r1["meta"]["distractor_kb_ids"]
    ctx = [chunk(g) for g in e["gold_kb_ids"]]
    for d in dis:
        ctx.insert(0, chunk(d)) if front else ctx.append(chunk(d))
    r["input"]["context"] = ctx
    r["meta"]["distractor_kb_ids"] = dis
    # reply_type / needs_support convention (spec v2): needs_support <=> answer_with_handoff
    r["meta"]["needs_support"] = e["meta"]["needs_support"]
    for rec in (e, r):
        rec["meta"]["review_status"] = "unreviewed"
    e["id"] = f"pilot-ext-{n:04d}"
    r["id"] = f"pilot-rsp-{n:04d}"
    r["extraction_id"] = e["id"]
    # reply_type follows needs_support unless it is clarify/abstain
    if e["meta"]["needs_support"]:
        r["meta"]["reply_type"] = H
    elif r["meta"]["reply_type"] == H:
        r["meta"]["reply_type"] = A
    out_e.append(e)
    out_r.append(r)
    new = dict(reply=r["reply"], reply_type=r["meta"]["reply_type"], needs_support=e["meta"]["needs_support"],
               gold=e["gold_kb_ids"], cites=r["meta"]["cites_kb_ids"])
    delta = {k: [old[k], new[k]] for k in old if old[k] != new[k]}
    if delta or fx:
        changes.append({"n": n, "id": r["id"], "why": (fx or {}).get("why", "metadata normalised to spec v2"),
                        "changed_fields": sorted(delta)})

with open(PIL / "pilot_extraction_v2.jsonl", "w", encoding="utf-8") as fe, \
        open(PIL / "pilot_response_v2.jsonl", "w", encoding="utf-8") as fr:
    for e, r in zip(out_e, out_r):
        fe.write(json.dumps(e, ensure_ascii=False) + "\n")
        fr.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(changes, open(PIL / "pilot_changes_v1_to_v2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"wrote v2 pilot: {len(out_e)} records, {len(changes)} changed")
