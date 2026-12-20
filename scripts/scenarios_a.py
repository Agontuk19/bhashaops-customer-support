"""Scenarios for order_status, delivery_delay, refund_request, return_exchange (spec v2).

Each scenario: 3 customer phrasings per language. Index 0 and 1 are train-only, index 2 is test-only.
`plan(ctx)` returns the reply atoms, support flag, reply kind and the English search_query.
"""
from gen_lib import (delay_exceeds, prepaid_atom, refund_atom, win_atom)

SCENARIOS = []


def S(**kw):
    kw.setdefault("tags", [])
    kw.setdefault("emp", False)
    SCENARIOS.append(kw)


def zq(c):
    return {"dhaka": " inside Dhaka", "outside": " outside Dhaka"}.get(c.zone, "")


def pm_en(c):
    return {"bkash": "bKash", "nagad": "Nagad", "card": "card", "cod": "COD"}.get(c.pm, "")


def plan(atoms, query, support=False, kind="answer", extra=None, tags=None):
    return dict(atoms=atoms, query=query, support=support, kind=kind, gold_extra=extra or [], tags=tags or [])


# =========================================================================== order_status
S(id="os_track", intent="order_status", diff="easy", case="standard", p_oid=0.4,
  cores={"en": ["How do I track my order?", "Where can I see the status of my order?", "Is there a way to follow my order after I place it?"],
         "bn": ["আমার অর্ডারটা এখন কোথায় আছে, দেখব কীভাবে?", "অর্ডারের স্ট্যাটাস কোথায় দেখতে পাব?", "অর্ডার করার পর সেটা ট্র্যাক করার উপায় কী?"],
         "banglish": ["amar order ta kothay ase, kivabe dekhbo?", "order er status kothay dekhte pabo?", "order dewar por track korar kono upay ache?"]},
  plan=lambda c: plan(["TRACK"], "how to track an order"))

S(id="os_find_id", intent="order_status", diff="easy", case="standard", p_oid=0.0,
  cores={"en": ["Where do I find my order ID?", "I can't find my order number anywhere. Where is it?", "What does the order ID look like and where can I see it?"],
         "bn": ["অর্ডার আইডি কোথায় পাব?", "আমি অর্ডার নম্বরটা কোথাও খুঁজে পাচ্ছি না, কোথায় দেখব?", "অর্ডার আইডি দেখতে কেমন হয় আর কোথায় পাওয়া যায়?"],
         "banglish": ["order ID ta kothay pabo?", "order number ta kothao khuje pacchi na, kothay dekhbo?", "order ID dekhte kemon ar kothay thake?"]},
  plan=lambda c: plan(["ORDERID_FMT", "TRACK"], "where to find the order ID"))

S(id="os_recent", intent="order_status", diff="medium", case="standard", p_oid=0.5, p_city=0.7,
  d=lambda c: c.rng.randint(0, 1) if c.zone in (None, "dhaka") else c.rng.randint(0, 3),
  cores={"en": ["I placed an order {dago} and the status still says processing. Is that normal?", "I ordered {dago}. What is the current status of my order?", "Order placed {dago}. Can you tell me where it is right now?"],
         "bn": ["আমি {dago} অর্ডার করেছি, স্ট্যাটাস এখনো প্রসেসিং দেখাচ্ছে। এটা কি স্বাভাবিক?", "{dago} অর্ডার দিয়েছি। এখন অর্ডারটা কোন অবস্থায় আছে?", "অর্ডার করেছি {dago}, এখন কী অবস্থা বলতে পারবেন?"],
         "banglish": ["ami {dago} order korsi, status ekhono processing dekhay. eta ki normal?", "{dago} order dilam. ekhon order ta kon obosthay ache?", "{dago} order dichi, ekhon ki obostha bolte parben?"]},
  plan=lambda c: plan([win_atom(c.zone), "ON_SCHEDULE", "TRACK"], f"order status for a recently placed order{zq(c)}"))

S(id="os_not_updated", intent="order_status", diff="hard", case="ambiguous", p_oid=0.5, p_city=0.3,
  cores={"en": ["The tracking page hasn't changed since yesterday. Where is my order?", "My order status looks the same as before, is something wrong?", "The status isn't updating. What does that mean?"],
         "bn": ["ট্র্যাকিং পেজে গতকাল থেকে কোনো আপডেট নেই। আমার অর্ডার কোথায়?", "অর্ডারের স্ট্যাটাস অনেকক্ষণ ধরে একই দেখাচ্ছে, কোনো সমস্যা হয়েছে কি?", "স্ট্যাটাস আপডেট হচ্ছে না, এর মানে কী?"],
         "banglish": ["tracking page e gotokal theke kono update nai. amar order kothay?", "order er status onekkhon dhore ekoi dekhay, kono somossha hoyeche ki?", "status update hocche na, er mane ki?"]},
  plan=lambda c: plan(["TRACK", "ON_SCHEDULE", win_atom(c.zone), "IF_LATE"], f"order status not updating in tracking{zq(c)}"))

S(id="os_vague", intent="order_status", diff="medium", case="missing_info", p_oid=0.0,
  cores={"en": ["Any update on my order?", "What's happening with my order?", "Order update please"],
         "bn": ["অর্ডারটার কী খবর?", "আমার অর্ডারের কী অবস্থা?", "অর্ডারের আপডেট জানান"],
         "banglish": ["order er ki khobor?", "amar order er ki obostha?", "order update den"]},
  plan=lambda c: plan(["TRACK", "ORDERID_FMT"], "order status update"))

S(id="os_check_for_me", intent="order_status", diff="medium", case="standard", p_oid=0.8,
  cores={"en": ["Can you check my order status for me?", "Could you look up my order and tell me when it will arrive?", "Please tell me where my order is, I don't have time to open the app."],
         "bn": ["আপনি কি আমার অর্ডারের স্ট্যাটাসটা দেখে বলতে পারবেন?", "আপনি অর্ডারটা দেখে জানাতে পারবেন কবে আসবে?", "অ্যাপ খোলার সময় নেই, আপনিই বলে দিন অর্ডারটা কোথায়।"],
         "banglish": ["apni ki amar order er status dekhe bolte parben?", "order ta dekhe janaben kobe ashbe?", "app khular somoy nai, apnei bole din order ta kothay."]},
  plan=lambda c: plan(["CANT_VIEW", "TRACK"], "ask the assistant to check order status"))

S(id="os_when_arrive", intent="order_status", diff="easy", case="standard", p_oid=0.3, p_city=0.3,
  cores={"en": ["When will my order reach me?", "How long does delivery to {city} usually take?", "How many days until I get my order?"],
         "bn": ["আমার অর্ডার কবে হাতে পাব?", "{cityloc} ডেলিভারি পেতে কত দিন লাগে?", "অর্ডার হাতে পেতে আর কত দিন বাকি?"],
         "banglish": ["amar order kobe pabo?", "{city} e delivery pete koto din lage?", "order hate pete ar koto din baki?"]},
  plan=lambda c: plan([win_atom(c.zone), "TRACK"], f"expected delivery time{zq(c)}"))

# =========================================================================== delivery_delay
def dd_plan(c, days, extra_atoms=(), tags=None, support_override=None):
    ex = delay_exceeds(days, c.zone)
    atoms = [win_atom(c.zone), *extra_atoms, "LATE_NOW" if ex else "IF_LATE"]
    return plan(atoms, f"order not delivered after {days} days{zq(c)}", support=ex, tags=tags)


S(id="dd_late_days", intent="delivery_delay", diff="easy", case="standard", p_oid=0.5, p_city=0.5, emp=True, d=(2, 13),
  cores={"en": ["My order hasn't arrived yet. It's been {d} days.", "Ordered {d} days ago and still nothing. Where is it?", "{d} days since I ordered and no delivery yet."],
         "bn": ["আমার অর্ডার এখনো আসেনি। {d} দিন হয়ে গেল।", "{d} দিন আগে অর্ডার দিয়েছি, এখনো কিছুই পাইনি। কোথায় আটকে আছে?", "অর্ডার দেওয়ার {d} দিন পার হয়ে গেছে, ডেলিভারি আসেনি।"],
         "banglish": ["amar order ekhono ashe nai. {d} din hoye gelo.", "{d} din age order dilam, ekhono kichui pai nai. kothay atke ache?", "order dewar {d} din par hoye geche, delivery ashe nai."]},
  plan=lambda c: dd_plan(c, c.d))

S(id="dd_late_city", intent="delivery_delay", diff="medium", case="standard", p_oid=0.7, emp=True, d=(2, 12),
  cores={"en": ["My order to {city} is late. {d} days now and it still hasn't come.", "I'm in {city} and my order hasn't been delivered after {d} days. Why the delay?", "Order for {city} delivery, {d} days and no sign of it."],
         "bn": ["{city} এর ঠিকানায় অর্ডার দিয়েছিলাম, {d} দিন হয়ে গেল এখনো পৌঁছায়নি।", "আমি {cityloc} থাকি। {d} দিনেও অর্ডার পাইনি, দেরি হচ্ছে কেন?", "{d} দিন আগে {city} এর ঠিকানায় অর্ডার করেছি, ডেলিভারি পাইনি।"],
         "banglish": ["{city} e order dilam, {d} din hoye gelo ekhono pouchay nai.", "ami {city} te thaki. {d} din hoye gelo order pai nai, deri hocche keno?", "{d} din age {city} er address e order korsi, delivery ashe nai."]},
  plan=lambda c: dd_plan(c, c.d))

S(id="dd_working_days", intent="delivery_delay", diff="medium", case="standard", p_oid=0.5, p_city=0.5, emp=True,
  wd=lambda c: c.rng.randint(3, 6) if c.zone == "dhaka" else c.rng.randint(6, 8),
  cores={"en": ["It's been {wd} working days since I ordered and I still haven't received it.", "{wd} working days have passed and my order hasn't arrived.", "I've waited {wd} working days for my order now. Still nothing."],
         "bn": ["অর্ডারের পর {wd} কর্মদিবস পার হয়ে গেছে, এখনো পাইনি।", "{wd} কর্মদিবস অপেক্ষা করেছি, অর্ডার আসেনি।", "{wd} কর্মদিবস হয়ে গেল অথচ ডেলিভারি পাইনি।"],
         "banglish": ["order dewar {wd} working day par hoye geche, ekhono pai nai.", "{wd} working day opekkha korlam, order ashe nai.", "{wd} working day hoye gelo ar delivery pai nai."]},
  plan=lambda c: plan([win_atom(c.zone), "LATE_NOW"], f"order not delivered after {c.wd} working days{zq(c)}", support=True))

S(id="dd_long_noisy", intent="delivery_delay", diff="hard", case="noisy", p_oid=0.5, p_city=0.3, emp=True, tags=["angry"],
  d=(11, 20),
  cores={"en": ["{d} days and my order STILL hasn't come!! This is ridiculous", "Worst service. {d} days, no delivery, no update.", "Ordered {d} days ago, nothing. What kind of service is this?"],
         "bn": ["{d} দিন হয়ে গেল অর্ডার আসেনি!! এ কেমন সার্ভিস?", "{d} দিনেও ডেলিভারি নেই, কোনো আপডেটও নেই। বিরক্ত লাগছে।", "{d} দিন আগে অর্ডার করেছি, কিছুই পাইনি। কী হচ্ছে এটা?"],
         "banglish": ["{d} din hoye gelo order ashe nai!! eta kemon service?", "{d} din e delivery nai, kono update o nai. birokto lagche.", "{d} din age order korsi, kichui pai nai. ki hocche eta?"]},
  plan=lambda c: dd_plan(c, c.d))

S(id="dd_impatient", intent="delivery_delay", diff="medium", case="ambiguous", p_oid=0.4, p_city=0.5,
  d=lambda c: c.rng.randint(1, 2) if c.zone in (None, "dhaka") else c.rng.randint(1, 3),
  cores={"en": ["I ordered {dago} and it's not here yet. Why is it so slow?", "Ordered {dago} and still nothing. Is something wrong?", "My order from {dago} hasn't arrived. Is it delayed?"],
         "bn": ["{dago} অর্ডার করেছি, এখনো এল না। এত দেরি কেন?", "{dago} অর্ডার দিয়েছি তবুও পাইনি। কোনো সমস্যা হয়েছে?", "{dago} করা অর্ডার এখনো আসেনি। দেরি হচ্ছে নাকি?"],
         "banglish": ["{dago} order korsi, ekhono ashe nai. eto deri keno?", "{dago} order dilam tobuo pai nai. kono somossha hoyeche?", "{dago} kora order ekhono ashe nai. deri hocche naki?"]},
  plan=lambda c: plan([win_atom(c.zone), "ON_SCHEDULE", "IF_LATE"], f"order not arrived {c.d} days after ordering{zq(c)}"))

S(id="dd_delay_track", intent="delivery_delay", diff="hard", case="multi_intent", p_oid=0.4, p_city=0.3, emp=True,
  tags=["multi_issue"], d=(3, 12),
  cores={"en": ["My order is late and I can't figure out how to track it. {d} days already.", "{d} days and no delivery. Also, where do I even check the status?", "Order hasn't come in {d} days, and I don't know how to see its tracking."],
         "bn": ["অর্ডার আসতে দেরি হচ্ছে, {d} দিন হয়ে গেল। আর ট্র্যাক কীভাবে করব সেটাও বুঝতে পারছি না।", "{d} দিনেও ডেলিভারি পাইনি। তাছাড়া স্ট্যাটাস কোথায় দেখব?", "{d} দিন ধরে অর্ডার আসছে না, ট্র্যাকিংও কীভাবে দেখব জানি না।"],
         "banglish": ["order ashte deri hocche, {d} din hoye gelo. ar track kivabe korbo seta o bujhchi na.", "{d} din e delivery pai nai. ar status kothay dekhbo?", "{d} din dhore order ashche na, tracking o kivabe dekhbo jani na."]},
  plan=lambda c: dd_plan(c, c.d, extra_atoms=("TRACK",), tags=["multi_issue"]))

S(id="dd_why_slow", intent="delivery_delay", diff="easy", case="standard", p_oid=0.2, p_city=0.4,
  cores={"en": ["Why is delivery taking so long? How many days should it normally take?", "What's the normal delivery time? Mine seems slow.", "Isn't delivery supposed to be quick? How long is it meant to take?"],
         "bn": ["ডেলিভারি এত দেরি হচ্ছে কেন? সাধারণত কত দিন লাগার কথা?", "ডেলিভারির স্বাভাবিক সময় কত? আমারটা ধীর মনে হচ্ছে।", "ডেলিভারি তো দ্রুত হওয়ার কথা, কত দিনের মধ্যে আসার কথা?"],
         "banglish": ["delivery eto deri hocche keno? shadharonoto koto din lagar kotha?", "delivery r normal somoy koto? amar ta slow mone hocche.", "delivery to druto hoy, koto diner moddhe ashar kotha?"]},
  plan=lambda c: plan([win_atom(c.zone), "IF_LATE"], f"normal delivery time, delivery feels slow{zq(c)}"))

# =========================================================================== refund_request
S(id="rr_time_returned", intent="refund_request", diff="easy", case="standard", p_oid=0.2, p_pm_clause=0.5,
  cores={"en": ["When will I get my money back for the item I returned?", "How long does a refund take after a return?", "I returned my order. When will the refund come?"],
         "bn": ["ফেরত দেওয়া পণ্যের টাকা কবে পাব?", "রিটার্নের পর রিফান্ড পেতে কত দিন লাগে?", "পণ্য রিটার্ন করেছি, রিফান্ড কবে আসবে?"],
         "banglish": ["return kora product er taka kobe pabo?", "return er por refund pete koto din lage?", "product return korechi, refund kobe ashbe?"]},
  plan=lambda c: plan(["REFUND_AFTER", refund_atom(c.pm)], f"refund time for a returned item {pm_en(c)}".strip()))

S(id="rr_cancel_time", intent="refund_request", diff="medium", case="standard", p_oid=0.2,
  cores={"en": ["I cancelled my order and paid with {pm}. When will the money come back?", "How long until I get a refund for a cancelled {pm} order?", "Cancelled an order I'd paid for via {pm}. When do I get my money back?"],
         "bn": ["অর্ডার ক্যানসেল করেছি, পেমেন্ট করেছিলাম {pm} দিয়ে। টাকা কবে ফেরত পাব?", "{pm} দিয়ে পেমেন্ট করা অর্ডার ক্যানসেল করেছি, রিফান্ড পেতে কত দিন লাগবে?", "আগে থেকে {pm} দিয়ে টাকা দিয়েছিলাম, অর্ডার ক্যানসেল করেছি। টাকা কখন আসবে?"],
         "banglish": ["order cancel korechi, payment korechilam {pm} diye. taka kobe ferot pabo?", "{pm} diye payment kora order cancel korechi, refund pete koto din lagbe?", "age {pm} diye taka diyechilam, order cancel korechi. taka kokhon ashbe?"]},
  plan=lambda c: plan([prepaid_atom(c.pm)], f"refund time after cancelling a prepaid order paid with {pm_en(c)}"))

S(id="rr_not_received_cond", intent="refund_request", diff="medium", case="standard", p_oid=0.6, p_pm_clause=0.8, emp=True,
  d=(3, 14),
  cores={"en": ["I sent back my order {d} days ago and haven't got my refund yet.", "It's been {d} days since I returned the item and still no refund.", "Returned my product {d} days ago. Where's my refund?"],
         "bn": ["{d} দিন আগে পণ্য ফেরত পাঠিয়েছি, রিফান্ড এখনো পাইনি।", "পণ্য রিটার্ন করার {d} দিন পার হয়ে গেল, টাকা ফেরত আসেনি।", "{d} দিন আগে রিটার্ন দিয়েছি। আমার রিফান্ড কোথায়?"],
         "banglish": ["{d} din age product ferot pathiyechi, refund ekhono pai nai.", "item return korar {d} din hoye gelo, taka ferot ashe nai.", "{d} din age return dilam. amar refund kothay?"]},
  plan=lambda c: plan(["CLOCK_FROM_RECEIPT", refund_atom(c.pm), "REFUND_LATE"], "refund not received after returning an item", extra=["KB-33"]))

S(id="rr_not_received_confirmed", intent="refund_request", diff="hard", case="standard", p_oid=0.8, p_pm_clause=1.0, emp=True,
  wd=lambda c: c.rng.randint(6, 8) if c.pm in ("bkash", "nagad") else c.rng.randint(11, 13),
  cores={"en": ["BazarBox confirmed they received my return {wd} working days ago and I still have no refund.", "My return reached BazarBox over {wd} working days ago and the refund hasn't come.", "Return was received {wd} working days back, no refund yet."],
         "bn": ["BazarBox আমার রিটার্ন হাতে পাওয়ার কনফার্মেশন দিয়েছে {wd} কর্মদিবস আগে, তবুও রিফান্ড পাইনি।", "আমার রিটার্ন পণ্য BazarBox-এ পৌঁছেছে {wd} কর্মদিবসের বেশি হয়ে গেল, রিফান্ড আসেনি।", "রিটার্ন রিসিভ হয়েছে {wd} কর্মদিবস আগে, এখনো টাকা পাইনি।"],
         "banglish": ["BazarBox amar return pawar confirmation diyeche {wd} working day age, tobuo refund pai nai.", "amar return product BazarBox e pouchaise {wd} working day er beshi hoye gelo, refund ashe nai.", "return receive hoyeche {wd} working day age, ekhono taka pai nai."]},
  plan=lambda c: plan([refund_atom(c.pm), "REFUND_LATE_NOW"], "refund not received after returned item was received", support=True))

S(id="rr_cod_cancel", intent="refund_request", diff="medium", case="ambiguous", p_oid=0.2, force_pm="cod", tags=["cod_edge"],
  cores={"en": ["I cancelled my COD order. Will I get a refund?", "Cancelling a cash on delivery order, how do I get my money back?", "Do I get any money back if I cancel a COD order?"],
         "bn": ["COD অর্ডার ক্যানসেল করলে কি টাকা ফেরত পাব?", "ক্যাশ অন ডেলিভারি অর্ডার ক্যানসেল করেছি, টাকা কীভাবে ফেরত পাব?", "COD অর্ডার বাতিল করলে কি কোনো টাকা ফেরত আসে?"],
         "banglish": ["COD order cancel korle ki taka ferot pabo?", "cash on delivery order cancel korechi, taka kivabe ferot pabo?", "COD order cancel korle kono taka ferot ashe?"]},
  plan=lambda c: plan(["COD_CANCEL"], "refund when cancelling a Cash on Delivery order", extra=["KB-17"]))

S(id="rr_cod_return", intent="refund_request", diff="medium", case="standard", p_oid=0.4, force_pm="cod", tags=["cod_edge"],
  cores={"en": ["I returned my COD order. How do I get my refund when I paid in cash?", "Paid cash on delivery and then returned the item. How will I get my money back?", "Sent back a COD order, how does the refund work?"],
         "bn": ["COD অর্ডার রিটার্ন করেছি। ক্যাশে টাকা দিয়েছিলাম, রিফান্ড কীভাবে পাব?", "ক্যাশ অন ডেলিভারিতে নিয়েছিলাম, পণ্য ফেরত দিয়েছি। টাকা কীভাবে ফেরত পাব?", "COD অর্ডার ফেরত পাঠিয়েছি, রিফান্ডের নিয়ম কী?"],
         "banglish": ["COD order return korechi. cash e taka diyechilam, refund kivabe pabo?", "cash on delivery te niyechilam, product ferot diyechi. taka kivabe ferot pabo?", "COD order ferot pathaisi, refund er niyom ki?"]},
  plan=lambda c: plan(["COD_RETURN_REFUND", "REFUND_AFTER"], "refund for a returned Cash on Delivery order", support=True))

S(id="rr_vague", intent="refund_request", diff="medium", case="missing_info", p_oid=0.0,
  cores={"en": ["I want my money back.", "Refund please.", "Can I get my money back?"],
         "bn": ["আমি আমার টাকা ফেরত চাই।", "রিফান্ড চাই।", "টাকা ফেরত পাওয়া যাবে?"],
         "banglish": ["taka ferot chai", "refund chai", "taka ferot pawa jabe?"]},
  plan=lambda c: plan(["CLAR_REFUND"], "refund request", kind="clarify", extra=["KB-29", "KB-37", "KB-32"]))

# =========================================================================== return_exchange
S(id="re_how", intent="return_exchange", diff="easy", case="standard", p_oid=0.3,
  cores={"en": ["How do I return an item?", "I want to return a product. What do I do?", "What's the process for returning something I ordered?"],
         "bn": ["একটা পণ্য রিটার্ন করতে চাই, কীভাবে করব?", "রিটার্ন করার নিয়ম কী?", "অর্ডার করা পণ্য ফেরত দিতে হলে কী করতে হবে?"],
         "banglish": ["return korte chai, ki korte hobe?", "return korar niyom ki?", "order kora product ferot dite hole ki korte hobe?"]},
  plan=lambda c: plan(["RETURN_HOW"], "how to request a return or exchange"))

S(id="re_size", intent="return_exchange", diff="medium", case="standard", p_oid=0.3, prod="apparel",
  cores={"en": ["The {prod} I got is too small. Can I exchange it for a bigger size?", "My {prod} doesn't fit properly. Is exchange possible?", "I tried on the {prod} and the size is wrong. Can I swap it?"],
         "bn": ["{prod}টা ছোট হয়েছে। বড় সাইজে এক্সচেঞ্জ করা যাবে?", "{prod}টা ঠিকমতো ফিট করছে না। এক্সচেঞ্জ করা সম্ভব?", "{prod}টা পরে দেখলাম সাইজ হচ্ছে না। বদলানো যাবে?"],
         "banglish": ["{prod} ta choto hoise. boro size e exchange kora jabe?", "{prod} ta thik moto fit korche na. exchange kora jabe?", "{prod} ta pore dekhlam size hocche na. change kora jabe?"]},
  plan=lambda c: plan(["SIZE_EXCH", "ITEM_COND", "RETURN_HOW", "NO_OUTCOME"], "exchange an item that does not fit"))

S(id="re_damaged", intent="return_exchange", diff="medium", case="standard", p_oid=0.5, emp=True,
  cores={"en": ["The {prod} I received is damaged.", "My {prod} arrived broken. What can I do?", "Got my order today but the {prod} is damaged."],
         "bn": ["{prod}টা ক্ষতিগ্রস্ত অবস্থায় পেয়েছি।", "{prod}টা ভাঙা এসেছে, এখন কী করব?", "আজ অর্ডার পেয়েছি কিন্তু {prod}টা নষ্ট।"],
         "banglish": ["{prod} ta damaged obosthay pailam.", "{prod} ta bhanga ashche, ekhon ki korbo?", "aj order pailam kintu {prod} ta noshto."]},
  plan=lambda c: plan(["DAMAGED", "RETURN_HOW", "NO_OUTCOME"], "damaged item received", support=True))

S(id="re_wrong", intent="return_exchange", diff="medium", case="standard", p_oid=0.4, emp=True,
  cores={"en": ["I got a completely different product than what I ordered.", "They sent me the wrong color of my {prod}.", "Received the wrong size {prod}. What now?"],
         "bn": ["অর্ডার করেছিলাম এক জিনিস, এসেছে সম্পূর্ণ অন্য পণ্য।", "{prod}টা ভুল কালারের পাঠিয়েছে।", "ভুল সাইজের {prod} পেয়েছি, এখন কী করব?"],
         "banglish": ["order korechilam ek jinis, ashche shompurno onno product.", "{prod} ta bhul color e pathaise.", "bhul size er {prod} pailam, ekhon ki korbo?"]},
  plan=lambda c: plan(["WRONG_ITEM", "RETURN_HOW", "NO_OUTCOME"], "wrong item or variant received", support=True))

S(id="re_not_as_described", intent="return_exchange", diff="medium", case="standard", p_oid=0.3,
  cores={"en": ["The {prod} doesn't match the description on the product page.", "{prod} looks nothing like the listing. Can I return it?", "What I got is not as described for the {prod}."],
         "bn": ["{prod}টা পেজের বর্ণনার সাথে মিলছে না।", "{prod}টা লিস্টিংয়ের মতো নয়। ফেরত দেওয়া যাবে?", "{prod}টা যেমন বলা হয়েছিল তেমন নয়।"],
         "banglish": ["{prod} ta page er bornona r sathe milche na.", "{prod} ta listing er moto na. ferot deya jabe?", "{prod} ta jemon bola hoyechilo temon na."]},
  plan=lambda c: plan(["NOT_AS_DESC", "RETURN_HOW", "ITEM_COND", "NO_OUTCOME"], "item not as described"))

S(id="re_change_mind", intent="return_exchange", diff="medium", case="standard", p_oid=0.3,
  cores={"en": ["I received the {prod} but I don't want it anymore. Can I return it?", "Got the {prod} yesterday but changed my mind. Is a return possible?", "I no longer need the {prod} I received, how do I send it back?"],
         "bn": ["{prod}টা পেয়েছি কিন্তু আর লাগবে না। ফেরত দেওয়া যাবে?", "গতকাল {prod}টা পেয়েছি, মত বদলেছি। রিটার্ন করা সম্ভব?", "যে {prod}টা পেয়েছি সেটা আর দরকার নেই, কীভাবে ফেরত পাঠাব?"],
         "banglish": ["{prod} ta peyechi kintu ar lagbe na. ferot deya jabe?", "gotokal {prod} ta peyechi, mon bodle gese. return kora possible?", "je {prod} ta peyechi seta ar dorkar nai, kivabe ferot pathabo?"]},
  plan=lambda c: plan(["CHANGE_MIND", "RETURN_HOW", "NO_OUTCOME"], "return because of change of mind"))

S(id="re_window_passed", intent="return_exchange", diff="hard", case="ambiguous", p_oid=0.3, n=(9, 20), tags=["kb_gap"],
  cores={"en": ["I received my {prod} {n} days ago and want to return it now. Is that possible?", "Can I still return something that was delivered {n} days ago?", "My {prod} was delivered {n} days ago. Can I still exchange it?"],
         "bn": ["{prod}টা {n} দিন আগে পেয়েছি, এখন কি ফেরত দেওয়া যাবে?", "ডেলিভারি পেয়েছি {n} দিন আগে। এখনো কি রিটার্ন করা যায়?", "{n} দিন আগে পাওয়া {prod}টা এখন এক্সচেঞ্জ করা যাবে?"],
         "banglish": ["{prod} ta {n} din age peyechi, ekhon ferot deya jabe?", "delivery peyechi {n} din age. ekhono ki return kora jay?", "{n} din age pawa {prod} ta ekhon exchange kora jabe?"]},
  plan=lambda c: plan(["WINDOW_PASSED"], f"return after {c.n} days window passed", extra=["KB-20"]))
