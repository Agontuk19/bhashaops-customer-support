"""Scenarios for payment_failure, order_cancellation, product_inquiry, general_support (spec v2)."""
from gen_lib import delay_exceeds, prepaid_atom, win_atom

SCENARIOS = []
MOB = ("bkash", "nagad")


def S(**kw):
    kw.setdefault("tags", [])
    kw.setdefault("emp", False)
    SCENARIOS.append(kw)


def zq(c):
    return {"dhaka": " inside Dhaka", "outside": " outside Dhaka"}.get(c.zone, "")


def pm_en(c):
    return {"bkash": "bKash", "nagad": "Nagad", "card": "card", "cod": "COD"}.get(c.pm, "")


def prod_en(c):
    return c.prod[0] if c.prod else "product"


def plan(atoms, query, support=False, kind="answer", extra=None, tags=None):
    return dict(atoms=atoms, query=query, support=support, kind=kind, gold_extra=extra or [], tags=tags or [])


# =========================================================================== payment_failure
S(id="pf_retry", intent="payment_failure", diff="easy", case="standard", p_pm_clause=0.5,
  cores={"en": ["My payment failed at checkout. What should I do?", "Payment didn't go through. Can I try again?", "The payment keeps failing at checkout."],
         "bn": ["পেমেন্ট ফেইল হয়ে গেছে, এখন কী করব?", "পেমেন্ট হয়নি। আবার চেষ্টা করা যাবে?", "চেকআউটে বারবার পেমেন্ট ফেইল হচ্ছে।"],
         "banglish": ["payment fail hoise, ekhon ki korbo?", "payment hoy nai. abar try kora jabe?", "checkout e barbar payment fail hocche."]},
  plan=lambda c: plan(["PAY_RETRY", "PAY_METHODS"], "payment failed at checkout"))

S(id="pf_deducted", intent="payment_failure", diff="medium", case="standard", p_oid=0.0,
  cores={"en": ["Money was deducted from my {pm}[[ ({amt})]] but no order was created. What now?", "{pm} charged me[[ {amt}]] but I don't see any order.", "My {pm} payment went through[[ for {amt}]] but there's no order in My Orders."],
         "bn": ["{pm} থেকে টাকা কেটেছে[[ ({amt})]] কিন্তু কোনো অর্ডার তৈরি হয়নি। এখন কী করব?", "{pm} দিয়ে পেমেন্ট করেছি[[ {amt}]], অর্ডার দেখাচ্ছে না।", "{pm} থেকে[[ {amt}]] কেটে নিয়েছে অথচ My Orders-এ কোনো অর্ডার নেই।"],
         "banglish": ["{pm} theke taka kete nise[[ ({amt})]] kintu kono order create hoy nai. ekhon ki korbo?", "{pm} diye payment korsi[[ {amt}]], order dekhay na.", "{pm} theke[[ {amt}]] kete nise ar My Orders e kono order nai."]},
  plan=lambda c: plan(["DEDUCTED", "REVERSAL_COND"] + (["TXN_ID"] if c.pm in MOB else []),
                      f"money deducted from {pm_en(c)} but no order created"))

S(id="pf_long_wait", intent="payment_failure", diff="hard", case="noisy", p_oid=0.0, emp=True, d=(11, 20),
  cores={"en": ["{d} days ago {pm} took[[ {amt}]] from me and there's still no order or refund.", "Money gone from {pm} {d} days back[[ ({amt})]], no order, no reversal. Help!", "Still waiting: {pm} deducted[[ {amt}]] {d} days ago with no order."],
         "bn": ["{d} দিন আগে {pm} থেকে[[ {amt}]] কেটেছে, না অর্ডার হয়েছে না টাকা ফেরত এসেছে।", "{pm} থেকে টাকা কেটে নিয়েছে {d} দিন হয়ে গেল[[ ({amt})]], অর্ডারও নেই, রিফান্ডও নেই!", "{d} দিন ধরে অপেক্ষা করছি, {pm} থেকে[[ {amt}]] কেটেছে কিন্তু অর্ডার হয়নি।"],
         "banglish": ["{d} din age {pm} theke[[ {amt}]] kete nise, order o hoy nai taka o ferot ashe nai.", "{pm} theke taka gese {d} din hoye gelo[[ ({amt})]], order nai, ferot o nai!", "{d} din dhore wait korchi, {pm} theke[[ {amt}]] kete nise kintu order hoy nai."]},
  plan=lambda c: plan(["DEDUCTED", "REVERSAL_NOW"] + (["TXN_ID"] if c.pm in MOB else []),
                      f"money deducted from {pm_en(c)}, no order, no reversal after {c.d} days", support=True))

S(id="pf_double", intent="payment_failure", diff="medium", case="standard", p_oid=0.7, emp=True,
  cores={"en": ["I was charged twice for the same order.", "Money was deducted two times for one order[[ via {pm}]].", "Double payment taken for my order[[ ({amt})]]. Please fix."],
         "bn": ["একই অর্ডারের জন্য দুইবার টাকা কেটেছে।", "একটা অর্ডারে দুবার টাকা কেটে নিয়েছে[[ {pm} থেকে]]।", "অর্ডারে ডাবল পেমেন্ট কাটা হয়েছে[[ ({amt})]]।"],
         "banglish": ["ekoi order er jonno duibar taka kete nise.", "ekta order e duibar taka kete nise[[ {pm} theke]].", "order e double payment kete nise[[ ({amt})]]."]},
  plan=lambda c: plan(["DOUBLE"] + (["TXN_ID"] if c.pm in MOB else []), "charged twice for one order", support=True))

S(id="pf_cod_confusion", intent="payment_failure", diff="hard", case="ambiguous", p_oid=0.2, force_pm="cod", tags=["cod_edge"],
  cores={"en": ["My COD order shows payment failed. Why?", "It says payment failed but I chose cash on delivery.", "Getting a payment error on a COD order."],
         "bn": ["COD অর্ডারে পেমেন্ট ফেইল দেখাচ্ছে কেন?", "ক্যাশ অন ডেলিভারি দিয়েছি অথচ পেমেন্ট এরর দেখাচ্ছে।", "COD অর্ডারে পেমেন্ট সমস্যা হচ্ছে কেন?"],
         "banglish": ["COD order e payment failed dekhacche keno?", "cash on delivery nisi tobuo payment error dekhay.", "COD order e payment e somossha hocche keno?"]},
  plan=lambda c: plan(["COD_NO_ONLINE"], "payment failed on a Cash on Delivery order"))

S(id="pf_app_crash", intent="payment_failure", diff="hard", case="noisy", p_oid=0.0, emp=True,
  tags=["multi_issue", "app_crash", "kb_gap"],
  cores={"en": ["{pm} took money[[ ({amt})]] but no order, and the app keeps crashing too!!", "Payment via {pm} went through[[ ({amt})]] without an order and the app crashes whenever I open it.", "Money deducted from {pm}, no order created, plus the app won't stay open."],
         "bn": ["{pm} থেকে টাকা কেটেছে[[ ({amt})]] কিন্তু অর্ডার হয়নি, আর অ্যাপটাও বারবার ক্র্যাশ করছে!!", "{pm} দিয়ে পেমেন্ট হয়েছে[[ ({amt})]] অথচ অর্ডার নেই, তার উপর অ্যাপ খুললেই ক্র্যাশ করে।", "{pm} থেকে টাকা কেটে নিয়েছে, অর্ডার তৈরি হয়নি, অ্যাপও ঠিকমতো চলছে না।"],
         "banglish": ["{pm} theke taka kete nise[[ ({amt})]] kintu order hoy nai, ar app ta barbar crash korche!!", "{pm} diye payment hoise[[ ({amt})]] order nai, tar upor app khulle crash kore.", "{pm} theke taka kete nise, order create hoy nai, app o thik moto cholche na."]},
  plan=lambda c: plan(["DEDUCTED", "REVERSAL_COND", "APP_NO_STEPS", "CONTACT_APP"],
                      f"money deducted from {pm_en(c)} with no order, and the app keeps crashing", support=True,
                      tags=["multi_issue", "app_crash", "kb_gap"]))

S(id="pf_vague", intent="payment_failure", diff="medium", case="missing_info", p_oid=0.0,
  cores={"en": ["I have a problem with my payment.", "Something went wrong with the payment.", "Payment issue, please help."],
         "bn": ["পেমেন্টে একটা সমস্যা হয়েছে।", "পেমেন্ট নিয়ে কিছু একটা গোলমাল হয়েছে।", "পেমেন্ট সমস্যা, সাহায্য করুন।"],
         "banglish": ["payment e ekta somossha hoise.", "payment niye kichu ekta golmal hoyeche.", "payment somossha, help korun."]},
  plan=lambda c: plan(["CLAR_PAYMENT"], "payment problem", kind="clarify", extra=["KB-12", "KB-13"]))

# =========================================================================== order_cancellation
S(id="oc_how", intent="order_cancellation", diff="easy", case="standard", p_oid=0.4,
  cores={"en": ["I want to cancel my order.", "How can I cancel an order?", "Please cancel my order."],
         "bn": ["অর্ডার ক্যানসেল করতে চাই।", "অর্ডার ক্যানসেল করব কীভাবে?", "আমার অর্ডারটা ক্যানসেল করে দিন।"],
         "banglish": ["order ta cancel korte chai", "order cancel korbo kivabe?", "amar order ta cancel kore din"]},
  plan=lambda c: plan(["CANT_CANCEL_FOR_YOU", "CANCEL_FREE", "CANCEL_HOW"], "how to cancel an order"))

S(id="oc_charge", intent="order_cancellation", diff="medium", case="standard", p_oid=0.5,
  cores={"en": ["Will I be charged anything if I cancel my order?", "Is there a fee for cancelling?", "I ordered by mistake. Does cancelling cost anything?"],
         "bn": ["অর্ডার ক্যানসেল করলে কি কোনো চার্জ লাগবে?", "ক্যানসেল করতে কি ফি দিতে হয়?", "ভুল করে অর্ডার দিয়েছি। ক্যানসেল করলে কি টাকা লাগবে?"],
         "banglish": ["order cancel korle ki kono charge lagbe?", "cancel korte ki fee dite hoy?", "vul kore order dise. cancel korle ki taka lagbe?"]},
  plan=lambda c: plan(["CANCEL_FREE", "CANCEL_HOW"], "is there a charge for cancelling an order"))

S(id="oc_shipped", intent="order_cancellation", diff="medium", case="standard", p_oid=0.6,
  cores={"en": ["My order has already been shipped. Can I still cancel it?", "It says shipped but I don't want it anymore. Cancel?", "Order's on its way already, can I stop it and cancel?"],
         "bn": ["অর্ডার শিপ হয়ে গেছে। এখনো কি ক্যানসেল করা যাবে?", "শিপড দেখাচ্ছে কিন্তু আর লাগবে না। ক্যানসেল করা যাবে?", "অর্ডার তো রওনা হয়ে গেছে, এখন কি থামিয়ে ক্যানসেল করা যাবে?"],
         "banglish": ["order ship hoye geche. ekhono ki cancel kora jabe?", "shipped dekhay kintu ar lagbe na. cancel kora jabe?", "order to roana hoye gese, ekhon ki thamiye cancel kora jabe?"]},
  plan=lambda c: plan(["SHIPPED_NO_CANCEL"], "cancel an order that has already been shipped"))

S(id="oc_cod", intent="order_cancellation", diff="hard", case="ambiguous", p_oid=0.2, force_pm="cod", tags=["cod_edge"],
  cores={"en": ["I placed a COD order by mistake. Will I be charged if I cancel?", "Cancelling a cash on delivery order, is there any charge?", "Do I owe anything if I cancel a COD order?"],
         "bn": ["ভুল করে COD অর্ডার দিয়েছি। ক্যানসেল করলে কি কিছু দিতে হবে?", "ক্যাশ অন ডেলিভারি অর্ডার ক্যানসেল করলে কোনো চার্জ আছে?", "COD অর্ডার বাতিল করতে কি কোনো টাকা লাগে?"],
         "banglish": ["vul kore COD order disi. cancel korle ki kichu dite hobe?", "cash on delivery order cancel korle kono charge ache?", "COD order cancel korte ki kono taka lage?"]},
  plan=lambda c: plan(["COD_CANCEL", "CANCEL_FREE", "CANCEL_HOW"], "cancel a Cash on Delivery order, any charge"))

S(id="oc_prepaid", intent="order_cancellation", diff="medium", case="standard", p_oid=0.3,
  cores={"en": ["Cancel my order please. I paid with {pm}, will I get the money back?", "I want to cancel an order I paid for via {pm}. What happens to my money?", "If I cancel an order paid by {pm}, how does the refund work?"],
         "bn": ["অর্ডার ক্যানসেল করতে চাই। {pm} দিয়ে টাকা দিয়েছি, ফেরত পাব তো?", "{pm} দিয়ে পেমেন্ট করা অর্ডার ক্যানসেল করতে চাই। আমার টাকার কী হবে?", "{pm} দিয়ে দেওয়া অর্ডার ক্যানসেল করলে টাকা কীভাবে ফেরত আসবে?"],
         "banglish": ["order cancel korte chai. {pm} diye taka diyechi, ferot pabo to?", "{pm} diye payment kora order cancel korte chai. amar takar ki hobe?", "{pm} diye deya order cancel korle taka kivabe ferot ashbe?"]},
  plan=lambda c: plan(["CANCEL_FREE", "CANCEL_HOW", prepaid_atom(c.pm)], f"cancel an order paid with {pm_en(c)} and get a refund"))


def oc_delay_plan(c):
    ex = delay_exceeds(c.d, c.zone)
    atoms = ["CANCEL_FREE", "CANCEL_HOW", "SHIPPED_NO_CANCEL", win_atom(c.zone), "LATE_NOW" if ex else "IF_LATE"]
    if c.core_idx == 0:
        atoms.insert(3, "PREPAID_ALL")
    return plan(atoms, f"cancel an order that is {c.d} days late", support=ex, tags=["multi_issue"])


S(id="oc_cancel_delay", intent="order_cancellation", diff="hard", case="multi_intent", p_oid=0.4, p_city=0.3, emp=True,
  tags=["multi_issue"], d=(3, 9),
  cores={"en": ["My order is {d} days late, just cancel it and refund me.", "{d} days and no delivery. I want to cancel the order.", "Still not delivered after {d} days, so please cancel it."],
         "bn": ["{d} দিন হয়ে গেল অর্ডার আসেনি, ক্যানসেল করে টাকা ফেরত দিন।", "{d} দিনেও ডেলিভারি পাইনি, তাই অর্ডারটা ক্যানসেল করতে চাই।", "{d} দিন পরেও অর্ডার আসেনি, অনুগ্রহ করে ক্যানসেল করুন।"],
         "banglish": ["{d} din hoye gelo order ashe nai, cancel kore taka ferot din.", "{d} din e delivery pai nai, tai order ta cancel korte chai.", "{d} din por o order ashe nai, plz cancel korun."]},
  plan=oc_delay_plan)

S(id="oc_vague", intent="order_cancellation", diff="hard", case="missing_info", p_oid=0.0,
  cores={"en": ["Cancel my order pls", "I need to cancel something I ordered", "please cancel it"],
         "bn": ["ক্যানসেল করে দিন প্লিজ", "যা অর্ডার করেছি সেটা ক্যানসেল করতে হবে", "দয়া করে ক্যানসেল করুন"],
         "banglish": ["cancel koren plz", "je order korsi seta cancel korte hobe", "doya kore cancel korun"]},
  plan=lambda c: plan(["CANT_CANCEL_FOR_YOU", "CANCEL_HOW", "CANCEL_FREE", "SHIPPED_NO_CANCEL"], "cancel an order, no details given"))

# =========================================================================== product_inquiry
S(id="pi_warranty_item", intent="product_inquiry", diff="medium", case="standard", prod="elec", p_oid=0.0,
  cores={"en": ["Does the {prod} come with a warranty?", "Is there any warranty on the {prod}? How long?", "How long is the warranty for the {prod}?"],
         "bn": ["{prod}টায় কি ওয়ারেন্টি আছে?", "{prod}টার ওয়ারেন্টি কত দিনের?", "{prod}টা কিনলে ওয়ারেন্টি পাব?"],
         "banglish": ["{prod} e ki warranty ache?", "{prod} er warranty koto din?", "{prod} kinle warranty pabo?"]},
  plan=lambda c: plan(["WARRANTY", "WARRANTY_NOTE"], f"warranty for {prod_en(c)}"))

S(id="pi_warranty_generic", intent="product_inquiry", diff="easy", case="standard", p_oid=0.0,
  cores={"en": ["Do electronics have a warranty?", "What's the warranty on electronics products?", "Is there a seller warranty for electronic items?"],
         "bn": ["ইলেকট্রনিক্স পণ্যে ওয়ারেন্টি আছে? কত দিনের?", "ইলেকট্রনিক্স আইটেমে কত মাসের ওয়ারেন্টি পাওয়া যায়?", "ইলেকট্রনিক পণ্যে কি সেলার ওয়ারেন্টি আছে?"],
         "banglish": ["electronics product e warranty ache? koto din?", "electronics item e koto mash warranty pawa jay?", "electronic product e ki seller warranty ache?"]},
  plan=lambda c: plan(["WARRANTY"], "electronics warranty period"))

S(id="pi_price", intent="product_inquiry", diff="easy", case="standard", prod="any", p_oid=0.0,
  cores={"en": ["How much is the {prod}?", "What is the price of the {prod}?", "Can you tell me the price of this {prod}?"],
         "bn": ["{prod}টার দাম কত?", "{prod}টা কত টাকায় পাওয়া যাবে?", "এই {prod}টার দাম বলতে পারবেন?"],
         "banglish": ["{prod} er dam koto?", "{prod} ta koto takay pawa jabe?", "ei {prod} er dam bolte parben?"]},
  plan=lambda c: plan(["PRICE_PAGE"], f"price of {prod_en(c)}"))

S(id="pi_stock", intent="product_inquiry", diff="medium", case="standard", prod="any", p_oid=0.0,
  cores={"en": ["Is the {prod} in stock?", "Do you still have the {prod} available?", "Is the {prod} available right now?"],
         "bn": ["{prod}টা কি স্টকে আছে?", "{prod}টা এখনো পাওয়া যাচ্ছে?", "{prod}টা এখন কি পাওয়া যাবে?"],
         "banglish": ["{prod} ta ki stock e ache?", "{prod} ta ekhono pawa jachche?", "{prod} ta ekhon ki pawa jabe?"]},
  plan=lambda c: plan(["STOCK_PAGE"], f"is {prod_en(c)} in stock"))

S(id="pi_details", intent="product_inquiry", diff="medium", case="standard", prod="any", p_oid=0.0,
  cores={"en": ["Where can I find the specs of the {prod}?", "I need the details and specifications for the {prod}.", "What are the features of the {prod}?"],
         "bn": ["{prod}টার স্পেসিফিকেশন কোথায় পাব?", "{prod}টার বিস্তারিত তথ্য জানতে চাই।", "{prod}টার ফিচারগুলো কী কী?"],
         "banglish": ["{prod} er specification kothay pabo?", "{prod} er details ar specification jante chai.", "{prod} er feature gulo ki ki?"]},
  plan=lambda c: plan(["DETAILS_PAGE"], f"specifications of {prod_en(c)}"))

S(id="pi_variant", intent="product_inquiry", diff="hard", case="noisy", prod="any", p_oid=0.0, tags=["kb_gap"],
  cores={"en": ["Does the {prod} come in other colors? Is size M available?", "Is the {prod} available in black?", "Which colors and sizes does the {prod} have?"],
         "bn": ["{prod}টা কি অন্য কালারে পাওয়া যায়? M সাইজ আছে?", "{prod}টা কি কালো রঙে পাওয়া যাবে?", "{prod}টার কোন কোন কালার আর সাইজ আছে?"],
         "banglish": ["{prod} ta ki onno color e pawa jay? M size ache?", "{prod} ta ki kalo color e pawa jabe?", "{prod} er kon kon color ar size ache?"]},
  plan=lambda c: plan(["VARIANT_NOTE"], f"color and size availability of {prod_en(c)}", tags=["kb_gap"]))

S(id="pi_recommend", intent="product_inquiry", diff="hard", case="out_of_scope", prod="any", p_oid=0.0, tags=["kb_gap"],
  cores={"en": ["Can you recommend a good {prod}?", "What's the best {prod} you sell?", "Which {prod} should I buy?"],
         "bn": ["একটা ভালো {prod} সাজেস্ট করতে পারবেন?", "আপনাদের সেরা {prod}টা কোনটা?", "কোন {prod}টা কিনলে ভালো হবে?"],
         "banglish": ["ekta bhalo {prod} suggest korte parben?", "apnader shera {prod} ta konta?", "kon {prod} ta kinle bhalo hobe?"]},
  plan=lambda c: plan(["NO_RECOMMEND"], f"recommend a {prod_en(c)}", kind="abstain", tags=["kb_gap"]))

# =========================================================================== general_support
S(id="gs_contact", intent="general_support", diff="easy", case="standard", p_oid=0.0,
  cores={"en": ["How can I contact the support team?", "Where do I reach customer support?", "I need to talk to someone from support. How?"],
         "bn": ["সাপোর্ট টিমের সাথে কীভাবে যোগাযোগ করব?", "কাস্টমার সাপোর্টে কোথায় যোগাযোগ করতে হয়?", "সাপোর্টের কারো সাথে কথা বলতে চাই, কীভাবে?"],
         "banglish": ["support team er sathe kivabe jogajog korbo?", "customer support e kothay jogajog korte hoy?", "support er karo sathe kotha bolte chai, kivabe?"]},
  plan=lambda c: plan(["CONTACT"], "how to contact the support team"))

S(id="gs_password", intent="general_support", diff="medium", case="standard", p_oid=0.0,
  cores={"en": ["I can't log in, I forgot my password.", "How do I reset my password?", "Login isn't working for me. Forgot my password."],
         "bn": ["লগইন করতে পারছি না, পাসওয়ার্ড ভুলে গেছি।", "পাসওয়ার্ড রিসেট করব কীভাবে?", "লগইন হচ্ছে না, পাসওয়ার্ড মনে নেই।"],
         "banglish": ["login korte parchi na, password bhule gechi.", "password reset korbo kivabe?", "login hocche na, password mone nai."]},
  plan=lambda c: plan(["PASSWORD"], "forgot password and cannot log in"))

S(id="gs_coupon", intent="general_support", diff="medium", case="standard", p_oid=0.0,
  cores={"en": ["My coupon code isn't working. Why?", "How do I use a coupon code?", "It says the coupon is invalid. What should I check?"],
         "bn": ["কুপন কোড কাজ করছে না, কেন?", "কুপন কোড কীভাবে ব্যবহার করব?", "কুপন ইনভ্যালিড দেখাচ্ছে, কী চেক করব?"],
         "banglish": ["coupon code kaj korche na, keno?", "coupon code kivabe use korbo?", "coupon invalid dekhay, ki check korbo?"]},
  plan=lambda c: plan(["COUPON"], "coupon code not working or how to use it"))

S(id="gs_about", intent="general_support", diff="easy", case="standard", p_oid=0.0,
  cores={"en": ["What does BazarBox sell?", "What can you help me with?", "Can you place or cancel orders for me?"],
         "bn": ["BazarBox এ কী কী পাওয়া যায়?", "আপনি আমাকে কী কী ব্যাপারে সাহায্য করতে পারেন?", "আপনি কি আমার জন্য অর্ডার করে বা ক্যানসেল করে দিতে পারবেন?"],
         "banglish": ["BazarBox e ki ki pawa jay?", "apni amake ki ki bishoye help korte paren?", "apni ki amar jonno order kore ba cancel kore dite parben?"]},
  plan=lambda c: plan(["ABOUT"], "what does BazarBox sell") if c.core_idx == 0
  else plan(["SCOPE"], "what can the virtual assistant do"))

S(id="gs_payment_methods", intent="general_support", diff="easy", case="standard", p_oid=0.0,
  cores={"en": ["Which payment methods do you accept?", "How can I pay for my order?", "Do you accept mobile wallets?"],
         "bn": ["কোন কোন পেমেন্ট মাধ্যম গ্রহণ করেন?", "অর্ডারের টাকা কীভাবে দিতে পারব?", "মোবাইল ওয়ালেটে পেমেন্ট নেন কি?"],
         "banglish": ["kon kon payment method nen?", "order er taka kivabe dite parbo?", "mobile wallet e payment nen ki?"]},
  plan=lambda c: plan(["PAY_METHODS"], "accepted payment methods"))

S(id="gs_hotline", intent="general_support", diff="hard", case="out_of_scope", p_oid=0.0, tags=["kb_gap"],
  cores={"en": ["What's your customer care phone number?", "Give me your hotline number.", "Until what time is support open? And is there a phone line?"],
         "bn": ["কাস্টমার কেয়ারের ফোন নম্বর কত?", "আপনাদের হটলাইন নম্বরটা দিন।", "সাপোর্ট কতক্ষণ খোলা থাকে? ফোন লাইন আছে কি?"],
         "banglish": ["customer care er phone number koto?", "apnader hotline number ta den.", "support koto khon khola thake? phone line ache ki?"]},
  plan=lambda c: plan(["NO_HOTLINE", "CONTACT"], "customer care phone number or support hours", kind="abstain", tags=["kb_gap"]))

S(id="gs_security_dispute", intent="general_support", diff="hard", case="ambiguous", p_oid=0.2, emp=True,
  cores={"en": ["An order I never placed appeared on my account. What should I do?", "A seller was rude and I want to file a complaint about them.", "I think someone hacked my account and used it to order."],
         "bn": ["আমি করিনি এমন একটা অর্ডার আমার অ্যাকাউন্টে দেখাচ্ছে, কী করব?", "একজন সেলার খারাপ ব্যবহার করেছে, তার বিরুদ্ধে অভিযোগ জানাতে চাই।", "মনে হচ্ছে কেউ আমার অ্যাকাউন্ট হ্যাক করে অর্ডার করেছে।"],
         "banglish": ["ami korini emon ekta order amar account e dekhachhe, ki korbo?", "ekjon seller kharap byabohar korse, tar biruddhe complaint korte chai.", "mone hocche keu amar account hack kore order korse."]},
  plan=lambda c: (plan(["DISPUTE", "CONTACT"], "complaint or dispute about a seller", support=True) if c.core_idx == 1
                  else plan(["NO_SECURITY", "VERIFY_SUPPORT", "CONTACT"], "unauthorised order or hacked account", support=True,
                            tags=["kb_gap", "account_security"])))
