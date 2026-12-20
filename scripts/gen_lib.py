"""Building blocks for the full-dataset generator (spec v2): pools, noise, reply atoms, message engine.

Replies are assembled from KB-grounded ATOMS. Each atom is tied to the KB ids that support it, so
`cites_kb_ids` is computed from the atoms that were used and is correct by construction.
"""
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGS = ["bn", "en", "banglish"]
L = {"bn": "bn", "en": "en", "banglish": "bl"}   # language -> key inside pool/atom dicts

# ------------------------------------------------------------------ pools
# product: (en, bn, bl, kind)  kind: e = electronics, a = apparel, o = other. Order matters: the
# last third is test-only, and both splits must contain every kind.
PRODUCTS = [
    ("Bluetooth speaker", "ব্লুটুথ স্পিকার", "bluetooth speaker", "e"),
    ("shirt", "শার্ট", "shirt", "a"),
    ("power bank", "পাওয়ার ব্যাংক", "power bank", "e"),
    ("saree", "শাড়ি", "saree", "a"),
    ("earphones", "ইয়ারফোন", "earphone", "e"),
    ("backpack", "ব্যাগ", "bag", "o"),
    ("blender", "ব্লেন্ডার", "blender", "e"),
    ("panjabi", "পাঞ্জাবি", "panjabi", "a"),
    ("smartwatch", "স্মার্টওয়াচ", "smartwatch", "e"),
    ("T-shirt", "টি-শার্ট", "t-shirt", "a"),
    ("phone cover", "ফোন কভার", "phone cover", "o"),
    ("sneakers", "জুতা", "juta", "a"),
    ("water bottle", "পানির বোতল", "water bottle", "o"),
    ("hair dryer", "হেয়ার ড্রায়ার", "hair dryer", "e"),
    ("face wash", "ফেস ওয়াশ", "face wash", "o"),
    ("electric kettle", "ইলেকট্রিক কেটলি", "electric kettle", "e"),
]
# city: (en, bn_nominative, bn_locative, bl)
CITIES_IN = [("Dhaka", "ঢাকা", "ঢাকায়", "Dhaka"), ("Mirpur", "মিরপুর", "মিরপুরে", "Mirpur"),
             ("Uttara", "উত্তরা", "উত্তরায়", "Uttara"), ("Dhanmondi", "ধানমন্ডি", "ধানমন্ডিতে", "Dhanmondi"),
             ("Mohammadpur", "মোহাম্মদপুর", "মোহাম্মদপুরে", "Mohammadpur"), ("Banani", "বনানী", "বনানীতে", "Banani")]
CITIES_OUT = [("Chattogram", "চট্টগ্রাম", "চট্টগ্রামে", "Chattogram"), ("Sylhet", "সিলেট", "সিলেটে", "Sylhet"),
              ("Khulna", "খুলনা", "খুলনায়", "Khulna"), ("Rajshahi", "রাজশাহী", "রাজশাহীতে", "Rajshahi"),
              ("Barishal", "বরিশাল", "বরিশালে", "Barishal"), ("Rangpur", "রংপুর", "রংপুরে", "Rangpur"),
              ("Cumilla", "কুমিল্লা", "কুমিল্লায়", "Cumilla"), ("Bogura", "বগুড়া", "বগুড়ায়", "Bogura"),
              ("Mymensingh", "ময়মনসিংহ", "ময়মনসিংহে", "Mymensingh")]
PM_NAME = {"bkash": "bKash", "nagad": "Nagad", "card": "card", "cod": "COD"}
PM_SURF = {
    "en": {"bkash": ["bKash", "bkash"], "nagad": ["Nagad", "nagad"], "card": ["card", "debit card"], "cod": ["COD", "cash on delivery"]},
    "bn": {"bkash": ["বিকাশ"], "nagad": ["নগদ"], "card": ["কার্ড"], "cod": ["COD", "ক্যাশ অন ডেলিভারি"]},
    "bl": {"bkash": ["bkash", "bKash"], "nagad": ["nagad"], "card": ["card"], "cod": ["COD", "cash on delivery"]},
}
OPENERS = {
    "en": ["Hi,", "Hello,", "Hi there,", "Excuse me,", "Hey,", "Sorry to bother you,"],
    "bn": ["হ্যালো,", "ভাই,", "আসসালামু আলাইকুম,", "শুনুন,", "দয়া করে একটু সাহায্য করুন,", "আপু,"],
    "bl": ["hi,", "vai,", "assalamu alaikum,", "apu,", "hello,", "ekta kotha,"],
}
CLOSERS = {
    "en": ["Please help.", "Thanks.", "Please reply soon.", "Need help asap.", "Thank you!", "Waiting for your reply."],
    "bn": ["ধন্যবাদ।", "একটু সাহায্য করবেন?", "দ্রুত জানালে ভালো হয়।", "প্লিজ হেল্প করুন।", "অপেক্ষায় আছি।", "অনেক ধন্যবাদ।"],
    "bl": ["thanks.", "plz help.", "tara tari janaben.", "dhonnobad.", "help korben?", "opekkhay achi."],
}
OID_CL = {
    "en": ["Order {oid}.", "My order ID is {oid}.", "Order no: {oid}", "(order {oid})", "Order ID {oid}, in case you need it.", "Ref: {oid}"],
    "bn": ["অর্ডার আইডি {oid}।", "অর্ডার নম্বর {oid}।", "আমার অর্ডার {oid}।", "({oid})", "অর্ডার আইডি হলো {oid}।", "রেফারেন্স: {oid}"],
    "bl": ["Order ID {oid}.", "order no {oid}", "amar order {oid}.", "ID: {oid}", "order ID ta {oid}", "ref: {oid}"],
}
CITY_CL = {
    "en": ["I'm in {city}.", "Delivery address is {city}.", "Shipping to {city}.", "It was ordered for {city}.", "I live in {city}.", "Address: {city}"],
    "bn": ["আমি {cityloc} থাকি।", "ডেলিভারি ঠিকানা {city}।", "{city} এর ঠিকানায় অর্ডার করেছি।", "আমার ঠিকানা {city}।", "আমি {city} এ থাকি।", "ঠিকানা: {city}"],
    "bl": ["ami {city} te thaki.", "delivery address {city}.", "{city} e order dise.", "address {city}.", "ami {city} e thaki.", "{city} er address"],
}
PM_CL = {
    "en": ["I paid with {pm}.", "Payment was via {pm}.", "I used {pm}.", "Paid by {pm}.", "It was a {pm} payment.", "Payment method: {pm}"],
    "bn": ["আমি {pm} দিয়ে পেমেন্ট করেছিলাম।", "পেমেন্ট করেছি {pm} দিয়ে।", "{pm} ব্যবহার করেছি।", "{pm} দিয়ে টাকা দিয়েছি।", "পেমেন্ট মাধ্যম ছিল {pm}।", "পেমেন্ট: {pm}"],
    "bl": ["{pm} diye payment korechilam.", "payment korsi {pm} diye.", "{pm} use korechi.", "{pm} diye taka diyechi.", "payment method chilo {pm}.", "payment: {pm}"],
}
BL_VAR = {"amar": "amr", "order": "ordar", "taka": "tk", "ashe": "ase", "hoy": "hoi", "nai": "nei", "ekhono": "ekhon",
          "kothay": "kothai", "ferot": "fert", "kivabe": "kibhabe", "keno": "kno", "chai": "cai", "hoye": "hoe", "gelo": "gese"}

# ------------------------------------------------------------------ helpers
def split_pool(pool, split):
    n = len(pool)
    if n < 3:
        return list(pool)
    k = max(1, round(n * 2 / 3))
    return list(pool[:k]) if split == "train" else list(pool[k:])


def bn_num(n):
    return str(n).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))


def num_surface(lang, rng, n):
    return bn_num(n) if lang == "bn" and rng.random() < 0.55 else str(n)


def dago(lang, rng, d):
    if lang == "en":
        return {0: "today", 1: "yesterday"}.get(d, f"{d} days ago")
    if lang == "bn":
        return {0: "আজ", 1: "গতকাল"}.get(d, f"{num_surface(lang, rng, d)} দিন আগে")
    return {0: "aj", 1: "gotokal"}.get(d, f"{d} din age")


def amt_surface(lang, rng, n):
    base = f"{n:,}" if n >= 1000 and rng.random() < 0.4 else str(n)
    if lang == "bn":
        if rng.random() < 0.5:
            base = base.translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))
        return f"{base} টাকা"
    return f"{base} {rng.choice(['tk', 'taka'])}" if lang == "en" else f"{base} {rng.choice(['tk', 'taka'])}"


def oid_surface(rng, digits):
    return rng.choice([f"BB{digits}", f"bb{digits}", f"BB {digits}", f"#BB{digits}", f"BB-{digits}"])


def pick(rng, pool, split):
    return rng.choice(split_pool(pool, split))


# ------------------------------------------------------------------ noise
def noise(lang, rng, text):
    tags = []
    if lang == "en":
        if rng.random() < 0.2:
            text = text.lower(); tags.append("lowercase")
        if rng.random() < 0.15:
            text = text.replace("'", ""); tags.append("no_apostrophe")
        if rng.random() < 0.15 and re.search(r"[Pp]lease", text):
            text = re.sub(r"[Pp]lease", "pls", text); tags.append("abbreviation")
        if rng.random() < 0.1:
            text = text.rstrip(".?!") ; tags.append("no_punctuation")
    elif lang == "bn":
        if rng.random() < 0.15:
            text = text.rstrip("।?!"); tags.append("no_punctuation")
    else:
        changed = False
        if rng.random() < 0.55:
            def sub(m):
                nonlocal changed
                w = m.group(0)
                if w.lower() in BL_VAR and rng.random() < 0.6:
                    changed = True
                    return BL_VAR[w.lower()]
                return w
            text = re.sub(r"[A-Za-z]+", sub, text)
            if changed:
                tags.append("spelling_variant")
        if rng.random() < 0.25:
            text = text.lower(); tags.append("lowercase")
        if rng.random() < 0.2:
            text = text.rstrip(".?!"); tags.append("no_punctuation")
        elif rng.random() < 0.12 and text.endswith("?"):
            text = text + "?"; tags.append("punctuation")
    return text, tags


# ------------------------------------------------------------------ reply atoms
def A(kb, en, bn, bl):
    return {"kb": kb, "en": en, "bn": bn, "bl": bl}


ATOMS = {
    "TRACK": A(["KB-08"],
        "To check the current status, open My Orders, select the order, and click Track Order.",
        "বর্তমান অবস্থা দেখতে My Orders-এ যান, অর্ডারটি সিলেক্ট করুন এবং Track Order-এ ক্লিক করুন।",
        "Current status dekhte My Orders e jan, order ta select korun ar Track Order e click korun."),
    "ORDERID_FMT": A(["KB-09"],
        "Your order ID is shown in My Orders. It starts with BB followed by 8 digits, for example BB10482931.",
        "অর্ডার আইডি My Orders-এ দেখতে পাবেন। এটি BB দিয়ে শুরু হয় এবং তারপর ৮টি সংখ্যা থাকে, যেমন BB10482931।",
        "Order ID My Orders e paben. Eta BB diye shuru hoy, tarpor 8 ta digit thake, jemon BB10482931."),
    "CANT_VIEW": A(["KB-02"],
        "I can't view or change orders myself.",
        "আমি নিজে অর্ডার দেখতে বা পরিবর্তন করতে পারি না।",
        "Ami nijer theke order dekhte ba change korte pari na."),
    "WIN_ALL": A(["KB-04", "KB-05", "KB-41"],
        "Orders inside Dhaka usually arrive within 1-2 working days and orders outside Dhaka within 3-5 working days (weekends and public holidays aren't counted).",
        "ঢাকার ভেতরে অর্ডার সাধারণত ১-২ কর্মদিবসের মধ্যে এবং ঢাকার বাইরে ৩-৫ কর্মদিবসের মধ্যে পৌঁছায় (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
        "Dhaka r bhitore shadharonoto 1-2 working day, Dhaka r baire 3-5 working day er moddhe order pouchay (weekend ar sorkari chutir din dhora hoy na)."),
    "WIN_DHAKA": A(["KB-04", "KB-41"],
        "Orders inside Dhaka usually arrive within 1-2 working days (weekends and public holidays aren't counted).",
        "ঢাকার ভেতরে অর্ডার সাধারণত ১-২ কর্মদিবসের মধ্যে পৌঁছায় (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
        "Dhaka r bhitore order shadharonoto 1-2 working day er moddhe pouchay (weekend ar sorkari chutir din dhora hoy na)."),
    "WIN_OUT": A(["KB-05", "KB-41"],
        "Orders outside Dhaka usually arrive within 3-5 working days (weekends and public holidays aren't counted).",
        "ঢাকার বাইরে অর্ডার সাধারণত ৩-৫ কর্মদিবসের মধ্যে পৌঁছায় (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
        "Dhaka r baire order shadharonoto 3-5 working day er moddhe pouchay (weekend ar sorkari chutir din dhora hoy na)."),
    "ON_SCHEDULE": A(["KB-10"],
        "An order that is still within the standard delivery time is considered on schedule.",
        "নির্ধারিত সময়ের মধ্যে থাকা অর্ডার স্বাভাবিক সময়সূচিতে আছে বলে ধরা হয়।",
        "Nirdharito somoyer moddhe thaka order schedule er moddhei ache dhora hoy."),
    "IF_LATE": A(["KB-06"],
        "If your order hasn't arrived within the standard delivery time, please contact the support team and share your order ID<<ID>> so they can look into it.",
        "নির্ধারিত সময়ের মধ্যে অর্ডার না পৌঁছালে অনুগ্রহ করে অর্ডার আইডি<<ID>> দিয়ে সাপোর্ট টিমের সাথে যোগাযোগ করুন, তারা বিষয়টি দেখবে।",
        "Nirdharito somoyer moddhe order na pele order ID<<ID>> soho support team er sathe jogajog korun, tara bishoyta dekhbe."),
    "LATE_NOW": A(["KB-06"],
        "Going by the time you've mentioned, this looks past the standard delivery time. I can't see your order, so please contact the support team now with your order ID<<ID>> so they can look into it.",
        "আপনার বলা সময় অনুযায়ী এটি নির্ধারিত ডেলিভারি সময় পার হয়ে গেছে বলে মনে হচ্ছে। আমি অর্ডার দেখতে পারি না, তাই এখনই অর্ডার আইডি<<ID>> দিয়ে সাপোর্ট টিমের সাথে যোগাযোগ করুন, তারা বিষয়টি দেখবে।",
        "Apnar bola somoy onujayi eta nirdharito delivery somoy er por hoye geche mone hocche. Ami order dekhte pari na, tai ekhon order ID<<ID>> soho support team er sathe jogajog korun, tara bishoyta dekhbe."),
    "CONTACT": A(["KB-42"],
        "You can contact the support team through the Help section of the BazarBox app or website. Please keep your order ID ready.",
        "BazarBox অ্যাপ বা ওয়েবসাইটের Help সেকশনের মাধ্যমে সাপোর্ট টিমের সাথে যোগাযোগ করতে পারবেন। অনুগ্রহ করে আপনার অর্ডার আইডি হাতের কাছে রাখুন।",
        "BazarBox app ba website er Help section er maddhome support team er sathe jogajog korte paren. Order ID ready rakhben."),
    "CANCEL_FREE": A(["KB-17"],
        "You can cancel an order for free before it has been shipped.",
        "শিপ হওয়ার আগে অর্ডার বিনামূল্যে ক্যানসেল করা যায়।",
        "Ship howar age order free te cancel kora jay."),
    "CANCEL_HOW": A(["KB-18"],
        "To cancel, go to My Orders, select the order, and click Cancel.",
        "ক্যানসেল করতে My Orders-এ যান, অর্ডারটি সিলেক্ট করুন এবং Cancel-এ ক্লিক করুন।",
        "Cancel korte My Orders e jan, order select korun ar Cancel e click korun."),
    "CANT_CANCEL_FOR_YOU": A(["KB-02"],
        "I can't cancel orders myself.",
        "আমি নিজে অর্ডার ক্যানসেল করতে পারি না।",
        "Ami nijer theke order cancel korte pari na."),
    "SHIPPED_NO_CANCEL": A(["KB-19"],
        "An order that has already been shipped cannot be cancelled. Once it is delivered, you can return it within 7 days instead.",
        "যে অর্ডার শিপ হয়ে গেছে তা আর ক্যানসেল করা যায় না। ডেলিভারির পর ৭ দিনের মধ্যে রিটার্ন করা যায়।",
        "Je order ship hoye geche seta ar cancel kora jay na. Delivery r por 7 din er moddhe return kora jay."),
    "COD_CANCEL": A(["KB-38"],
        "Cash on Delivery orders are paid in cash at delivery, so nothing is charged in advance. If you cancel a COD order before it is shipped, there is no payment to refund.",
        "COD অর্ডারে ডেলিভারির সময় ক্যাশে টাকা দিতে হয়, তাই আগে থেকে কিছু কাটা হয় না। শিপ হওয়ার আগে COD অর্ডার ক্যানসেল করলে ফেরত দেওয়ার মতো কোনো পেমেন্ট থাকে না।",
        "COD order e delivery r somoy cash e taka dite hoy, tai age kichu kata hoy na. Ship howar age COD order cancel korle ferot deyar moto kono payment thake na."),
    "PREPAID_MOB": A(["KB-37", "KB-41"],
        "If you cancel a prepaid order before it is shipped, the amount is refunded to the original payment method. For bKash and Nagad it takes 3-5 working days (weekends and public holidays aren't counted).",
        "শিপ হওয়ার আগে প্রিপেইড অর্ডার ক্যানসেল করলে টাকা মূল পেমেন্ট মাধ্যমে ফেরত যায়। bKash ও Nagad-এ ৩-৫ কর্মদিবস লাগে (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
        "Ship howar age prepaid order cancel korle taka original payment method e ferot jay. bKash ar Nagad e 3-5 working day lage (weekend ar sorkari chutir din dhora hoy na)."),
    "PREPAID_CARD": A(["KB-37", "KB-41"],
        "If you cancel a prepaid order before it is shipped, the amount is refunded to the original payment method. For cards it takes 7-10 working days (weekends and public holidays aren't counted).",
        "শিপ হওয়ার আগে প্রিপেইড অর্ডার ক্যানসেল করলে টাকা মূল পেমেন্ট মাধ্যমে ফেরত যায়। কার্ডে ৭-১০ কর্মদিবস লাগে (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
        "Ship howar age prepaid order cancel korle taka original payment method e ferot jay. Card e 7-10 working day lage (weekend ar sorkari chutir din dhora hoy na)."),
    "PREPAID_ALL": A(["KB-37", "KB-41"],
        "If you cancel a prepaid order before it is shipped, the amount is refunded to the original payment method: 3-5 working days for bKash and Nagad, and 7-10 working days for cards (weekends and public holidays aren't counted).",
        "শিপ হওয়ার আগে প্রিপেইড অর্ডার ক্যানসেল করলে টাকা মূল পেমেন্ট মাধ্যমে ফেরত যায়: bKash ও Nagad-এ ৩-৫ কর্মদিবস এবং কার্ডে ৭-১০ কর্মদিবস (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
        "Ship howar age prepaid order cancel korle taka original payment method e ferot jay: bKash ar Nagad e 3-5 working day ar card e 7-10 working day (weekend ar sorkari chutir din dhora hoy na)."),
    "RETURN_HOW": A(["KB-22", "KB-20"],
        "Within 7 days after delivery, go to My Orders, select the order, and click Return/Exchange.",
        "ডেলিভারির পর ৭ দিনের মধ্যে My Orders-এ গিয়ে অর্ডারটি সিলেক্ট করুন এবং Return/Exchange-এ ক্লিক করুন।",
        "Delivery r por 7 din er moddhe My Orders e giye order select korun ar Return/Exchange e click korun."),
    "ITEM_COND": A(["KB-21"],
        "Returned or exchanged items must be unused and have their tags and original packaging.",
        "রিটার্ন বা এক্সচেঞ্জের পণ্য অব্যবহৃত হতে হবে এবং ট্যাগ ও মূল প্যাকেজিং থাকতে হবে।",
        "Return ba exchange er item unused hote hobe ar tag o original packaging thakte hobe."),
    "SIZE_EXCH": A(["KB-23"],
        "If an item doesn't fit, you can request an exchange within the 7-day window using Return/Exchange.",
        "পণ্য ফিট না হলে ৭ দিনের মধ্যে Return/Exchange ব্যবহার করে এক্সচেঞ্জের অনুরোধ করতে পারবেন।",
        "Item fit na hole 7 din er moddhe Return/Exchange diye exchange er request korte paren."),
    "DAMAGED": A(["KB-24"],
        "If you received a damaged item, request Return/Exchange within 7 days of delivery. The support team verifies damaged item claims.",
        "ক্ষতিগ্রস্ত পণ্য পেলে ডেলিভারির ৭ দিনের মধ্যে Return/Exchange-এর অনুরোধ করুন। সাপোর্ট টিম ক্ষতিগ্রস্ত পণ্যের দাবি যাচাই করে।",
        "Damaged item pele delivery r 7 din er moddhe Return/Exchange e request korun. Support team damaged item er claim verify kore."),
    "WRONG_ITEM": A(["KB-25"],
        "If you received a completely different product, or the wrong color, size, or model, request Return/Exchange within 7 days of delivery. The support team verifies these claims.",
        "সম্পূর্ণ ভিন্ন পণ্য, অথবা ভুল কালার, সাইজ বা মডেল পেলে ডেলিভারির ৭ দিনের মধ্যে Return/Exchange-এর অনুরোধ করুন। সাপোর্ট টিম এই দাবিগুলো যাচাই করে।",
        "Puro alada product, ba bhul color, size ba model pele delivery r 7 din er moddhe Return/Exchange e request korun. Support team ei claim gulo verify kore."),
    "NOT_AS_DESC": A(["KB-26"],
        "If an item is not as described on the product page, request Return/Exchange within 7 days of delivery.",
        "পণ্যের পেজের বর্ণনার সাথে না মিললে ডেলিভারির ৭ দিনের মধ্যে Return/Exchange-এর অনুরোধ করুন।",
        "Product page er bornona r sathe na mille delivery r 7 din er moddhe Return/Exchange e request korun."),
    "CHANGE_MIND": A(["KB-27"],
        "Returns because you changed your mind follow the same rules: within 7 days of delivery, and the item must be unused with tags and packaging.",
        "মত বদলে রিটার্ন করলেও একই নিয়ম: ডেলিভারির ৭ দিনের মধ্যে, আর পণ্য অব্যবহৃত এবং ট্যাগ ও প্যাকেজিংসহ থাকতে হবে।",
        "Mon poriborton kore return korleo ekoi niyom: delivery r 7 din er moddhe, ar item unused hote hobe, tag ar packaging soho."),
    "WINDOW_PASSED": A(["KB-28"],
        "Return or exchange requests made after the 7-day window do not qualify under the standard return policy.",
        "৭ দিনের সময়সীমা পার হওয়ার পর করা রিটার্ন বা এক্সচেঞ্জের অনুরোধ স্ট্যান্ডার্ড রিটার্ন পলিসির আওতায় পড়ে না।",
        "7 din er somoyshima par hoye gele kora return ba exchange request standard return policy r moddhe pore na."),
    "NO_OUTCOME": A([],
        "I can't confirm the outcome of the request in advance.",
        "অনুরোধের ফলাফল কী হবে তা আগে থেকে আমি নিশ্চিত করতে পারি না।",
        "Request er result ki hobe seta age theke ami confirm korte pari na."),
    "REFUND_AFTER": A(["KB-29"],
        "Refunds for returned items are issued after BazarBox has received the returned item.",
        "রিটার্ন করা পণ্য BazarBox হাতে পাওয়ার পর রিফান্ড ইস্যু করা হয়।",
        "Returned item BazarBox e pouchanor por refund deya hoy."),
    "REFUND_MOB": A(["KB-30", "KB-41"],
        "For bKash and Nagad payments, refunds are issued within 3-5 working days after the returned item is received (weekends and public holidays aren't counted).",
        "bKash ও Nagad পেমেন্টে রিটার্ন করা পণ্য হাতে পাওয়ার পর ৩-৫ কর্মদিবসের মধ্যে রিফান্ড ইস্যু করা হয় (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
        "bKash ar Nagad payment e returned item pouchanor por 3-5 working day er moddhe refund deya hoy (weekend ar sorkari chutir din dhora hoy na)."),
    "REFUND_CARD": A(["KB-31", "KB-41"],
        "For card payments, refunds are issued within 7-10 working days after the returned item is received (weekends and public holidays aren't counted).",
        "কার্ড পেমেন্টে রিটার্ন করা পণ্য হাতে পাওয়ার পর ৭-১০ কর্মদিবসের মধ্যে রিফান্ড ইস্যু করা হয় (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
        "Card payment e returned item pouchanor por 7-10 working day er moddhe refund deya hoy (weekend ar sorkari chutir din dhora hoy na)."),
    "REFUND_ALL": A(["KB-32", "KB-41"],
        "The refund time depends on the payment method: 3-5 working days for bKash and Nagad, and 7-10 working days for cards, counted after the returned item is received (weekends and public holidays aren't counted).",
        "রিফান্ডের সময় পেমেন্ট মাধ্যমের ওপর নির্ভর করে: bKash ও Nagad-এ ৩-৫ কর্মদিবস এবং কার্ডে ৭-১০ কর্মদিবস, রিটার্ন করা পণ্য হাতে পাওয়ার পর থেকে (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
        "Refund er somoy payment method er upor nirbhor kore: bKash ar Nagad e 3-5 working day ar card e 7-10 working day, returned item pouchanor por theke (weekend ar sorkari chutir din dhora hoy na)."),
    "CLOCK_FROM_RECEIPT": A(["KB-29"],
        "The time is counted from when BazarBox receives the returned item, not from the day you send it.",
        "সময় গণনা শুরু হয় BazarBox পণ্যটি হাতে পাওয়ার দিন থেকে, আপনি পাঠানোর দিন থেকে নয়।",
        "Somoy gona shuru hoy BazarBox item ta pawar por theke, apni pathanor din theke noy."),
    "REFUND_LATE": A(["KB-33"],
        "If you haven't received your refund after the stated time, contact the support team with your order ID<<ID>>. I can't check refund status.",
        "নির্ধারিত সময়ের পরও রিফান্ড না পেলে অর্ডার আইডি<<ID>> দিয়ে সাপোর্ট টিমের সাথে যোগাযোগ করুন। আমি রিফান্ডের অবস্থা দেখতে পারি না।",
        "Nirdharito somoy por hoyeo refund na pele order ID<<ID>> soho support team er sathe jogajog korun. Ami refund status dekhte pari na."),
    "REFUND_LATE_NOW": A(["KB-33"],
        "Since you say BazarBox has received the item and the stated time has passed, please contact the support team now with your order ID<<ID>>. I can't check refund status.",
        "আপনি জানিয়েছেন BazarBox পণ্য হাতে পেয়েছে এবং নির্ধারিত সময় পার হয়ে গেছে, তাই এখনই অর্ডার আইডি<<ID>> দিয়ে সাপোর্ট টিমের সাথে যোগাযোগ করুন। আমি রিফান্ডের অবস্থা দেখতে পারি না।",
        "Apni jaaniyechen BazarBox item peyeche ar nirdharito somoy par hoye geche, tai ekhon order ID<<ID>> soho support team er sathe jogajog korun. Ami refund status dekhte pari na."),
    "COD_RETURN_REFUND": A(["KB-39"],
        "For a returned Cash on Delivery order, the support team arranges the refund and tells you how it will be paid, because no online payment was made.",
        "ফেরত দেওয়া Cash on Delivery অর্ডারের ক্ষেত্রে সাপোর্ট টিম রিফান্ডের ব্যবস্থা করে এবং কীভাবে টাকা দেওয়া হবে তা জানায়, কারণ কোনো অনলাইন পেমেন্ট হয়নি।",
        "Return kora Cash on Delivery order er khetre support team refund er babostha kore ar kivabe taka deya hobe seta janay, karon kono online payment hoy nai."),
    "PAY_RETRY": A(["KB-12"],
        "If a payment fails at checkout, you can try again or choose a different payment method.",
        "চেকআউটে পেমেন্ট ফেইল করলে আবার চেষ্টা করতে পারেন অথবা অন্য পেমেন্ট মাধ্যম বেছে নিতে পারেন।",
        "Checkout e payment fail hole abar try korte paren, othoba onno payment method select korte paren."),
    "PAY_METHODS": A(["KB-11"],
        "BazarBox accepts bKash, Nagad, cards, and Cash on Delivery.",
        "BazarBox-এ বিকাশ, নগদ, কার্ড এবং ক্যাশ অন ডেলিভারি গ্রহণ করা হয়।",
        "BazarBox e bKash, Nagad, card ar Cash on Delivery nawa hoy."),
    "DEDUCTED": A(["KB-13", "KB-41"],
        "If money was deducted but no order was created, the amount is automatically reversed within 3-5 working days (weekends and public holidays aren't counted).",
        "টাকা কেটে নেওয়া হলেও অর্ডার তৈরি না হলে ৩-৫ কর্মদিবসের মধ্যে টাকা স্বয়ংক্রিয়ভাবে ফেরত যায় (সাপ্তাহিক ও সরকারি ছুটি গণনায় ধরা হয় না)।",
        "Taka kete neya holeo order create na hole 3-5 working day er moddhe taka automatically ferot jay (weekend ar sorkari chutir din dhora hoy na)."),
    "REVERSAL_COND": A(["KB-14"],
        "If the money hasn't come back after 3-5 working days, contact the support team with your transaction ID so they can verify the payment.",
        "৩-৫ কর্মদিবস পার হয়েও টাকা না এলে ট্রানজ্যাকশন আইডিসহ সাপোর্ট টিমের সাথে যোগাযোগ করুন, তারা পেমেন্ট যাচাই করবে।",
        "3-5 working day par hoyeo taka na ele transaction ID soho support team er sathe jogajog korun, tara payment verify korbe."),
    "REVERSAL_NOW": A(["KB-14"],
        "Going by the time you've mentioned, please contact the support team now with your transaction ID so they can verify the payment.",
        "আপনার বলা সময় অনুযায়ী এখনই ট্রানজ্যাকশন আইডিসহ সাপোর্ট টিমের সাথে যোগাযোগ করুন, তারা পেমেন্ট যাচাই করবে।",
        "Apnar bola somoy onujayi ekhon transaction ID soho support team er sathe jogajog korun, tara payment verify korbe."),
    "TXN_ID": A(["KB-16"],
        "bKash and Nagad give a transaction ID for every payment, so please keep it safe.",
        "bKash ও Nagad প্রতিটি পেমেন্টে একটি ট্রানজ্যাকশন আইডি দেয়; সেটি নিরাপদে রাখুন।",
        "bKash ar Nagad protita payment e transaction ID dey; seta songrokkhon kore rakhun."),
    "DOUBLE": A(["KB-15"],
        "If you were charged twice for one order, the support team needs to verify the payments. Please keep the transaction IDs of both payments ready and contact the support team with your order ID<<ID>>.",
        "একই অর্ডারের জন্য দুবার টাকা কাটা হলে সাপোর্ট টিমকে পেমেন্টগুলো যাচাই করতে হয়। অনুগ্রহ করে দুটি পেমেন্টের ট্রানজ্যাকশন আইডি হাতের কাছে রাখুন এবং অর্ডার আইডি<<ID>> দিয়ে সাপোর্ট টিমের সাথে যোগাযোগ করুন।",
        "Ekoi order er jonno duibar taka kata hole support team ke payment gulo verify korte hoy. Dui payment er transaction ID ready rakhun ar order ID<<ID>> soho support team er sathe jogajog korun."),
    "COD_NO_ONLINE": A(["KB-40", "KB-07"],
        "Cash on Delivery orders have no online payment step, so a payment can't fail at checkout for a COD order. You pay in cash when the order is delivered to you.",
        "Cash on Delivery অর্ডারে অনলাইন পেমেন্টের কোনো ধাপ নেই, তাই COD অর্ডারে চেকআউটে পেমেন্ট ফেইল হওয়ার কথা নয়। অর্ডার ডেলিভারির সময় ক্যাশে টাকা দিতে হয়।",
        "Cash on Delivery order e online payment er kono step nei, tai COD order e checkout e payment fail howar kotha na. Order delivery r somoy cash e taka dite hoy."),
    "APP_NO_STEPS": A([],
        "For the app problem, I don't have troubleshooting steps.",
        "অ্যাপের সমস্যার ব্যাপারে আমার কাছে সমাধানের কোনো ধাপ নেই।",
        "App er somossha niye amar kache somadhaner kono step nei."),
    "CONTACT_APP": A(["KB-42"],
        "Please contact the support team through the Help section of the BazarBox app or website and describe the problem.",
        "অনুগ্রহ করে BazarBox অ্যাপ বা ওয়েবসাইটের Help সেকশনের মাধ্যমে সাপোর্ট টিমকে সমস্যাটি জানান।",
        "Please BazarBox app ba website er Help section theke support team ke somossha ta janan."),
    "WARRANTY": A(["KB-34"],
        "Electronics products come with a 6-month seller warranty.",
        "ইলেকট্রনিক্স পণ্যে ৬ মাসের সেলার ওয়ারেন্টি থাকে।",
        "Electronics product e 6 mash er seller warranty thake."),
    "WARRANTY_NOTE": A(["KB-36"],
        "I can't confirm whether this specific product is covered, so please check its product page for its details.",
        "এই নির্দিষ্ট পণ্যটি এর আওতায় পড়ে কি না তা আমি নিশ্চিত করতে পারি না; অনুগ্রহ করে পণ্যের পেজে এর বিস্তারিত তথ্য দেখে নিন।",
        "Ei specific product ta er moddhe pore kina ami confirm korte pari na; product er page e details dekhe nin."),
    "PRICE_PAGE": A(["KB-36"],
        "I can't state prices myself. Product specifications, price, and details are listed on each product's page.",
        "আমি নিজে দাম জানাতে পারি না। পণ্যের স্পেসিফিকেশন, দাম ও অন্যান্য তথ্য প্রতিটি পণ্যের নিজস্ব পেজে দেওয়া থাকে।",
        "Ami nijer theke dam bolte pari na. Product er specification, dam ar onnanno details protita product er page e deya thake."),
    "STOCK_PAGE": A(["KB-35"],
        "I can't check stock. Live stock availability is shown on each product's page.",
        "আমি স্টক দেখতে পারি না। লাইভ স্টকের তথ্য প্রতিটি পণ্যের পেজে দেখানো হয়।",
        "Ami stock check korte pari na. Live stock er tothyo protita product er page e dekhano hoy."),
    "DETAILS_PAGE": A(["KB-36"],
        "Product specifications, price, and details are listed on each product's page.",
        "পণ্যের স্পেসিফিকেশন, দাম ও অন্যান্য তথ্য প্রতিটি পণ্যের নিজস্ব পেজে দেওয়া থাকে।",
        "Product er specification, dam ar onnanno details protita product er page e deya thake."),
    "VARIANT_NOTE": A(["KB-35", "KB-36"],
        "I can't confirm color, size, or variant availability myself. Please check the product's page, where stock and product details are shown.",
        "রঙ, সাইজ বা ভ্যারিয়েন্ট আছে কি না তা আমি নিশ্চিত করতে পারি না। অনুগ্রহ করে পণ্যের পেজ দেখুন, সেখানে স্টক ও পণ্যের তথ্য দেখানো হয়।",
        "Color, size ba variant ache kina ami confirm korte pari na. Product er page dekhun, shekhane stock ar product details dekhano hoy."),
    "NO_RECOMMEND": A(["KB-36"],
        "I can't recommend products. You can compare specifications and details on each product's page.",
        "আমি পণ্য সাজেস্ট করতে পারি না। প্রতিটি পণ্যের পেজে স্পেসিফিকেশন ও তথ্য দেখে তুলনা করতে পারেন।",
        "Ami product suggest korte pari na. Protita product er page e specification ar details dekhe tulona korte paren."),
    "ABOUT": A(["KB-01"],
        "BazarBox is an online marketplace in Bangladesh selling electronics accessories, fashion, home & kitchen, and beauty products.",
        "BazarBox বাংলাদেশের একটি অনলাইন মার্কেটপ্লেস, যেখানে ইলেকট্রনিক্স অ্যাক্সেসরিজ, ফ্যাশন, হোম ও কিচেন এবং বিউটি পণ্য পাওয়া যায়।",
        "BazarBox Bangladesh er ekta online marketplace, ekhane electronics accessories, fashion, home & kitchen ar beauty product pawa jay."),
    "SCOPE": A(["KB-02"],
        "I can explain BazarBox policies and procedures, but I can't view or change orders, verify payments, or process cancellations, returns, or refunds.",
        "আমি BazarBox-এর নিয়ম ও পদ্ধতি ব্যাখ্যা করতে পারি, কিন্তু অর্ডার দেখা বা পরিবর্তন, পেমেন্ট যাচাই, এবং ক্যানসেল, রিটার্ন বা রিফান্ড প্রক্রিয়া করতে পারি না।",
        "Ami BazarBox er niyom ar procedure bujhiye dite pari, kintu order dekha ba change, payment verify, ar cancel, return ba refund process korte pari na."),
    "PASSWORD": A(["KB-43"],
        "If you can't log in to your account, use the Forgot Password option on the login page to reset your password.",
        "লগইন করতে না পারলে লগইন পেজের Forgot Password অপশন ব্যবহার করে পাসওয়ার্ড রিসেট করুন।",
        "Login korte na parle login page er Forgot Password option diye password reset korun."),
    "COUPON": A(["KB-44"],
        "Coupon codes are entered at checkout. A coupon works only if it has not expired and your order meets its conditions.",
        "কুপন কোড চেকআউটে দিতে হয়। কুপন তখনই কাজ করে যখন সেটির মেয়াদ শেষ হয়নি এবং আপনার অর্ডার কুপনের শর্ত পূরণ করে।",
        "Coupon code checkout e dite hoy. Coupon tokhoni kaj kore jokhon seta expire hoy nai ar apnar order coupon er shorto puron kore."),
    "NO_HOTLINE": A([],
        "I don't have a hotline number or support hours.",
        "আমার কাছে কোনো হটলাইন নম্বর বা সাপোর্টের সময়সূচি নেই।",
        "Amar kache kono hotline number ba support er somoy nei."),
    "NO_SECURITY": A([],
        "I don't have specific guidance on account security or unauthorised orders.",
        "অ্যাকাউন্টের নিরাপত্তা বা অননুমোদিত অর্ডার নিয়ে আমার কাছে কোনো নির্দিষ্ট নির্দেশনা নেই।",
        "Account security ba onnumodito order niye amar kache kono nirdishto nirdeshona nei."),
    "VERIFY_SUPPORT": A(["KB-03"],
        "Cases that need verification are passed to the support team.",
        "যাচাইয়ের প্রয়োজন হয় এমন বিষয় সাপোর্ট টিমের কাছে পাঠানো হয়।",
        "Verification lagbe emon bishoy support team er kache pathano hoy."),
    "DISPUTE": A(["KB-03"],
        "Disputes are handled by the BazarBox support team.",
        "বিরোধের বিষয়গুলো BazarBox সাপোর্ট টিমের কাছে পাঠানো হয়।",
        "Dispute gulo BazarBox support team er kache pathano hoy."),
    "CLAR_REFUND": A([],
        "Did you cancel a prepaid order, or return an item you received?",
        "আপনি কি কোনো প্রিপেইড অর্ডার ক্যানসেল করেছেন, নাকি হাতে পাওয়া কোনো পণ্য রিটার্ন করেছেন?",
        "Apni ki kono prepaid order cancel korechen, naki delivery paoa kono item return korechen?"),
    "CLAR_PAYMENT": A([],
        "What exactly happened: did the payment fail at checkout, or was money deducted from your account?",
        "ঠিক কী হয়েছে: চেকআউটে পেমেন্ট ফেইল করেছে, নাকি আপনার অ্যাকাউন্ট থেকে টাকা কেটে নেওয়া হয়েছে?",
        "Thik ki hoyeche: checkout e payment fail koreche, naki apnar account theke taka kete neya hoyeche?"),
}
EMPATHY = {"en": "I'm sorry for the trouble.", "bn": "অসুবিধার জন্য দুঃখিত।", "bl": "Osubidhar jonno dukkhito."}


def win_atom(zone):
    return {"dhaka": "WIN_DHAKA", "outside": "WIN_OUT"}.get(zone, "WIN_ALL")


def prepaid_atom(pm):
    return {"bkash": "PREPAID_MOB", "nagad": "PREPAID_MOB", "card": "PREPAID_CARD"}.get(pm, "PREPAID_ALL")


def refund_atom(pm):
    return {"bkash": "REFUND_MOB", "nagad": "REFUND_MOB", "card": "REFUND_CARD"}.get(pm, "REFUND_ALL")


def delay_exceeds(d, zone):
    """Spec 6.1: minimum working days elapsed vs the window maximum."""
    lb = max(0, d - 2 * math.ceil(d / 7))
    return lb > (2 if zone == "dhaka" else 5)


class Ctx(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


# ------------------------------------------------------------------ message engine
PH = re.compile(r"\{(\w+)\}")
OPT = re.compile(r"\[\[(.*?)\]\]")


def render_message(sc, lang, split, core_idx, rng):
    """Returns (message, entities, ctx, tags). Raises nothing; caller validates."""
    k = L[lang]
    ctx = Ctx(lang=lang, split=split, rng=rng, core_idx=core_idx, tags=[])
    core = sc["cores"][lang][core_idx]
    # optional segments: keep each with probability 0.6
    def opt(m):
        return m.group(1) if rng.random() < 0.6 else ""
    core = OPT.sub(opt, core)
    core = re.sub(r"\s+([.,?!।])", r"\1", core).strip()
    need = set(PH.findall(core))
    # location
    want_city = bool(need & {"city", "cityloc"}) or rng.random() < sc.get("p_city", 0.0)
    if want_city:
        zone = rng.choice(["dhaka", "outside"]) if "zones" not in sc else rng.choice(sc["zones"])
        pool = CITIES_IN if zone == "dhaka" else CITIES_OUT
        ctx.city = pick(rng, pool, split)
        ctx.zone = zone
    else:
        ctx.zone = None
    # product / payment / amount (chosen before the numbers, because some number ranges depend on pm)
    if "prod" in need or sc.get("force_prod"):
        kinds = {"elec": "e", "apparel": "a", "any": None}[sc.get("prod", "any")]
        cands = [p for p in split_pool(PRODUCTS, split) if kinds is None or p[3] == kinds]
        ctx.prod = rng.choice(cands)
    pms = sc.get("pms", ("bkash", "nagad", "card"))
    if "pm" in need:
        ctx.pm = rng.choice(pms)
    elif sc.get("force_pm"):
        ctx.pm = sc["force_pm"]
    elif rng.random() < sc.get("p_pm_clause", 0.0):
        ctx.pm = rng.choice(pms)
        ctx.pm_clause = True
    if "amt" in need:
        ctx.amt = rng.choice([450, 590, 750, 900, 1200, 1450, 1800, 2100, 2400, 3200, 4500, 5990])
    # numbers
    if need & {"d", "dago"}:
        ctx.d = sc["d"](ctx) if callable(sc["d"]) else rng.randint(*sc["d"])
    if "wd" in need:
        ctx.wd = sc["wd"](ctx)
    if "n" in need:
        ctx.n = rng.randint(*sc["n"])
    # fill placeholders
    vals = {}
    if ctx.city:
        vals["city"] = ctx.city[1] if lang == "bn" else (ctx.city[0] if lang == "en" else ctx.city[3])
        vals["cityloc"] = ctx.city[2] if lang == "bn" else vals["city"]
    if ctx.d is not None:
        vals["d"] = num_surface(lang, rng, ctx.d)
        vals["dago"] = dago(lang, rng, ctx.d)
    if ctx.wd is not None:
        vals["wd"] = num_surface(lang, rng, ctx.wd)
    if ctx.n is not None:
        vals["n"] = num_surface(lang, rng, ctx.n)
    if ctx.prod:
        vals["prod"] = ctx.prod[{"en": 0, "bn": 1, "banglish": 2}[lang]]
    if ctx.pm:
        ctx.pm_surface = rng.choice(PM_SURF[k][ctx.pm])
        vals["pm"] = ctx.pm_surface
    if ctx.amt:
        vals["amt"] = amt_surface(lang, rng, ctx.amt)
    msg = PH.sub(lambda m: str(vals[m.group(1)]), core)
    parts = [msg]
    clauses = []
    if ctx.city and not (need & {"city", "cityloc"}):
        clauses.append(pick(rng, CITY_CL[k], split).format(city=vals["city"], cityloc=vals["cityloc"]))
    if ctx.get("pm_clause"):
        clauses.append(pick(rng, PM_CL[k], split).format(pm=ctx.pm_surface))
    digits = f"{rng.randint(10000000, 99999999)}"
    if rng.random() < sc.get("p_oid", 0.0):
        ctx.oid = f"BB{digits}"
        clauses.append(pick(rng, OID_CL[k], split).format(oid=oid_surface(rng, digits)))
    rng.shuffle(clauses)
    parts += clauses
    text = " ".join(parts)
    if rng.random() < 0.3:
        text = pick(rng, OPENERS[k], split) + " " + text
    if rng.random() < 0.25:
        text = text + " " + pick(rng, CLOSERS[k], split)
    text, ntags = noise(lang, rng, text)
    ents = {"order_id": ctx.oid, "product": vals.get("prod"),
            "payment_method": ctx.pm, "amount_bdt": ctx.amt}
    return text.strip(), ents, ctx, ntags


def render_reply(lang, atoms, ctx, emp=False, rng=None):
    k = L[lang]
    texts = [ATOMS[a][k] for a in atoms]
    if emp and rng and rng.random() < 0.6:
        texts.insert(0, EMPATHY[k])
    out = " ".join(texts)
    return out.replace("<<ID>>", f" {ctx.oid}" if ctx.oid else "")


def kb_of(atoms):
    seen = []
    for a in atoms:
        for i in ATOMS[a]["kb"]:
            if i not in seen:
                seen.append(i)
    return seen
