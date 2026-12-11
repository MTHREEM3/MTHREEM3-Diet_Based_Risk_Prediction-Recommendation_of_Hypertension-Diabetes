"""
i18n.py — backend text for English (en) and Burmese (my).

Only the user-facing text the server generates lives here: advice lines, notes,
diet-check rows and risk labels. The front-end owns its own chrome strings.

Every public function is defensive: unknown language falls back to English and
missing numbers are handled gracefully so a half-filled meal log never crashes.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

LANGUAGES = ("en", "my")


def normalize(lang: Optional[str]) -> str:
    value = str(lang or "en").strip().lower()
    if value.startswith("my") or value in ("burmese", "mm", "my-mm"):
        return "my"
    return "en"


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


RISK = {
    "en": {"Low": "Low", "Elevated": "Elevated", "High": "High"},
    "my": {"Low": "နည်း", "Elevated": "အလယ်အလတ်", "High": "မြင့်"},
}


def risk_label(lang: Optional[str], level: Optional[str]) -> str:
    lang = normalize(lang)
    return RISK[lang].get(str(level or "Low"), str(level or "Low"))


# ──────────────────────────────────────────────────────────────────────────────
#  Advice
# ──────────────────────────────────────────────────────────────────────────────
ADVICE = {
    "en": {
        "sodium": ("Sodium averages about {v:,.0f} mg/day (WHO suggests under 2,000 mg). "
                   "Cut back on ngapi, balachaung, dried fish, fish sauce and instant-noodle seasoning."),
        "potassium": ("Potassium looks low. Bananas, pumpkin, roselle leaves, beans and other "
                      "vegetables help."),
        "sugar": ("Sugar averages about {v:,.0f} g/day. Swapping sweet milk tea, soft drinks and "
                  "bubble tea for plain tea, water or unsweetened drinks is the easiest change."),
        "fiber": ("Fibre is below 25 g/day. Add vegetables, beans (e.g. butter bean curry), "
                  "pennywort or tomato salad, and brown rice."),
        "satfat": ("Saturated fat is high. Choose steamed or grilled fish over pork belly and "
                   "oily curries."),
        "alcohol": ("Alcohol averages more than one standard drink per day; cutting down helps "
                    "both conditions."),
        "positive": ("Because at least one screen is positive, ask a clinician for an HbA1c and a "
                     "blood-pressure check - those tests, not this tool, confirm or rule out the "
                     "condition."),
        "all_good": ("Nothing in this week's pattern crosses a screening threshold. Keep a varied "
                     "diet with plenty of vegetables and moderate salt."),
    },
    "my": {
        "sodium": ("ဆိုဒီယမ်ပျမ်းမျှ {v:,.0f} မီလီဂရမ်/နေ့ ဖြစ်နေသည် (WHO အကြံပြုချက်မှာ ၂,၀၀၀ မီလီဂရမ်အောက်)။ "
                   "ငါးပိ၊ ဘာလာချောင်း၊ ငါးခြောက်၊ ငါးငံပြာရည်နှင့် ခေါက်ဆွဲအထုပ်အမွှေးများကို လျှော့ပါ။"),
        "potassium": ("ပိုတက်စီယမ် နည်းနေသည်။ ငှက်ပျောသီး၊ ရွှေဖရုံသီး၊ ချဉ်ပုံရွက်၊ ပဲနှင့် အခြားဟင်းသီးဟင်းရွက်များ "
                      "ကူညီနိုင်သည်။"),
        "sugar": ("သကြားပျမ်းမျှ {v:,.0f} ဂရမ်/နေ့ ဖြစ်နေသည်။ ချိုသောလက်ဖက်ရည်၊ အချိုရည်နှင့် ဘောလုံးလက်ဖက်ရည်ကို "
                  "ရိုးရိုးလက်ဖက်ရည်၊ ရေ သို့မဟုတ် အချိုမပါသောအချိုရည်ဖြင့် လဲလှယ်ခြင်းသည် အလွယ်ဆုံးပြောင်းလဲမှုဖြစ်သည်။"),
        "fiber": ("ဖိုက်ဘာသည် ၂၅ ဂရမ်/နေ့အောက် နည်းနေသည်။ ဟင်းသီးဟင်းရွက်၊ ပဲ (ဥပမာ ပဲပြားဟင်း)၊ ချဉ်ပုံရွက် "
                  "သို့မဟုတ် ခရမ်းချဉ်သုပ်နှင့် ဆန်လုံးညိုတို့ကို ထည့်ပါ။"),
        "satfat": ("ပြည့်ဝဆီ မြင့်နေသည်။ ဝက်သားဗိုက်နှင့် ဆီပါသောဟင်းများအစား ပေါင်းချက်သော သို့မဟုတ် ကင်ထားသောငါးကို "
                   "ရွေးပါ။"),
        "alcohol": ("အရက်သည် တစ်နေ့လျှင် စံတစ်ခွက်ထက် ပိုနေသည်။ လျှော့ချခြင်းက ရောဂါနှစ်မျိုးစလုံးအတွက် ကူညီသည်။"),
        "positive": ("စစ်ဆေးမှုအနည်းဆုံးတစ်ခု positive ဖြစ်နေသောကြောင့် HbA1c နှင့် သွေးပေါင်ချိန် စစ်ဆေးရန် "
                     "ဆရာဝန်ကို တိုင်ပင်ပါ — ဤကိရိယာမဟုတ်ဘဲ ထိုစစ်ဆေးမှုများက အတည်ပြု သို့မဟုတ် ဖယ်ထုတ်နိုင်သည်။"),
        "all_good": ("ဤအပတ် အာဟာရပုံစံသည် စစ်ဆေးမှု သတ်မှတ်ချက်တစ်ခုကိုမျှ မကျော်လွန်ပါ။ ဟင်းသီးဟင်းရွက် များများနှင့် "
                     "ဆားအနည်းငယ်သာ ထည့်သော မျိုးစုံအစားအစာကို ဆက်လုပ်ပါ။"),
    },
}

NOTES = {
    "en": {
        "imputed": ("{given} of {total} nutrients were provided; the rest were filled with the "
                    "population median used in training."),
        "imputed_flagged": ("{given} of {total} nutrients were provided; the rest were filled with "
                            "the population median used in training and the record was flagged as "
                            "incomplete."),
        "days_repeated": "{n} day(s) logged; the days were repeated to fill a week.",
        "intake_unusual": ("Average intake is {v:,.0f} kcal/day, which looks incomplete or unusual. "
                           "Log everything eaten and drunk for a reliable estimate."),
        "dishes_not_found": "Dishes not found in the cuisine table: {list}",
        "dishes_matched": "Matched {n} dish entries across {d} day(s).",
        "saved": "Saved to your screening history.",
    },
    "my": {
        "imputed": ("အာဟာရဓာတ် {given} / {total} ခုသာ ပေးထားသည်; ကျန်သည်များကို သင်တန်းသုံး ပျမ်းမျှတန်ဖိုး (median) "
                    "ဖြင့် ဖြည့်ထားသည်။"),
        "imputed_flagged": ("အာဟာရဓာတ် {given} / {total} ခုသာ ပေးထားသည်; ကျန်သည်များကို သင်တန်းသုံး ပျမ်းမျှတန်ဖိုးဖြင့် "
                            "ဖြည့်ထားပြီး မှတ်တမ်းကို မပြည့်စုံဟု အမှတ်အသားပြုထားသည်။"),
        "days_repeated": "ရက် {n} ရက် မှတ်တမ်းတင်ထားသည်; အပတ်ပြည့်ရန် ထိုရက်များကို ထပ်ထားသည်။",
        "intake_unusual": ("ပျမ်းမျှစားသုံးမှုမှာ {v:,.0f} ကယ်လိုရီ/နေ့ ဖြစ်ပြီး မပြည့်စုံ သို့မဟုတ် ပုံမှန်မဟုတ်ပုံရသည်။ "
                           "ယုံကြည်ရသော ခန့်မှန်းချက်အတွက် စားသောက်သမျှကို မှတ်တမ်းတင်ပါ။"),
        "dishes_not_found": "ဟင်းပွဲစာရင်းတွင် မတွေ့သောအရာများ: {list}",
        "dishes_matched": "{d} ရက်အတွင်း ဟင်းပွဲ {n} ခု ကိုက်ညီပါသည်။",
        "saved": "သင့်ရာဇဝင်ထဲသို့ သိမ်းဆည်းပြီးပါပြီ။",
    },
}


def advice(lang: Optional[str], avg: Dict[str, Any], dm_pos: bool, htn_pos: bool) -> List[str]:
    lang = normalize(lang)
    text = ADVICE[lang]

    def g(key):
        v = _num(avg.get(key))
        return v

    sod, pot, sug, fib, sat, alc = (g("sodium_mg"), g("potassium_mg"), g("sugar_g"),
                                    g("fiber_g"), g("sat_fat_g"), g("alcohol_g"))
    out: List[str] = []
    if sod is not None and sod > 2000:
        out.append(text["sodium"].format(v=sod))
    if pot is not None and pot < 3500 and (htn_pos or (sod is not None and sod > 2000)):
        out.append(text["potassium"])
    if sug is not None and sug > 50:
        out.append(text["sugar"].format(v=sug))
    if fib is not None and fib < 25 and (dm_pos or htn_pos):
        out.append(text["fiber"])
    if sat is not None and sat > 20:
        out.append(text["satfat"])
    if alc is not None and alc > 14:
        out.append(text["alcohol"])
    if dm_pos or htn_pos:
        out.append(text["positive"])
    if not out:
        out.append(text["all_good"])
    return out


# ──────────────────────────────────────────────────────────────────────────────
#  Diet check (WHO-style traffic lights)
# ──────────────────────────────────────────────────────────────────────────────
# key, rule-unit, direction, good, watch
DIET_RULES = [
    ("sugar_g", "max", 50, 75),
    ("sodium_mg", "max", 2000, 3000),
    ("sat_fat_pct", "max", 10, 12),
    ("fiber_g", "min", 25, 15),
    ("potassium_mg", "min", 3500, 2500),
    ("alcohol_g", "max", 14, 28),
]

DIET_META = {
    "en": {
        "sugar_g": ("Sugar", "g/day", "50 g or less"),
        "sodium_mg": ("Sodium", "mg/day", "2,000 mg or less"),
        "sat_fat_pct": ("Saturated fat", "% of energy", "10% or less"),
        "fiber_g": ("Fibre", "g/day", "25 g or more"),
        "potassium_mg": ("Potassium", "mg/day", "3,500 mg or more"),
        "alcohol_g": ("Alcohol", "g/day", "14 g or less"),
    },
    "my": {
        "sugar_g": ("သကြား", "g/day", "50 ဂရမ် သို့မဟုတ် အောက်"),
        "sodium_mg": ("ဆိုဒီယမ်", "mg/day", "2,000 မီလီဂရမ် သို့မဟုတ် အောက်"),
        "sat_fat_pct": ("ပြည့်ဝဆီ", "% of energy", "စွမ်းအင်၏ 10% သို့မဟုတ် အောက်"),
        "fiber_g": ("ဖိုက်ဘာ", "g/day", "25 ဂရမ် သို့မဟုတ် အထက်"),
        "potassium_mg": ("ပိုတက်စီယမ်", "mg/day", "3,500 မီလီဂရမ် သို့မဟုတ် အထက်"),
        "alcohol_g": ("အရက်", "g/day", "14 ဂရမ် သို့မဟုတ် အောက်"),
    },
}

STATUS_LABEL = {
    "en": {
        "max": {"good": "On track", "watch": "A bit high", "high": "Too high"},
        "min": {"good": "On track", "watch": "A bit low", "high": "Too low"},
        "unknown": "Not recorded",
    },
    "my": {
        "max": {"good": "သင့်တင့်", "watch": "အနည်းငယ်မြင့်", "high": "အလွန်မြင့်"},
        "min": {"good": "သင့်တင့်", "watch": "အနည်းငယ်နည်း", "high": "အလွန်နည်း"},
        "unknown": "မှတ်တမ်းမရှိ",
    },
}


def diet_check(lang: Optional[str], avg: Dict[str, Any]) -> List[dict]:
    lang = normalize(lang)
    meta = DIET_META[lang]
    labels = STATUS_LABEL[lang]

    def val(key):
        return _num(avg.get(key))

    out = []
    for key, kind, good, watch in DIET_RULES:
        label, unit, target = meta[key]
        if key == "sat_fat_pct":
            sf, cal = val("sat_fat_g"), val("calories")
            v = sf * 9 / cal * 100 if sf is not None and cal else None
        else:
            v = val(key)
        if v is None:
            status, text = "unknown", labels["unknown"]
        elif kind == "max":
            status = "good" if v <= good else "watch" if v <= watch else "high"
            text = labels["max"][status]
        else:
            status = "good" if v >= good else "watch" if v >= watch else "high"
            text = labels["min"][status]
        out.append({"key": key, "label": label, "unit": unit, "target": target,
                    "value": None if v is None else round(v, 1), "status": status,
                    "status_label": text})
    return out


def note(lang: Optional[str], key: str, **kwargs) -> str:
    lang = normalize(lang)
    template = NOTES[lang].get(key) or NOTES["en"].get(key) or key
    try:
        return template.format(**kwargs)
    except (KeyError, IndexError, ValueError):
        return template
