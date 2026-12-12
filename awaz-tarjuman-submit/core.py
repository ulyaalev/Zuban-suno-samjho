"""Core translation logic for Awaz Tarjuman — testable, stdlib-first.

Translation = fuzzy match against the curated multilingual phrase dataset
(phrases.json), honestly labelled as phrasebook matching. rapidfuzz is
used when installed; difflib fallback otherwise. Live neural translation
(NLLB etc.) is an optional Streamlit-path extra, never faked here.
"""
import difflib
import json
import re
import unicodedata
from pathlib import Path

try:
    from rapidfuzz import fuzz
    MATCHER = "rapidfuzz"
except ImportError:
    fuzz = None
    MATCHER = "difflib-fallback"

BASE = Path(__file__).resolve().parent

try:
    from transliterate import transliterate
except Exception:  # pragma: no cover
    def transliterate(text):
        return text, False
CONFIRM_THRESHOLD = 75  # below this, UI must show confirm-your-meaning cards

# Transparent safety layer: can only RAISE urgency, never lower it.
EMERGENCY_WORDS = ["seena", "seene", "chhati", "saans", "saah", "ambulance",
                   "behosh", "khoon", "wina", "aag", "agg", "emergency",
                   "سینے", "سانس", "بے ہوش", "خون", "آگ", "ایمبولینس",
                   "سینه", "ساه", "بې هوښه", "وینه", "اور"]
URGENT_WORDS = ["jaldi", "zar", "dard", "bukhar", "taba", "madad",
                "درد", "بخار", "مدد", "درد", "تبه", "مرسته", "urgent", "pain"]


def load_phrases(path=None):
    return json.loads(Path(path or BASE / "phrases.json")
                      .read_text(encoding="utf-8"))


def normalize(text):
    text = unicodedata.normalize("NFC", text or "").lower()
    text = re.sub(r"[ً-ٰٟ]", "", text)
    text = text.replace("ے", "ی").replace("ھ", "ہ")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    variants = {"mujhay": "mujhe", "chahiyay": "chahiye", "mainu": "mainu",
                "kinne": "kitne", "kinna": "kitna", "bahut": "bohat",
                "dawai": "dawa", "bukhaar": "bukhar"}
    return " ".join(variants.get(w, w) for w in text.split())


def similarity(a, b):
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return 0.0
    if fuzz is not None:
        return max(fuzz.ratio(a, b), fuzz.token_sort_ratio(a, b))
    # difflib: character ratio + token overlap, so word order may vary
    char = difflib.SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    token = len(ta & tb) / max(len(ta | tb), 1)
    return 100 * max(char, 0.5 * char + 0.5 * token + (0.25 if token == 1 else 0))


def phrase_text(phrase, lang):
    entry = phrase[lang]
    return entry.get("script") or entry.get("roman", "")


def _source_forms(phrase, lang):
    entry = phrase[lang]
    return [v for v in (entry.get("roman"), entry.get("script")) if v]


def translate(text, source_lang, target_lang, data=None, top_n=3):
    """Return top-N candidates with confidence; UI confirms if low."""
    data = data or load_phrases()
    roman_input, _changed = transliterate(text)
    scored = []
    for phrase in data["phrases"]:
        score = max(similarity(roman_input, form)
                    for form in _source_forms(phrase, source_lang))
        scored.append((score, phrase))
    scored.sort(key=lambda item: -item[0])
    candidates = []
    for score, phrase in scored[:top_n]:
        candidates.append({
            "phrase_id": phrase["id"],
            "category": phrase["category"],
            "confidence": round(min(score, 100.0), 1),
            "source_text": phrase_text(phrase, source_lang),
            "source_roman": phrase[source_lang].get("roman", ""),
            "translation": phrase_text(phrase, target_lang),
            "translation_roman": phrase[target_lang].get("roman", ""),
            "translation_script": phrase[target_lang].get("script", ""),
        })
    best = candidates[0] if candidates else None
    return {
        "input": text, "source_lang": source_lang, "target_lang": target_lang,
        "candidates": candidates,
        "best": best,
        "needs_confirmation": bool(best and best["confidence"] < CONFIRM_THRESHOLD),
        "matcher": MATCHER,
        "method": "phrasebook fuzzy match (curated dataset, not live neural MT)",
    }


MT_MODEL_PATH = BASE / "model" / "translation_model.json"
_MT_ENGINE = None
_MT_LOAD_FAILED = False


def _load_mt_engine():
    """Lazy-load the phrase-based SMT engine; None if unavailable."""
    global _MT_ENGINE, _MT_LOAD_FAILED
    if _MT_ENGINE is not None or _MT_LOAD_FAILED:
        return _MT_ENGINE
    try:
        from mt import TranslationEngine
        _MT_ENGINE = TranslationEngine.load(MT_MODEL_PATH)
    except Exception:
        _MT_LOAD_FAILED = True
        _MT_ENGINE = None
    return _MT_ENGINE


def translate_sentence(text, source_lang, target_lang, data=None,
                       engine=None):
    """Sentence translation: curated phrasebook fast path when the
    phrasebook match is high-confidence (>=90), otherwise the real
    phrase-based SMT engine (mt.py, trained on the synthetic/draft
    parallel corpus).  Falls back to phrasebook-only, honestly
    labelled, if the MT model file is missing.

    Returns a dict compatible with translate()'s shape, plus
    method / alignment / unknown_words.
    """
    roman_input, script_changed = transliterate(text)
    phrasebook = translate(roman_input, source_lang, target_lang, data=data)
    pb_best = phrasebook["best"]
    if pb_best and pb_best["confidence"] >= 90:
        return {
            "input": text, "source_lang": source_lang,
            "target_lang": target_lang,
            "best": pb_best,
            "candidates": phrasebook["candidates"],
            "needs_confirmation": pb_best["confidence"] < CONFIRM_THRESHOLD,
            "matcher": MATCHER,
            "method": "phrasebook (curated, high-confidence match)",
            "alignment": [{"source": pb_best.get("source_roman", ""),
                           "target": pb_best.get("translation_roman", "")}],
            "unknown_words": [],
            "transliterated": roman_input if script_changed else "",
        }
    engine = engine if engine is not None else _load_mt_engine()
    if engine is None:
        return {
            "input": text, "source_lang": source_lang,
            "target_lang": target_lang,
            "best": pb_best,
            "candidates": phrasebook["candidates"],
            "needs_confirmation": phrasebook["needs_confirmation"],
            "matcher": MATCHER,
            "method": "phrasebook fuzzy match (curated dataset, not "
                      "live neural MT); MT model unavailable "
                      "(model/translation_model.json missing)",
            "alignment": ([{"source": pb_best.get("source_roman", ""),
                            "target": pb_best.get("translation_roman", "")}]
                          if pb_best else []),
            "unknown_words": [],
            "transliterated": roman_input if script_changed else "",
        }
    mt = engine.translate(roman_input, source_lang, target_lang)
    category = (pb_best["category"]
                if pb_best and pb_best["confidence"] >= 50 else "")
    best = {
        "translation": mt["translation_script"] or mt["translation"],
        "translation_roman": mt["translation"],
        "translation_script": mt["translation_script"],
        "confidence": mt["confidence"],
        "category": category,
        "source_text": text,
        "source_roman": normalize(roman_input),
    }
    candidates = [dict(best)]
    for alt in mt["alternatives"]:
        candidates.append({
            "translation": alt["translation"],
            "translation_roman": alt["translation"],
            "translation_script": "",
            "confidence": alt["confidence"],
            "category": category,
            "source_text": text,
            "source_roman": normalize(roman_input),
        })
    seen = {c["translation_roman"] for c in candidates}
    for cand in phrasebook["candidates"]:
        if cand["translation_roman"] not in seen:
            candidates.append(cand)
            seen.add(cand["translation_roman"])
    return {
        "input": text, "source_lang": source_lang,
        "target_lang": target_lang,
        "best": best,
        "candidates": candidates[:5],
        "needs_confirmation": mt["confidence"] < CONFIRM_THRESHOLD,
        "matcher": MATCHER,
        "method": mt["method"],
        "alignment": mt["alignment"],
        "unknown_words": mt["unknown_words"],
        "transliterated": roman_input if script_changed else "",
    }


URGENCY_RANK = {"normal": 0, "urgent": 1, "emergency": 2}


def keyword_urgency(text):
    lowered = f" {normalize(text)} "
    if any(w in lowered for w in EMERGENCY_WORDS):
        return "emergency"
    if any(w in lowered for w in URGENT_WORDS):
        return "urgent"
    return "normal"


def combine_urgency(ml_label, text, category_hint=None):
    """ML prediction + safety keywords; result is the MAXIMUM, never lower."""
    levels = [ml_label or "normal", keyword_urgency(text)]
    if category_hint:
        levels.append(category_hint)
    return max(levels, key=lambda level: URGENCY_RANK.get(level, 0))


def summary_slip(result, urgency, confirmed=True):
    best = result["best"] or {}
    slip = {
        "source_language": result["source_lang"],
        "target_language": result["target_lang"],
        "original_text": result["input"],
        "matched_source": best.get("source_text", ""),
        "translated_output": best.get("translation", ""),
        "translation_roman": best.get("translation_roman", ""),
        "category": best.get("category", ""),
        "confidence": best.get("confidence", 0),
        "urgency": urgency,
        "confirmed_by_user": confirmed,
        "method": result["method"],
        "privacy": "No personal data stored - processed locally/temporarily",
    }
    if "alignment" in result:
        slip["alignment"] = result["alignment"]
    if "unknown_words" in result:
        slip["unknown_words"] = result["unknown_words"]
    return slip
