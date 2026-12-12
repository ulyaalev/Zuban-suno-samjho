"""Script -> Roman transliteration for ASR output.

Browser speech recognition returns Punjabi in Gurmukhi script and
Urdu/Pashto in Arabic script, while the translation model is trained
on Roman text.  Without this layer script input copies through at ~2%
confidence.  Strategy, in order:
  1. word lexicon built from the parallel corpus script columns and
     phrases.json (script word -> most frequent Roman word), plus a
     hand-written frequent-word table;
  2. Gurmukhi letter-level transliteration (deterministic);
  3. Arabic-script letter-level fallback (consonant skeleton — Urdu
     script omits short vowels, so this is approximate and labelled).
Stdlib only.  Draft lexicon: native-speaker verification needed.
"""
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent

# Frequent words ASR actually returns (hand-checked overrides).
MANUAL = {
    # Urdu / Punjabi (Shahmukhi)
    "تم": "tum", "کیا": "kya", "کر": "kar", "رہے": "rahe", "رہا": "raha",
    "رہی": "rahi", "ہو": "ho", "آپ": "aap", "کیسے": "kaise", "ہیں": "hain",
    "ہے": "hai", "مجھے": "mujhe", "چاہیے": "chahiye", "ڈاکٹر": "doctor",
    "میرا": "mera", "میرے": "mere", "نام": "naam", "کہاں": "kahan",
    "جا": "ja", "نہیں": "nahi", "ہاں": "haan", "شکریہ": "shukriya",
    "مدد": "madad", "درد": "dard", "بخار": "bukhar", "دوا": "dawa",
    "دوائی": "dawa", "کتنے": "kitne", "کتنا": "kitna", "میں": "mein",
    "مینوں": "mainu", "تسی": "tusi", "تواڈا": "tuada", "کی": "ki",
    "کتھے": "kithe", "وچ": "vich", "چاہیدا": "chahida", "اے": "hai",
    "سینے": "seene", "چھاتی": "chhati", "سانس": "saans", "جلدی": "jaldi",
    "ٹھیک": "theek", "تمہارا": "tumhara", "رہتے": "rehte", "کھانا": "khana",
    "چائے": "chai", "پانی": "pani", "گھر": "ghar", "بازار": "bazaar",
    "ہسپتال": "hospital", "بینک": "bank", "اسٹیشن": "station",
    "دفتر": "daftar", "اسکول": "school", "پیسے": "paise", "روپے": "rupay",
    "کب": "kab", "کیوں": "kyun", "کون": "kon", "یہ": "ye", "وہ": "woh",
    "ہم": "hum", "اور": "aur", "بہت": "bohat", "اب": "ab", "کل": "kal",
    "آج": "aaj", "اچھا": "acha", "براہ": "barah", "مہربانی": "meharbani",
    # Pashto
    "زه": "za", "ته": "ta", "څه": "sa", "کوې": "kave", "ماته": "mata",
    "ډاکټر": "doctor", "پکار": "pakar", "دی": "de", "ده": "da",
    "څنګه": "sanga", "یې": "ye", "مننه": "manana", "مرسته": "madad",
    "روغتون": "aspatal", "درد": "dard", "تبه": "taba", "چېرته": "cherta",
    "ځې": "ze", "اوسېږې": "osege", "ښه": "kha", "یم": "yam",
    # Gurmukhi frequent words
    "ਤੁਸੀਂ": "tusi", "ਕੀ": "ki", "ਕਰ": "kar", "ਰਹੇ": "rahe", "ਹੋ": "ho",
    "ਮੈਨੂੰ": "mainu", "ਡਾਕਟਰ": "doctor", "ਚਾਹੀਦਾ": "chahida", "ਹੈ": "hai",
    "ਮੇਰੇ": "mere", "ਸੀਨੇ": "seene", "ਦਰਦ": "dard", "ਇਹ": "eh",
    "ਦਵਾਈ": "dawai", "ਕਿੰਨੇ": "kinne", "ਦੀ": "di", "ਵਿੱਚ": "vich",
    "ਕਿੱਥੇ": "kithe", "ਜਾ": "ja", "ਨਾਮ": "naam", "ਘਰ": "ghar",
    "ਬਾਜ਼ਾਰ": "bazaar", "ਹਸਪਤਾਲ": "hospital", "ਪਾਣੀ": "pani",
    "ਸ਼ੁਕਰੀਆ": "shukriya", "ਮਦਦ": "madad", "ਜਲਦੀ": "jaldi",
}

# Gurmukhi letter tables
_G_CONS = {
    "ਕ": "k", "ਖ": "kh", "ਗ": "g", "ਘ": "gh", "ਙ": "ng", "ਚ": "ch",
    "ਛ": "chh", "ਜ": "j", "ਝ": "jh", "ਞ": "ny", "ਟ": "t", "ਠ": "th",
    "ਡ": "d", "ਢ": "dh", "ਣ": "n", "ਤ": "t", "ਥ": "th", "ਦ": "d",
    "ਧ": "dh", "ਨ": "n", "ਪ": "p", "ਫ": "ph", "ਬ": "b", "ਭ": "bh",
    "ਮ": "m", "ਯ": "y", "ਰ": "r", "ਲ": "l", "ਵ": "v", "ੜ": "r",
    "ਸ": "s", "ਹ": "h", "ਸ਼": "sh", "ਖ਼": "kh", "ਗ਼": "g", "ਜ਼": "z",
    "ਫ਼": "f", "ਲ਼": "l",
}
_G_VOWEL = {"ਅ": "a", "ਆ": "aa", "ਇ": "i", "ਈ": "ee", "ਉ": "u", "ਊ": "oo",
            "ਏ": "e", "ਐ": "ai", "ਓ": "o", "ਔ": "au"}
_G_SIGN = {"ਾ": "aa", "ਿ": "i", "ੀ": "ee", "ੁ": "u", "ੂ": "oo",
           "ੇ": "e", "ੈ": "ai", "ੋ": "o", "ੌ": "au"}
_G_NUKTA = {"ਸ": "ਸ਼", "ਖ": "ਖ਼", "ਗ": "ਗ਼", "ਜ": "ਜ਼", "ਫ": "ਫ਼", "ਲ": "ਲ਼"}

# Arabic-script letter fallback (approximate: short vowels unwritten)
_A_LETTER = {
    "ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s",
    "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z",
    "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s",
    "ض": "z", "ط": "t", "ظ": "z", "ع": "", "غ": "gh", "ف": "f", "ق": "q",
    "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o",
    "ہ": "h", "ھ": "h", "ء": "", "ی": "i", "ے": "e", "ئ": "i",
    "ښ": "kh", "ګ": "g", "ډ": "d", "ړ": "r", "ږ": "g", "ټ": "t",
    "څ": "ts", "ځ": "dz", "ې": "e", "ۍ": "ai", "ؤ": "o", "ە": "a",
}

_LEXICON = None


def _build_lexicon():
    counts = defaultdict(Counter)

    def add(script_text, roman_text):
        s_words = _clean(script_text).split()
        r_words = (roman_text or "").split()
        if len(s_words) == len(r_words) and s_words:
            for s_word, r_word in zip(s_words, r_words):
                if any(ord(c) > 127 for c in s_word):
                    counts[s_word][r_word] += 1

    corpus = BASE / "data" / "parallel_corpus.csv"
    if corpus.exists():
        with corpus.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                for lang in ("pashto", "punjabi", "urdu"):
                    add(row.get(lang + "_script", ""), row.get(lang, ""))
    phrases = BASE / "phrases.json"
    if phrases.exists():
        try:
            data = json.loads(phrases.read_text(encoding="utf-8"))
            for phrase in data.get("phrases", []):
                for lang in ("pashto", "punjabi", "urdu"):
                    entry = phrase.get(lang, {})
                    add(entry.get("script", ""), entry.get("roman", ""))
        except Exception:
            pass
    lexicon = {word: counter.most_common(1)[0][0]
               for word, counter in counts.items()}
    lexicon.update(MANUAL)  # hand-checked wins
    return lexicon


def lexicon():
    global _LEXICON
    if _LEXICON is None:
        _LEXICON = _build_lexicon()
    return _LEXICON


def _clean(text):
    """Drop punctuation/symbols but KEEP combining vowel signs
    (Gurmukhi/Arabic marks are not \\w, so a \\w regex shreds words)."""
    text = unicodedata.normalize("NFC", text or "")
    return "".join(" " if unicodedata.category(c)[0] in "PS" else c
                   for c in text)


def has_script(text):
    return any(0x0600 <= ord(c) <= 0x06FF or 0x0A00 <= ord(c) <= 0x0A7F
               for c in (text or ""))


def _gurmukhi_word(word):
    out, i, chars = [], 0, list(word)
    while i < len(chars):
        ch = chars[i]
        if ch in _G_VOWEL:
            out.append(_G_VOWEL[ch]); i += 1
        elif ch in _G_CONS or (ch in _G_NUKTA and i + 1 < len(chars)
                               and chars[i + 1] == "਼"):
            if i + 1 < len(chars) and chars[i + 1] == "਼" and ch in _G_NUKTA:
                base = _G_CONS[_G_NUKTA[ch]]; i += 2
            else:
                base = _G_CONS[ch]; i += 1
            if i < len(chars) and chars[i] == "੍":      # virama: no vowel
                out.append(base); i += 1
            elif i < len(chars) and chars[i] in _G_SIGN:
                out.append(base + _G_SIGN[chars[i]]); i += 1
            elif i < len(chars) and chars[i] in ("ੰ", "ਂ"):
                out.append(base + "an"); i += 1
            elif i == len(chars):
                out.append(base)                        # final: drop 'a'
            else:
                out.append(base + "a")
        elif ch in ("ੰ", "ਂ"):
            out.append("n"); i += 1
        elif ch == "ੱ":                                # addak: geminate
            i += 1
            if i < len(chars) and chars[i] in _G_CONS:
                out.append(_G_CONS[chars[i]])
        elif ch in ("੍ਰ", "੍ਵ", "੍ਯ"):
            out.append({"੍ਰ": "r", "੍ਵ": "v", "੍ਯ": "y"}[ch]); i += 1
        else:
            i += 1
    result = "".join(out)
    return result.replace("aa", "a") if len(result) > 3 else result


def _arabic_word(word):
    word = re.sub(r"[ً-ٰٟ]", "", word)
    return "".join(_A_LETTER.get(c, "") for c in word)


def transliterate(text):
    """Script (Urdu/Pashto/Shahmukhi/Gurmukhi) -> Roman.  Roman text
    passes through unchanged.  Returns (roman_text, changed_bool)."""
    if not has_script(text):
        return text, False
    lex = lexicon()
    cleaned = _clean(text)
    out = []
    for word in cleaned.split():
        if not has_script(word):
            out.append(word.lower())
        elif word in lex:
            out.append(lex[word])
        elif any(0x0A00 <= ord(c) <= 0x0A7F for c in word):
            out.append(_gurmukhi_word(word))
        else:
            out.append(_arabic_word(word) or word)
    return " ".join(w for w in out if w), True
