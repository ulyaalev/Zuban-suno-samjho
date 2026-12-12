# Awaz Tarjuman — آواز ترجمان

Two-speaker voice interpreter for Venturethon ("AI for the Next
Billion"): Person A speaks Pashto / Punjabi, Person B answers in Urdu /
English, and each turn is translated, spoken aloud, and shown with its
confidence, word alignment, method, and urgency. Low confidence never
produces a silent guess — it produces "confirm your meaning" cards. No
personal data is collected or stored.

## ▶ Run FIRST on MSYS2 / any Python (zero pip installs)

```powershell
cd D:\ULYA-ZAINAB\venturethon-awaz-tarjuman\venturethon-awaz-tarjuman
python train_translator.py
python train_model.py
python app_stdlib.py
```

Then open **http://127.0.0.1:8766** in Chrome/Edge (the browser usually
opens itself). Stop with Ctrl+C.

- `train_translator.py` trains the SMT translation model →
  `model/translation_model.json` and prints held-out scores.
- `train_model.py` trains the urgency + context classifiers →
  `model/model.json` and prints held-out accuracy (a pre-trained
  classifier is also shipped, so the app runs before retraining).
- `app_stdlib.py` is the zero-install two-speaker UI (stdlib only, no
  CDN, no web fonts — works offline once the page is served locally).
- ⚠️ Do **not** run `app.py` on MSYS2 Python — that is the Streamlit
  version and needs pip installs (see below).

## Architecture

```
 Person A (Pashto/Punjabi)              Person B (Urdu/English)
        │  🎤 tap mic                          │  🎤 tap mic
        ▼                                      ▼
 ┌──────────────────────────────────────────────────────────────┐
 │ ASR: browser speech recognition (ps-AF / pa-IN / ur-PK /     │
 │ en-US, live interim transcript; may need internet)           │
 │   — or typed fallback, always labelled "typed"               │
 │   — Streamlit build: local faster-whisper (offline)          │
 └──────────────────────────┬───────────────────────────────────┘
                            ▼  transcript text
 ┌──────────────────────────────────────────────────────────────┐
 │ core.translate_sentence(text, source_lang, target_lang)     │
 │                                                              │
 │   ┌─────────────────────┐   miss / low confidence            │
 │   │ Phrasebook fast path│ ───────────────┐                   │
 │   │ (curated phrases.   │                ▼                   │
 │   │  json, fuzzy match) │   ┌─────────────────────────────┐  │
 │   └─────────┬───────────┘   │ SMT model (trained, mt.py)  │  │
 │             │ hit           │ IBM-1 EM word alignment     │  │
 │             │               │   → phrase table extraction │  │
 │             │               │   → beam decoder + LM       │  │
 │             │               │ (pivot via Urdu/English     │  │
 │             │               │  when no direct model)      │  │
 │             │               └──────────────┬──────────────┘  │
 │             └──────────────┬───────────────┘                 │
 │   best + candidates + confidence + alignment + unknown words │
 │   + method label + needs_confirmation flag                   │
 └──────────────────────────┬───────────────────────────────────┘
                            ▼
 ┌──────────────────────────────────────────────────────────────┐
 │ Urgency + context classifiers (TF-IDF + logistic regression, │
 │ trained on labelled data) + transparent safety keyword layer │
 │ that can only RAISE urgency, never lower it                  │
 └──────────────────────────┬───────────────────────────────────┘
                            ▼
   🔊 TTS (browser speechSynthesis; slower when urgent; missing
      regional voice is reported, never faked)
   💬 Chat bubble: original + translation (script + roman) +
      confidence meter + alignment chips + method label
   🤔 Confirm cards when confidence is low (tap to pick → spoken)
   🧾 Summary slip card (download .txt/JSON, print) for the counter
   🔒 Privacy badge: No personal data stored • Processed
      locally/temporarily
```

Endpoints (`app_stdlib.py`): `GET /` (UI) · `GET /api/model`
(classifier + MT metrics and trained flags) · `POST /api/translate`
`{text, source_lang, target_lang, input_mode}` → translation result +
ML prediction + combined urgency · `POST /api/slip` → summary slip.
Errors are graceful JSON (`400` bad input, `503` engine/model not
trained yet) — the API never invents a translation.

## How training works

**Translation model (`python train_translator.py` → `mt.py`).**
A statistical MT system trained from scratch (stdlib only) on the
parallel corpus built from the curated phrase data:

1. **IBM Model 1 EM alignment** learns word-to-word translation
   probabilities between each language pair by expectation–maximisation
   over the parallel sentences — no hand-written dictionary.
2. **Phrase table extraction** harvests consistent phrase pairs from
   the alignments, with phrase translation probabilities.
3. **Beam-search decoder + language model** scores candidate
   translations (phrase probabilities × target LM × length handling)
   and returns the best hypothesis plus alternatives, word alignment,
   unknown words, and a confidence score.
4. Directions without a direct model go through a **pivot**
   (e.g. Pashto → Urdu → English), and the UI labels the method on
   every turn: *phrasebook fast path*, *SMT model*, or *pivot*.
5. Held-out sentences (never seen in training) are scored per
   direction — exact match, token F1, BLEU — and saved into
   `model/translation_model.json` metrics, which the UI dashboard and
   `GET /api/model` display.

**Urgency/context classifiers (`python train_model.py` → `ml_model.py`).**
TF-IDF + multinomial logistic regression (gradient descent, from
scratch) trained on `data/training.csv` (1,360 labelled rows). A group
split keeps variants of one base phrase out of both train and test, so
the reported accuracy is on unseen base phrases. At runtime a
transparent keyword safety layer can only raise the ML urgency.

## Evaluation

**Classifiers — measured (shipped `model/model.json`):**

| Model | Held-out test accuracy | Training rows |
|---|---|---|
| Urgency (emergency/urgent/normal) | **79.2%** | 1,360 labelled rows (192 test) |
| Context (hospital/pharmacy/bank/…) | **70.3%** | 1,360 labelled rows (192 test) |

**Translation model — trained, pre-trained weights shipped.** Corpus:
6,400 parallel sentences (synthetic/draft). Held-out evaluation on 500
exact-unseen slot combinations (metrics measure recombination of known
vocabulary, not open-domain MT). Reproduce with `python train_translator.py`
(~30s). MT metrics are also read live from `model/translation_model.json`
by the UI Details section and `GET /api/model`.

| Direction | Exact match | Token F1 | BLEU |
|---|---|---|---|
| Pashto → Urdu | 60.0% | 90.6% | 79.4 |
| Urdu → Pashto | 48.2% | 90.5% | 77.6 |
| Punjabi → Urdu | 94.2% | 99.0% | 97.7 |
| Urdu → Punjabi | 89.6% | 98.6% | 96.8 |
| Pashto → English | via Urdu pivot | — | — |
| English → Pashto | via Urdu pivot | — | — |
| Punjabi → English | via Urdu pivot | — | — |
| English → Punjabi | via Urdu pivot | — | — |
| Urdu → English | 66.0% | 91.3% | 81.3 |
| English → Urdu | 38.2% | 86.8% | 70.8 |

Also reported in Details once trained: corpus rows, vocabulary
size, learned phrase counts. All evaluation data is synthetic (below).

## What is actually AI here (honest labels)

| Part | How it works | Label |
|---|---|---|
| Translation | Phrasebook fast path (fuzzy match, curated `phrases.json`, 72 phrases × 4 languages) → trained SMT model (IBM-1 EM + phrase table + beam decoder + LM), pivot when needed | Method labelled on every turn; SMT, **not** neural MT |
| Urgency + context | TF-IDF + logistic regression trained from scratch on `data/training.csv` | **ML model trained on data** (synthetic phrases) |
| Safety layer | Transparent emergency keywords; can only *raise* urgency | Rules, labelled |
| Speech in (stdlib app) | Browser `webkitSpeechRecognition` (ps-AF / pa-IN / ur-PK / en-US where supported), live interim transcript | Browser service, may need internet |
| Speech in (Streamlit app) | Local faster-whisper after one-time cache; temp audio deleted | Live local AI, offline |
| Speech out | Browser `speechSynthesis`, slower when urgent; missing regional voice is reported, never faked | Device voice / honest fallback |
| Typed input | Always labelled typed, never presented as recognition | Demo fallback |

## Features

- **Simple two-speaker screen**: Person A panel (Pashto/Punjabi) and
  Person B panel (Urdu/English), each with a big mic button, typed box
  and Tarjuma button. One clear result area: original → translation
  (script + roman, big), small confidence line, urgency banner only
  when urgent, and a big 🔊 Suno / Dobara suno replay button.
- **Translation is spoken back automatically.** TTS preloads voices and
  falls back target-language → Urdu → Hindi → English → default voice,
  reading the Roman translation with the fallback voice when no
  regional voice exists (labelled on screen, never silent, never
  faked). A "🔊 Awaz test karo" button verifies sound.
- **Script ASR input works**: browser recognition returns Urdu in
  Urdu script and Punjabi in Gurmukhi; `transliterate.py` converts
  script → Roman (corpus lexicon + Gurmukhi/Arabic letter fallback)
  before translation, so e.g. تم کیا کر رہے ہو and ਤੁਸੀਂ ਕੀ ਕਰ ਰਹੇ ਹੋ
  translate instead of copying through at 2% confidence.
- Low confidence → up to 3 simple "confirm your meaning" cards.
- Model stats, word alignment, method label and the downloadable
  summary slip live in a collapsed **Details** section at the bottom.
- 🔒 Zero-save privacy badge; nothing stored server-side; temporary
  audio deleted after transcription (Streamlit path).
- Calm light UI (off-white, deep teal + warm amber), fully
  self-contained (no CDN/fonts), responsive.

## Honest limitations

- **Synthetic corpus.** Phrase and training data are draft synthetic
  examples, not field-collected speech. Scores measure performance on
  held-out synthetic phrases, not real-world accuracy.
- **Draft translations need native-speaker verification** before any
  real deployment, especially medical/emergency wording and dialect
  variants (Pashto/Punjabi vary a lot by region).
- **SMT is not neural MT.** A phrase-based statistical model trained
  on a small corpus handles in-domain everyday sentences; it will
  struggle with long, novel, or idiomatic input, and says so via low
  confidence, unknown words, and confirm cards.
- **Browser ASR may need internet** (Chrome/Edge recognition is a
  cloud service) and Pashto/Punjabi support varies by browser/device.
  The Streamlit + faster-whisper path is the offline alternative.
- **Regional TTS voices are often missing** on low-cost devices
  (especially Pashto/Punjabi); the app shows the text and reports the
  missing voice instead of faking audio.
- Urgency detection is a support signal, not a medical triage tool.

## Full offline Streamlit path (needs python.org Python + pip)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_translator.py
python train_model.py
python scripts\cache_model.py base
$env:AWA_TARJUMAN_OFFLINE=1
streamlit run app.py
```

## Structure

```
app_stdlib.py            zero-install two-speaker UI + API (run this first)
app.py                   Streamlit + faster-whisper offline version
core.py                  translate_sentence(), urgency safety layer, slip
mt.py                    SMT engine: IBM-1 EM, phrase table, beam decoder
train_translator.py      trains MT model -> model/translation_model.json
ml_model.py              TF-IDF logistic regression (urgency + context)
train_model.py           trains classifiers, prints held-out accuracy
phrases.json             72 phrases × Pashto/Punjabi/Urdu/English, 8 categories
data/training.csv        1,360 labelled training rows (synthetic, labelled)
data/generate_dataset.py
model/model.json                 pre-trained classifier weights + metrics
model/translation_model.json     MT model + metrics (after training)
scripts/cache_model.py   one-time Whisper download
tests/                   unit tests
DEVPOST.md               station card + Devpost copy
```

Run tests: `python -m unittest discover -s tests -v`
