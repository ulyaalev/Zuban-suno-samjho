# Awaz Tarjuman — Station Card & Devpost Copy

## Station Card

**The Problem:** Pashto and Punjabi speakers are locked out of hospitals,
pharmacies, banks and offices that run in Urdu/English — especially with
low literacy, low-cost phones, and no reliable internet. Mainstream
translators assume typing, menus, and constant connectivity.

**How to Use It:** Two people, one screen. Person A (Pashto/Punjabi) taps
the big pulsing mic and speaks; Person B (Urdu/English) hears and sees
the translation, then taps their own mic to reply. If the model is
unsure, it shows "confirm your meaning" cards instead of guessing.
Urgent speech triggers a banner and slower playback, and every exchange
produces a summary slip to show at the counter.

**Known Weakness:** Our corpus is synthetic and the draft translations
still need native-speaker verification; the translation model is
statistical MT trained on a small corpus, not neural MT, so novel or
idiomatic sentences will get low confidence (and confirm cards) rather
than fluent output. Browser speech recognition may need internet and
Pashto/Punjabi support varies, and regional text-to-speech voices are
often missing on low-cost devices — the app labels every one of these
fallbacks honestly instead of faking audio or output.

## Devpost Description

**Who:** Regional mother-tongue speakers in Pakistan (Pashto, Punjabi —
extensible to Saraiki, Hindko, Balochi) with low literacy, low-cost
phones and unstable connectivity, plus the doctors, pharmacists and
clerks trying to serve them.

**Barrier:** Language first, compounded by connectivity, digital
literacy and affordability. The people who most need an interpreter are
the least able to type into one, pay for data, or navigate an app menu
in a language they don't read.

**Value:**
- *Estimated* (not yet field-tested): a routine clinic/counter exchange
  that today needs finding a bilingual bystander — often 10–30 minutes,
  sometimes impossible — becomes a 1–2 minute tap-and-speak flow, with a
  printed slip as a record.
- *Tested* in our prototype: urgency classifier **79.2%** and context
  classifier **70.3%** held-out accuracy on unseen synthetic base
  phrases (1,360 labelled rows, group split); 64 curated phrases across
  8 everyday categories in 4 languages; two-speaker UI with confirm
  cards, urgency banner, alignment chips and summary slip running
  zero-install on plain Python (`python app_stdlib.py`,
  http://127.0.0.1:8766). Held-out translation scores per direction
  (exact match / token F1 / BLEU) are produced by
  `python train_translator.py` and displayed live in the app's model
  Details section — we report the trained model's own numbers, not estimates.

**How it works:** Tap a mic → speech is transcribed (browser recognition
in the zero-install build, labelled as possibly needing internet; local
faster-whisper in the offline Streamlit build; typed input always
labelled typed) → `core.translate_sentence()` tries a curated
phrasebook fast path, then a statistical MT model we trained from
scratch — IBM Model 1 EM word alignment → phrase table extraction →
beam-search decoder with a language model, pivoting through Urdu/English
when no direct model exists — returning the translation (script +
roman), confidence, word alignment, unknown words, and an honest method
label → TF-IDF logistic-regression classifiers predict urgency and
context, with a transparent safety keyword layer that can only raise
urgency → low confidence shows confirm-your-meaning cards instead of a
guess → the translation is spoken aloud (slower when urgent; a missing
regional voice is reported, never faked), shown in a chat bubble, and
written to a downloadable/printable summary slip. No personal data is
stored; temporary audio is deleted after processing.

**Credits:** Built by ulya for Venturethon with AI assistance from Muse
for code and copy; phrase translations are draft examples pending
native-speaker verification. Open-source: faster-whisper (MIT),
Streamlit (Apache-2.0), rapidfuzz (MIT). The SMT engine, classifiers,
training and phrase data are built in this repo; training data is
synthetic and labelled as such.
