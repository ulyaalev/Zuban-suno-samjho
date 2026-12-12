"""Train the phrase-based SMT engine -> model/translation_model.json.

Generates data/parallel_corpus.csv if missing, trains IBM Model 1
alignment + phrase tables + trigram LMs (see mt.py), prints honest
held-out metrics and NOVEL example translations (sentences checked
against the corpus), and saves the shipped model (retrained on the
full corpus, keeping held-out metrics).

HONESTY: corpus is synthetic/draft; native-speaker verification
needed.  Stdlib only — runs on MSYS2 Python, zero pip installs.

    python train_translator.py
"""
import csv
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from mt import train  # noqa: E402

CORPUS = BASE / "data" / "parallel_corpus.csv"
MODEL = BASE / "model" / "translation_model.json"

# Novel combinations: known vocabulary, sentences verified below to be
# absent from the corpus (both directions shown).
EXAMPLES = [
    ("mata pa aspatal ke kambal pakar de", "pashto", "urdu"),
    ("mujhe bazaar mein bandage chahiye", "urdu", "pashto"),
    ("mainu daftar vich kambal chahida hai", "punjabi", "urdu"),
    ("mujhe daftar mein tauliya chahiye", "urdu", "punjabi"),
    ("zama khor ta pa khetta ke dard de", "pashto", "urdu"),
    ("mere bhai ko bazaar mein madad chahiye jaldi", "urdu", "english"),
    ("my sister needs a towel at the hospital", "english", "urdu"),
    ("mata sabaa pinza kilo mana pakar di", "pashto", "english"),
]


def main():
    if not CORPUS.exists():
        print("corpus missing; generating ...")
        subprocess.run([sys.executable,
                        str(BASE / "data" / "generate_parallel.py")],
                       check=True)
    started = time.time()
    engine = train(CORPUS)
    engine.save(MODEL)
    elapsed = time.time() - started
    metrics = engine.metrics
    print(f"corpus rows: {metrics['corpus_rows']} "
          f"(held-out eval: train {metrics['train_rows_heldout_eval']} / "
          f"test {metrics['test_rows_heldout_eval']} exact-unseen)")
    print("vocab sizes:", metrics["vocab_sizes"])
    print("phrase counts (source phrases / options):")
    for direction, counts in metrics["phrase_counts"].items():
        print(f"  {direction}: {counts['source_phrases']} / "
              f"{counts['options']}")
    print("held-out metrics (exact-unseen slot combinations):")
    print(f"  {'direction':<20} {'exact%':>7} {'tokenF1%':>9} "
          f"{'BLEU2':>6} {'BLEU4':>6}")
    for direction, scores in metrics["held_out"].items():
        print(f"  {direction:<20} {scores['exact_match_pct']:>7} "
              f"{scores['token_f1_pct']:>9} {scores['bleu2']:>6} "
              f"{scores['bleu4']:>6}")
    print(f"note: {metrics['data_note']}")
    with CORPUS.open(encoding="utf-8") as fh:
        corpus_sentences = {row[lang] for row in csv.DictReader(fh)
                            for lang in ("pashto", "punjabi", "urdu",
                                         "english")}
    print("\nnovel example translations (input not in corpus):")
    for text, source, target in EXAMPLES:
        novel = text not in corpus_sentences
        result = engine.translate(text, source, target)
        print(f"  [{source}->{target}] {text!r} (novel={novel})")
        print(f"      -> {result['translation']!r} "
              f"script={result['translation_script']!r} "
              f"conf={result['confidence']} "
              f"unknown={result['unknown_words']}")
        print(f"      alignment: {result['alignment']}")
        if result["alternatives"]:
            print(f"      alternatives: {result['alternatives'][:2]}")
    size_mb = MODEL.stat().st_size / (1024 * 1024)
    print(f"\nmodel saved -> {MODEL} ({size_mb:.2f} MB), "
          f"train+eval+save {elapsed:.1f}s")


if __name__ == "__main__":
    main()
