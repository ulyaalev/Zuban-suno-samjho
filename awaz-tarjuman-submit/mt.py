"""Phrase-based statistical MT from scratch — stdlib only.

Pipeline (classic SMT, Koehn-style, implemented here with dicts/Counters):
  1. IBM Model 1 EM word alignment, both directions, for the unordered
     pairs pashto-urdu, punjabi-urdu, english-urdu.
  2. Symmetrization: intersection + grow-diag-final.
  3. Consistent phrase extraction (max 4x4 words), phrase tables in
     both directions with conditional probabilities phi(t|s), phi(s|t)
     and approximate lexical weighting from the IBM-1 tables.  Pruned
     to the top options per source phrase.
  4. Target-language trigram LM (add-k smoothed, interpolated with
     bigram/unigram) per language.
  5. Beam decoder over a coverage bitmask with limited distortion
     (reordering window), unknown-word copy-through, n-best
     alternatives, a confidence estimate, and the word/phrase
     alignment of the chosen output as its explanation.

Other direction pairs (e.g. pashto->punjabi) pivot through Urdu and
are labelled as such.

HONESTY: the training corpus (data/parallel_corpus.csv) is synthetic
and draft — compositionally generated templates plus the curated
phrasebook.  Held-out metrics therefore measure recombination of
known vocabulary in unseen combinations, NOT open-domain translation
quality.  Native-speaker verification is needed before real use.

API contract (the UI depends on this):
    engine = TranslationEngine.load("model/translation_model.json")
    engine.metrics -> dict
    engine.translate(text, source_lang, target_lang) -> {
        "translation": str, "translation_script": str ('' if unavailable),
        "confidence": 0-100, "alignment": [{"source":..,"target":..}],
        "method": "phrase-based SMT (trained on parallel corpus)",
        "alternatives": [{"translation":..,"confidence":..}],
        "unknown_words": [...]}
    engine.save(path)
    train(corpus_path) -> TranslationEngine (metrics attached)
"""
import csv
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
LANGS = ("pashto", "punjabi", "urdu", "english")
ALIASES = {"ps": "pashto", "pa": "punjabi", "ur": "urdu", "en": "english",
           "pashto": "pashto", "punjabi": "punjabi", "urdu": "urdu",
           "english": "english"}
PAIRS = [("pashto", "urdu"), ("punjabi", "urdu"), ("english", "urdu")]
MAX_PHRASE = 4
TOP_OPTIONS = 5
DISTORTION_WINDOW = 4
# decoder feature weights
W_PHI, W_LEX, W_PHI_REV, W_LEX_REV, W_LM, W_WORD, W_DIST = (
    1.0, 0.5, 0.5, 0.25, 1.0, 0.12, 0.25)
NULL = "<null>"
BOS = "<s>"


def norm_lang(lang):
    return ALIASES[(lang or "").strip().lower()]


def tokenize(text):
    text = re.sub(r"[^\w\s]", " ", (text or "").lower(), flags=re.UNICODE)
    return text.split()


def load_corpus(path):
    with Path(path).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------ IBM Model 1
def train_ibm1(source_sents, target_sents, iterations=7):
    """EM for t(target_word | source_word), with a NULL source word.

    Returns (t, source_vocab, target_vocab) where t is a list of lists
    indexed [source_id][target_id]; source_id 0 is NULL.
    """
    src_vocab = {NULL: 0}
    tgt_vocab = {}
    for sent in source_sents:
        for w in sent:
            if w not in src_vocab:
                src_vocab[w] = len(src_vocab)
    for sent in target_sents:
        for w in sent:
            if w not in tgt_vocab:
                tgt_vocab[w] = len(tgt_vocab)
    ns, nt = len(src_vocab), len(tgt_vocab)
    pairs = [([0] + [src_vocab[w] for w in s],
              [tgt_vocab[w] for w in t])
             for s, t in zip(source_sents, target_sents)]
    # co-occurrence restriction keeps the table sparse in effect
    cooccur = [set() for _ in range(ns)]
    for s_ids, t_ids in pairs:
        for si in set(s_ids):
            cooccur[si].update(t_ids)
    t = [[0.0] * nt for _ in range(ns)]
    for si in range(ns):
        if cooccur[si]:
            p = 1.0 / len(cooccur[si])
            for tj in cooccur[si]:
                t[si][tj] = p
    for _ in range(iterations):
        counts = [[0.0] * nt for _ in range(ns)]
        totals = [0.0] * ns
        for s_ids, t_ids in pairs:
            s_counts = Counter(s_ids)
            for tj, t_mult in Counter(t_ids).items():
                denom = sum(m * t[si][tj] for si, m in s_counts.items())
                if denom <= 0:
                    continue
                scale = t_mult / denom
                for si, m in s_counts.items():
                    delta = m * t[si][tj] * scale
                    if delta:
                        counts[si][tj] += delta
                        totals[si] += delta
        for si in range(ns):
            if totals[si] > 0:
                row, crow, tot = t[si], counts[si], totals[si]
                for tj in cooccur[si]:
                    row[tj] = crow[tj] / tot
    return t, src_vocab, tgt_vocab


def viterbi_alignment(t, src_vocab, tgt_vocab, source, target):
    """Best source position for each target word; NULL => unaligned.
    Returns set of (source_index, target_index)."""
    points = set()
    s_ids = [src_vocab.get(w) for w in source]
    for j, tw in enumerate(target):
        tj = tgt_vocab.get(tw)
        if tj is None:
            continue
        best_i, best_p = -1, t[0][tj]  # NULL
        for i, si in enumerate(s_ids):
            if si is not None and t[si][tj] > best_p:
                best_i, best_p = i, t[si][tj]
        if best_i >= 0:
            points.add((best_i, j))
    return points


def symmetrize(points_ab, points_ba):
    """Grow-diag-final symmetrization of two directional alignments
    (both given as (a_index, b_index) point sets)."""
    union = points_ab | points_ba
    aligned = set(points_ab & points_ba)
    neighbours = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                  (0, 1), (1, -1), (1, 0), (1, 1)]
    changed = True
    while changed:
        changed = False
        a_used = {a for a, _ in aligned}
        b_used = {b for _, b in aligned}
        for a, b in list(aligned):
            for da, db in neighbours:
                point = (a + da, b + db)
                if (point in union and point not in aligned
                        and (point[0] not in a_used
                             or point[1] not in b_used)):
                    aligned.add(point)
                    a_used.add(point[0])
                    b_used.add(point[1])
                    changed = True
    a_used = {a for a, _ in aligned}
    b_used = {b for _, b in aligned}
    for a, b in union:  # final step
        if a not in a_used or b not in b_used:
            aligned.add((a, b))
            a_used.add(a)
            b_used.add(b)
    return aligned


# ------------------------------------------------------- phrase extraction
def extract_phrases(source, target, alignment):
    """All consistent phrase pairs (<=4x4) with >=1 alignment point.
    Yields (src_phrase, tgt_phrase, relative_alignment_points)."""
    n, m = len(source), len(target)
    tgt_of_src = defaultdict(list)
    src_of_tgt = defaultdict(list)
    for i, j in alignment:
        tgt_of_src[i].append(j)
        src_of_tgt[j].append(i)
    results = []
    for s_start in range(n):
        t_min, t_max = m, -1
        for s_end in range(s_start, min(n, s_start + MAX_PHRASE)):
            for j in tgt_of_src.get(s_end, []):
                t_min, t_max = min(t_min, j), max(t_max, j)
            if t_max < 0:
                continue
            if t_max - t_min + 1 > MAX_PHRASE:
                continue
            # consistency: no target word in span aligns outside span
            consistent = all(
                s_start <= i <= s_end
                for j in range(t_min, t_max + 1)
                for i in src_of_tgt.get(j, []))
            if not consistent:
                continue
            # expand target span over unaligned words at both edges
            lo = t_min
            while lo > 0 and not src_of_tgt.get(lo - 1):
                lo -= 1
            hi = t_max
            while hi < m - 1 and not src_of_tgt.get(hi + 1):
                hi += 1
            for t_start in range(lo, t_min + 1):
                for t_end in range(t_max, hi + 1):
                    if t_end - t_start + 1 > MAX_PHRASE:
                        continue
                    rel = frozenset(
                        (i - s_start, j - t_start)
                        for i, j in alignment
                        if s_start <= i <= s_end and t_start <= j <= t_end)
                    results.append((" ".join(source[s_start:s_end + 1]),
                                    " ".join(target[t_start:t_end + 1]),
                                    rel))
    return results


def _lex_weight(phrase_a, phrase_b, rel_points, t_b_given_a,
                vocab_a, vocab_b):
    """Approx lexical weighting lex(b|a): product over b words of the
    average t(b_word | aligned a_word); unaligned b words use NULL."""
    a_words, b_words = phrase_a.split(), phrase_b.split()
    aligned = defaultdict(list)
    for i, j in rel_points:
        aligned[j].append(i)
    prob = 1.0
    for j, bw in enumerate(b_words):
        bj = vocab_b.get(bw)
        if bj is None:
            prob *= 1e-4
            continue
        if aligned.get(j):
            vals = [t_b_given_a[vocab_a[a_words[i]]][bj]
                    for i in aligned[j] if a_words[i] in vocab_a]
            prob *= max(sum(vals) / max(len(vals), 1), 1e-6)
        else:
            prob *= max(t_b_given_a[0][bj], 1e-4)
    return prob


def build_phrase_tables(rows, lang_a, lang_b, iterations=7):
    """Train both IBM-1 directions, extract phrases, and return
    (table_a_to_b, table_b_to_a, stats).  Table entries:
    src_phrase -> [[tgt, log_phi_fwd, log_phi_rev, log_lex_fwd,
                    log_lex_rev], ...] pruned to TOP_OPTIONS."""
    sents_a = [tokenize(r[lang_a]) for r in rows]
    sents_b = [tokenize(r[lang_b]) for r in rows]
    t_b_given_a, vocab_a, vocab_b = train_ibm1(sents_a, sents_b, iterations)
    t_a_given_b, vocab_b2, vocab_a2 = train_ibm1(sents_b, sents_a, iterations)
    counts = Counter()          # (a_phrase, b_phrase) -> count
    representative = {}         # (a_phrase, b_phrase) -> rel alignment
    for sent_a, sent_b in zip(sents_a, sents_b):
        points_ab = viterbi_alignment(t_b_given_a, vocab_a, vocab_b,
                                      sent_a, sent_b)
        points_ba = {(i, j) for j, i in viterbi_alignment(
            t_a_given_b, vocab_b2, vocab_a2, sent_b, sent_a)}
        alignment = symmetrize(points_ab, points_ba)
        for a_phrase, b_phrase, rel in extract_phrases(
                sent_a, sent_b, alignment):
            counts[(a_phrase, b_phrase)] += 1
            representative.setdefault((a_phrase, b_phrase), rel)
    count_a, count_b = Counter(), Counter()
    for (a_phrase, b_phrase), c in counts.items():
        count_a[a_phrase] += c
        count_b[b_phrase] += c

    def scored_entries():
        for (a_phrase, b_phrase), c in counts.items():
            if c == 1 and len(a_phrase.split()) + len(b_phrase.split()) >= 6:
                continue  # prune long singletons: hurts generalisation
            rel = representative[(a_phrase, b_phrase)]
            rel_rev = frozenset((j, i) for i, j in rel)
            phi_b_given_a = c / count_a[a_phrase]
            phi_a_given_b = c / count_b[b_phrase]
            lex_b_given_a = _lex_weight(a_phrase, b_phrase, rel,
                                        t_b_given_a, vocab_a, vocab_b)
            lex_a_given_b = _lex_weight(b_phrase, a_phrase, rel_rev,
                                        t_a_given_b, vocab_b2, vocab_a2)
            yield (a_phrase, b_phrase, phi_b_given_a, phi_a_given_b,
                   lex_b_given_a, lex_a_given_b)

    entries = list(scored_entries())

    def make_table(src_idx):
        table = defaultdict(list)
        for a_phrase, b_phrase, phi_ba, phi_ab, lex_ba, lex_ab in entries:
            if src_idx == 0:   # a -> b
                table[a_phrase].append(
                    [b_phrase, round(math.log(max(phi_ba, 1e-9)), 4),
                     round(math.log(max(phi_ab, 1e-9)), 4),
                     round(math.log(max(lex_ba, 1e-9)), 4),
                     round(math.log(max(lex_ab, 1e-9)), 4)])
            else:              # b -> a
                table[b_phrase].append(
                    [a_phrase, round(math.log(max(phi_ab, 1e-9)), 4),
                     round(math.log(max(phi_ba, 1e-9)), 4),
                     round(math.log(max(lex_ab, 1e-9)), 4),
                     round(math.log(max(lex_ba, 1e-9)), 4)])
        pruned = {}
        for src, options in table.items():
            options.sort(key=lambda o: -(o[1] + 0.5 * o[3]))
            pruned[src] = options[:TOP_OPTIONS]
        return pruned

    table_ab, table_ba = make_table(0), make_table(1)
    stats = {"phrase_pairs": len(entries),
             f"{lang_a}_phrases": len(table_ab),
             f"{lang_b}_phrases": len(table_ba)}
    return table_ab, table_ba, stats


# ------------------------------------------------------------- language LM
class TrigramLM:
    """Add-k smoothed trigram LM, interpolated with bigram/unigram."""

    def __init__(self, unigram=None, bigram=None, trigram=None, k=0.1):
        self.unigram = Counter(unigram or {})
        self.bigram = Counter(bigram or {})
        self.trigram = Counter(trigram or {})
        self.k = k
        self.total = sum(self.unigram.values())
        self.vocab_size = max(len(self.unigram), 1)
        self._cache = {}

    @classmethod
    def train(cls, sentences):
        unigram, bigram, trigram = Counter(), Counter(), Counter()
        for sent in sentences:
            padded = [BOS, BOS] + sent
            unigram.update(sent)
            for i in range(2, len(padded)):
                bigram[padded[i - 1] + " " + padded[i]] += 1
                trigram[" ".join(padded[i - 2:i + 1])] += 1
        trigram = {g: c for g, c in trigram.items() if c >= 2}
        return cls(unigram, bigram, trigram)

    def logprob(self, word, prev2, prev1):
        key = (prev2, prev1, word)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        k = self.k
        p_uni = (self.unigram.get(word, 0) + k) / (
            self.total + k * self.vocab_size)
        ctx1 = self.unigram.get(prev1, 0) if prev1 != BOS else self.total
        p_bi = (self.bigram.get(prev1 + " " + word, 0)
                + k * p_uni * 10) / (ctx1 + k * 10)
        ctx2 = self.bigram.get(prev2 + " " + prev1, 0)
        if prev2 == BOS and prev1 == BOS:
            ctx2 = self.total
        p_tri = (self.trigram.get(f"{prev2} {prev1} {word}", 0)
                 + k * 10 * p_bi) / (ctx2 + k * 10)
        value = math.log(max(p_tri, 1e-9))
        self._cache[key] = value
        return value

    def to_dict(self):
        return {"unigram": dict(self.unigram),
                "bigram": dict(self.bigram),
                "trigram": dict(self.trigram)}

    @classmethod
    def from_dict(cls, data):
        return cls(data.get("unigram"), data.get("bigram"),
                   data.get("trigram"))


# ----------------------------------------------------------------- decoder
class _State:
    __slots__ = ("score", "mask", "output", "alignment", "unknown")

    def __init__(self, score, mask, output, alignment, unknown):
        self.score = score
        self.mask = mask
        self.output = output          # tuple of target words
        self.alignment = alignment    # tuple of (src_phrase, tgt_phrase)
        self.unknown = unknown        # tuple of unknown source words


def decode(tokens, phrase_table, lm, vocab, beam=60, n_best=5):
    """Beam search over coverage bitmask with limited distortion.
    Returns list of completed states, best first, distinct outputs."""
    n = len(tokens)
    if n == 0:
        return []
    full = (1 << n) - 1
    stacks = defaultdict(list)
    stacks[0].append(_State(0.0, 0, (), (), ()))
    completed = []
    for covered in range(n + 1):
        stack = stacks.get(covered, [])
        if not stack:
            continue
        # recombination: same coverage + same LM context -> keep best few
        by_key = defaultdict(list)
        for state in stack:
            by_key[(state.mask, state.output[-2:])].append(state)
        pruned = []
        for states in by_key.values():
            states.sort(key=lambda s: -s.score)
            pruned.extend(states[:3])
        pruned.sort(key=lambda s: -s.score)
        stack = pruned[:beam]
        if covered == n:
            completed = stack
            break
        for state in stack:
            first_open = next(i for i in range(n)
                              if not state.mask >> i & 1)
            last_start = min(n - 1, first_open + DISTORTION_WINDOW)
            for start in range(first_open, last_start + 1):
                if state.mask >> start & 1:
                    continue
                distortion = W_DIST * abs(start - first_open)
                for length in range(1, MAX_PHRASE + 1):
                    end = start + length
                    if end > n:
                        break
                    span_mask = ((1 << length) - 1) << start
                    if state.mask & span_mask:
                        break
                    src_phrase = " ".join(tokens[start:end])
                    options = phrase_table.get(src_phrase)
                    if options:
                        for tgt, log_phi, log_phi_rev, log_lex, \
                                log_lex_rev in options:
                            tgt_words = tgt.split()
                            score = state.score - distortion + (
                                W_PHI * log_phi + W_LEX * log_lex
                                + W_PHI_REV * log_phi_rev
                                + W_LEX_REV * log_lex_rev
                                + W_WORD * len(tgt_words))
                            prev = (BOS, BOS) + state.output
                            for offset, word in enumerate(tgt_words):
                                score += W_LM * lm.logprob(
                                    word, prev[-2 + offset] if offset < 2
                                    else tgt_words[offset - 2],
                                    prev[-1 + offset] if offset < 1
                                    else tgt_words[offset - 1])
                            stacks[covered + length].append(_State(
                                score, state.mask | span_mask,
                                state.output + tuple(tgt_words),
                                state.alignment + ((src_phrase, tgt),),
                                state.unknown))
                    elif length == 1:
                        # copy-through: unknown word, or known word with
                        # no usable phrase option (heavier penalty)
                        word = tokens[start]
                        penalty = 4.5 if word not in vocab else 6.5
                        prev = (BOS, BOS) + state.output
                        score = (state.score - distortion - penalty
                                 + W_LM * lm.logprob(word, prev[-2], prev[-1]))
                        stacks[covered + 1].append(_State(
                            score, state.mask | span_mask,
                            state.output + (word,),
                            state.alignment + ((word, word),),
                            state.unknown + (word,)))
    completed.sort(key=lambda s: -s.score)
    distinct, seen = [], set()
    for state in completed:
        if state.output not in seen:
            seen.add(state.output)
            distinct.append(state)
        if len(distinct) >= n_best:
            break
    return distinct


def _confidence(score, n_source, n_unknown):
    """Heuristic calibration of decoder score to 0-100."""
    avg = score / max(n_source, 1)
    conf = 100.0 / (1.0 + math.exp(-(avg + 3.4) * 1.6))
    conf -= 8.0 * (n_unknown / max(n_source, 1))
    return round(max(2.0, min(97.0, conf)), 1)


# ------------------------------------------------------------------ engine
class TranslationEngine:
    def __init__(self, phrase_tables=None, lms=None, script_maps=None,
                 vocab=None, metrics=None):
        self.phrase_tables = phrase_tables or {}   # "a>b" -> table
        self.lms = lms or {}                       # lang -> TrigramLM
        self.script_maps = script_maps or {}       # lang -> {roman: script}
        self.vocab = vocab or {}                   # lang -> set
        self.metrics = metrics or {}

    # -- persistence
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "format": "phrase-based SMT v1 (IBM Model 1 + grow-diag-final "
                      "+ phrase extraction + trigram LM); trained on "
                      "synthetic/draft parallel corpus",
            "phrase_tables": self.phrase_tables,
            "lms": {lang: lm.to_dict() for lang, lm in self.lms.items()},
            "script_maps": self.script_maps,
            "vocab": {lang: sorted(words)
                      for lang, words in self.vocab.items()},
            "metrics": self.metrics,
        }
        path.write_text(json.dumps(data, ensure_ascii=False),
                        encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            phrase_tables=data["phrase_tables"],
            lms={lang: TrigramLM.from_dict(d)
                 for lang, d in data["lms"].items()},
            script_maps=data.get("script_maps", {}),
            vocab={lang: set(words)
                   for lang, words in data.get("vocab", {}).items()},
            metrics=data.get("metrics", {}))

    # -- translation
    def _script(self, translation, lang):
        if lang == "english":
            return translation
        mapping = self.script_maps.get(lang, {})
        words = translation.split()
        if words and all(w in mapping for w in words):
            return " ".join(mapping[w] for w in words)
        return ""

    def _translate_direct(self, tokens, source, target, n_best=5):
        table = self.phrase_tables.get(f"{source}>{target}")
        if table is None:
            return None
        states = decode(tokens, table, self.lms[target],
                        self.vocab.get(source, set()), n_best=n_best)
        if not states:
            return None
        best = states[0]
        conf = _confidence(best.score, len(tokens), len(best.unknown))
        alternatives = []
        for state in states[1:]:
            alt_conf = conf * math.exp(
                min(state.score - best.score, 0.0)
                / max(2.0, len(tokens)))
            alternatives.append({
                "translation": " ".join(state.output),
                "confidence": round(max(1.0, alt_conf), 1)})
        return {
            "translation": " ".join(best.output),
            "translation_script": self._script(
                " ".join(best.output), target),
            "confidence": conf,
            "alignment": [{"source": s, "target": t}
                          for s, t in best.alignment],
            "method": "phrase-based SMT (trained on parallel corpus)",
            "alternatives": alternatives,
            "unknown_words": list(best.unknown),
        }

    def translate(self, text, source_lang, target_lang):
        source, target = norm_lang(source_lang), norm_lang(target_lang)
        tokens = tokenize(text)
        if not tokens:
            return {"translation": "", "translation_script": "",
                    "confidence": 0.0, "alignment": [],
                    "method": "phrase-based SMT (trained on parallel corpus)",
                    "alternatives": [], "unknown_words": []}
        if source == target:
            return {"translation": " ".join(tokens),
                    "translation_script": self._script(
                        " ".join(tokens), target),
                    "confidence": 100.0,
                    "alignment": [{"source": w, "target": w}
                                  for w in tokens],
                    "method": "same language (no translation)",
                    "alternatives": [], "unknown_words": []}
        if f"{source}>{target}" in self.phrase_tables:
            result = self._translate_direct(tokens, source, target)
            if result is not None:
                return result
        # pivot through Urdu
        leg1 = self._translate_direct(tokens, source, "urdu")
        if leg1 is None:
            leg1 = {"translation": " ".join(tokens), "confidence": 5.0,
                    "alignment": [{"source": w, "target": w}
                                  for w in tokens],
                    "unknown_words": list(tokens), "alternatives": []}
        leg2 = self._translate_direct(tokenize(leg1["translation"]),
                                      "urdu", target)
        if leg2 is None:
            leg2 = {"translation": leg1["translation"], "confidence": 5.0,
                    "alignment": [], "unknown_words": [],
                    "alternatives": []}
        # compose alignment through the Urdu intermediate words
        # (token-level: each Urdu token maps to its leg-2 target chunk)
        ur_token_to_target = {}
        for pair in leg2["alignment"]:
            for word in pair["source"].split():
                ur_token_to_target.setdefault(word, pair["target"])
        alignment = []
        for pair in leg1["alignment"]:
            chunks = []
            for word in pair["target"].split():
                chunk = ur_token_to_target.get(word, word)
                if chunk not in chunks:
                    chunks.append(chunk)
            chunks.sort(key=lambda c: leg2["translation"].find(c))
            alignment.append({"source": pair["source"],
                              "target": " ".join(chunks)})
        return {
            "translation": leg2["translation"],
            "translation_script": leg2["translation_script"],
            "confidence": round(
                leg1["confidence"] * leg2["confidence"] / 100.0, 1),
            "alignment": alignment,
            "method": "phrase-based SMT (trained on parallel corpus; "
                      "pivot through Urdu)",
            "alternatives": leg2["alternatives"],
            "unknown_words": sorted(set(leg1["unknown_words"])
                                    | set(leg2["unknown_words"])),
        }


# ---------------------------------------------------------------- training
def build_engine(rows, iterations=7):
    phrase_tables, stats = {}, {}
    for lang_a, lang_b in PAIRS:
        table_ab, table_ba, pair_stats = build_phrase_tables(
            rows, lang_a, lang_b, iterations)
        phrase_tables[f"{lang_a}>{lang_b}"] = table_ab
        phrase_tables[f"{lang_b}>{lang_a}"] = table_ba
        stats[f"{lang_a}-{lang_b}"] = pair_stats
    lms = {lang: TrigramLM.train([tokenize(r[lang]) for r in rows])
           for lang in LANGS}
    vocab = {lang: {w for r in rows for w in tokenize(r[lang])}
             for lang in LANGS}
    script_maps = {}
    for lang in LANGS:
        if lang == "english":
            script_maps[lang] = {}
            continue
        counters = defaultdict(Counter)
        for row in rows:
            roman = tokenize(row[lang])
            script = (row.get(lang + "_script") or "").split()
            if len(roman) == len(script):
                for r_word, s_word in zip(roman, script):
                    if any(ord(ch) > 127 for ch in s_word):
                        counters[r_word][s_word] += 1
        script_maps[lang] = {w: c.most_common(1)[0][0]
                             for w, c in counters.items()}
    engine = TranslationEngine(phrase_tables, lms, script_maps, vocab)
    return engine, stats


def _bleu(hypotheses, references, max_n):
    """Corpus BLEU-n with brevity penalty and +1 smoothing for n>1."""
    clipped = [0] * (max_n + 1)
    totals = [0] * (max_n + 1)
    hyp_len = ref_len = 0
    for hyp, ref in zip(hypotheses, references):
        hyp_len += len(hyp)
        ref_len += len(ref)
        for n in range(1, max_n + 1):
            hyp_grams = Counter(tuple(hyp[i:i + n])
                                for i in range(len(hyp) - n + 1))
            ref_grams = Counter(tuple(ref[i:i + n])
                                for i in range(len(ref) - n + 1))
            totals[n] += sum(hyp_grams.values())
            clipped[n] += sum(min(c, ref_grams[g])
                              for g, c in hyp_grams.items())
    if hyp_len == 0:
        return 0.0
    log_sum = 0.0
    for n in range(1, max_n + 1):
        if totals[n] == 0:
            precision = 0.0
        elif n == 1:
            precision = clipped[n] / totals[n]
        else:
            precision = (clipped[n] + 1) / (totals[n] + 1)
        if precision <= 0:
            return 0.0
        log_sum += math.log(precision) / max_n
    brevity = 1.0 if hyp_len >= ref_len else math.exp(
        1 - ref_len / max(hyp_len, 1))
    return 100.0 * brevity * math.exp(log_sum)


def evaluate(engine, test_rows, directions):
    metrics = {}
    for source, target in directions:
        hypotheses, references, exact, f1_sum = [], [], 0, 0.0
        for row in test_rows:
            result = engine.translate(row[source], source, target)
            hyp = tokenize(result["translation"])
            ref = tokenize(row[target])
            hypotheses.append(hyp)
            references.append(ref)
            exact += hyp == ref
            overlap = sum((Counter(hyp) & Counter(ref)).values())
            precision = overlap / max(len(hyp), 1)
            recall = overlap / max(len(ref), 1)
            f1_sum += (2 * precision * recall / (precision + recall)
                       if precision + recall else 0.0)
        n = max(len(test_rows), 1)
        metrics[f"{source}->{target}"] = {
            "exact_match_pct": round(100.0 * exact / n, 1),
            "token_f1_pct": round(100.0 * f1_sum / n, 1),
            "bleu2": round(_bleu(hypotheses, references, 2), 1),
            "bleu4": round(_bleu(hypotheses, references, 4), 1),
        }
    return metrics


def train(corpus_path, iterations=7, test_size=500, seed=123):
    """Held-out evaluation, then retrain on the full corpus.

    Test sentences are exact-unseen slot combinations: no test row (in
    any language) appears in the training split.  The shipped engine
    is retrained on all rows but keeps the honest held-out metrics.
    """
    started = time.time()
    rows = load_corpus(corpus_path)
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    test_idx = set(indices[:test_size])
    test_rows = [rows[i] for i in indices[:test_size]]
    train_rows = [rows[i] for i in indices[test_size:]]
    # guarantee exact-unseen: drop any train row sharing a sentence
    test_sentences = {row[lang] for row in test_rows for lang in LANGS}
    train_rows = [r for r in train_rows
                  if not any(r[lang] in test_sentences for lang in LANGS)]
    eval_engine, _ = build_engine(train_rows, iterations)
    directions = [("pashto", "urdu"), ("urdu", "pashto"),
                  ("punjabi", "urdu"), ("urdu", "punjabi"),
                  ("urdu", "english"), ("english", "urdu")]
    held_out = evaluate(eval_engine, test_rows, directions)
    engine, stats = build_engine(rows, iterations)
    engine.metrics = {
        "corpus_rows": len(rows),
        "train_rows_heldout_eval": len(train_rows),
        "test_rows_heldout_eval": len(test_rows),
        "vocab_sizes": {lang: len(engine.vocab[lang]) for lang in LANGS},
        "phrase_counts": {
            direction: {"source_phrases": len(table),
                        "options": sum(len(v) for v in table.values())}
            for direction, table in sorted(engine.phrase_tables.items())},
        "pair_stats": stats,
        "held_out": held_out,
        "ibm1_iterations": iterations,
        "train_seconds": round(time.time() - started, 1),
        "data_note": "Synthetic/draft compositional corpus "
                     "(data/parallel_corpus.csv) + curated phrasebook; "
                     "held-out sentences are exact-unseen slot "
                     "combinations. Metrics measure recombination of "
                     "known vocabulary, not open-domain MT quality. "
                     "Native-speaker verification needed.",
    }
    return engine
