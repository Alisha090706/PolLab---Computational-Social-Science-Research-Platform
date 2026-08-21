# analyze_rq1_fidelity.py
# RQ1 — Fidelity: how similar is PolLab's synthetic content to real content?
#
# Implements every metric in Table 6 of the paper (Lexical / Distributional /
# Semantic / Stylistic-Affective), and can run in two modes:
#
#   real-vs-synthetic   compares real seed content against bot-generated content,
#                        using the CSV exported from the researcher dashboard
#                        (Export Bot Content -> CSV), which has columns:
#                        content, label, source, content_type, stance, opinion,
#                        condition, bias, timestamp   (source is 'real_seed' or 'synthetic')
#
#   baseline-vs-enhanced compares synthetic content generated with the enhanced
#                        agent modules OFF vs ON, reading directly from two
#                        SQLite databases (instance/polarization_baseline.db and
#                        instance/polarization_enhanced.db), the same pair
#                        analyze_selfbleu.py already uses.
#
# Usage:
#   python analyze_rq1_fidelity.py --mode real-vs-synthetic --csv bot_content_export.csv
#   python analyze_rq1_fidelity.py --mode baseline-vs-enhanced
#
# Requires:
#   pip install nltk scikit-learn scipy textstat vaderSentiment
#
# All heavy NLP steps (embeddings, LM, POS tagging) use lightweight, fully
# local methods (TF-IDF + SVD, an n-gram LM trained on the real corpus, NLTK's
# built-in POS tagger, VADER sentiment) specifically so this script has no
# dependency on downloading large pretrained models — it should run on a
# fresh laptop with no GPU and no model-hub access.

import argparse
import csv
import math
import os
import random
import sqlite3
import sys
from collections import Counter

import nltk
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, chisquare
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    import textstat
except ImportError:
    textstat = None

RANDOM_SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── one-time NLTK setup ──────────────────────────────────────────────
for pkg in ["punkt", "punkt_tab", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.lm import Laplace
from nltk.lm.preprocessing import padded_everygram_pipeline


# ════════════════════════════════════════════════════════════════════
#  Data loading
# ════════════════════════════════════════════════════════════════════

def load_real_vs_synthetic(csv_path):
    """Read the researcher-dashboard bot-content export and split by source."""
    real, synthetic = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get("content") or "").strip()
            if not text:
                continue
            if row.get("source") == "real_seed":
                real.append(text)
            elif row.get("source") == "synthetic":
                synthetic.append(text)
    return real, synthetic


def load_baseline_vs_enhanced(baseline_db, enhanced_db):
    """Read bot-generated post content straight out of the two simulation DBs.
    (Only relevant if your setup uses separate per-run database files — most
    current PolLab installs use one shared instance/pollab.db, in which case
    use --mode baseline-vs-enhanced-csv instead, see load_two_csvs below.)"""
    def get_posts(db_path):
        if not os.path.exists(db_path):
            print(f"ERROR: database not found at {db_path}")
            sys.exit(1)
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT content FROM bot_posts WHERE content IS NOT NULL AND content != ''")
        posts = [row[0] for row in cur.fetchall()]
        conn.close()
        return posts

    return get_posts(baseline_db), get_posts(enhanced_db)


def load_two_csvs(csv_a, csv_b, synthetic_only=True):
    """Read two separate bot-content CSV exports (e.g. one per study in the
    researcher dashboard, exported with Export Bot Content -> CSV) and return
    their post content as two lists. Use this when baseline and enhanced runs
    are two different studies inside the same shared instance/pollab.db —
    the normal case for current PolLab installs."""
    def get_content(path):
        posts = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = (row.get("content") or "").strip()
                if not text:
                    continue
                if synthetic_only and row.get("source") not in (None, "", "synthetic"):
                    continue
                posts.append(text)
        return posts

    return get_content(csv_a), get_content(csv_b)


def sample_matched(a, b, seed=RANDOM_SEED):
    """Down-sample both corpora to the same size for a fair comparison."""
    random.seed(seed)
    n = min(len(a), len(b))
    a_s = a if len(a) <= n else random.sample(a, n)
    b_s = b if len(b) <= n else random.sample(b, n)
    return a_s, b_s, n


# ════════════════════════════════════════════════════════════════════
#  Lexical metrics
# ════════════════════════════════════════════════════════════════════

def self_bleu(posts, max_n=200, seed=RANDOM_SEED):
    """Average BLEU of each post against every other post in the same corpus.
    Lower = more diverse. Capped at max_n posts since it's O(n^2)."""
    if len(posts) < 2:
        return None
    random.seed(seed)
    sample = posts if len(posts) <= max_n else random.sample(posts, max_n)
    smoothing = SmoothingFunction().method1
    tokenized = [word_tokenize(p.lower()) for p in sample]
    scores = []
    for i, hyp in enumerate(tokenized):
        refs = [tokenized[j] for j in range(len(tokenized)) if j != i]
        scores.append(sentence_bleu(refs, hyp, smoothing_function=smoothing))
    return sum(scores) / len(scores)


def distinct_n(posts, n=2):
    """Fraction of unique n-grams out of all n-grams generated (diversity)."""
    all_ngrams = []
    for p in posts:
        toks = word_tokenize(p.lower())
        all_ngrams.extend(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    if not all_ngrams:
        return None
    return len(set(all_ngrams)) / len(all_ngrams)


def type_token_ratio(posts):
    """Vocabulary richness: unique words / total words across the whole corpus."""
    all_tokens = []
    for p in posts:
        all_tokens.extend(word_tokenize(p.lower()))
    if not all_tokens:
        return None
    return len(set(all_tokens)) / len(all_tokens)


# ════════════════════════════════════════════════════════════════════
#  Distributional metrics
# ════════════════════════════════════════════════════════════════════

def length_distribution_ks(posts_a, posts_b):
    """Kolmogorov–Smirnov test on token-count-per-post distributions."""
    lens_a = [len(word_tokenize(p)) for p in posts_a]
    lens_b = [len(word_tokenize(p)) for p in posts_b]
    stat, pvalue = ks_2samp(lens_a, lens_b)
    return {"mean_a": np.mean(lens_a), "mean_b": np.mean(lens_b), "ks_stat": stat, "p_value": pvalue}


def ngram_freq_js_divergence(posts_a, posts_b, n=1):
    """Jensen-Shannon divergence between the two corpora's n-gram frequency distributions."""
    def ngram_counts(posts):
        c = Counter()
        for p in posts:
            toks = word_tokenize(p.lower())
            c.update(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
        return c

    ca, cb = ngram_counts(posts_a), ngram_counts(posts_b)
    vocab = sorted(set(ca) | set(cb))
    if not vocab:
        return None
    va = np.array([ca.get(g, 0) for g in vocab], dtype=float)
    vb = np.array([cb.get(g, 0) for g in vocab], dtype=float)
    va = va / va.sum() if va.sum() else va
    vb = vb / vb.sum() if vb.sum() else vb
    return float(jensenshannon(va, vb, base=2))  # 0 = identical, 1 = maximally different


def pos_tag_distribution_js_divergence(posts_a, posts_b, sample_cap=300, seed=RANDOM_SEED):
    """JS divergence between POS-tag frequency distributions (captures syntactic style)."""
    random.seed(seed)
    sa = posts_a if len(posts_a) <= sample_cap else random.sample(posts_a, sample_cap)
    sb = posts_b if len(posts_b) <= sample_cap else random.sample(posts_b, sample_cap)

    def pos_counts(posts):
        c = Counter()
        for p in posts:
            tags = [t for _, t in pos_tag(word_tokenize(p))]
            c.update(tags)
        return c

    ca, cb = pos_counts(sa), pos_counts(sb)
    vocab = sorted(set(ca) | set(cb))
    if not vocab:
        return None
    va = np.array([ca.get(t, 0) for t in vocab], dtype=float)
    vb = np.array([cb.get(t, 0) for t in vocab], dtype=float)
    va = va / va.sum() if va.sum() else va
    vb = vb / vb.sum() if vb.sum() else vb
    return float(jensenshannon(va, vb, base=2))


# ════════════════════════════════════════════════════════════════════
#  Semantic metrics  (TF-IDF + SVD used as a lightweight, fully local
#  stand-in for sentence embeddings — no model download required; swap
#  in sentence-transformers embeddings here if you have internet access
#  and want a stronger semantic signal)
# ════════════════════════════════════════════════════════════════════

def _tfidf_svd_embeddings(posts_a, posts_b, n_components=50):
    vec = TfidfVectorizer(max_features=5000, stop_words="english")
    X = vec.fit_transform(posts_a + posts_b)
    n_components = min(n_components, len(posts_a) + len(posts_b) - 1, X.shape[1] - 1)
    n_components = max(n_components, 1)
    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_SEED)
    emb = svd.fit_transform(X)
    return emb[:len(posts_a)], emb[len(posts_a):]


def semantic_closeness(posts_a, posts_b):
    """Cosine similarity between the two corpora's mean embedding vectors."""
    emb_a, emb_b = _tfidf_svd_embeddings(posts_a, posts_b)
    centroid_a = emb_a.mean(axis=0, keepdims=True)
    centroid_b = emb_b.mean(axis=0, keepdims=True)
    return float(cosine_similarity(centroid_a, centroid_b)[0][0])


def frechet_distance(posts_a, posts_b):
    """Fréchet-style distance between the two corpora's embedding distributions
    (same idea as FID: compare (mean, covariance) of each distribution)."""
    emb_a, emb_b = _tfidf_svd_embeddings(posts_a, posts_b)
    mu_a, mu_b = emb_a.mean(axis=0), emb_b.mean(axis=0)
    cov_a = np.cov(emb_a, rowvar=False)
    cov_b = np.cov(emb_b, rowvar=False)

    diff = mu_a - mu_b
    # matrix square root of the covariance product, via eigendecomposition
    # (avoids the scipy.linalg.sqrtm complex-number edge cases on near-singular cov)
    cov_prod = cov_a @ cov_b
    eigvals, eigvecs = np.linalg.eig(cov_prod)
    eigvals = np.clip(eigvals.real, 0, None)
    sqrt_cov_prod_trace = np.sum(np.sqrt(eigvals))

    fid = diff @ diff + np.trace(cov_a) + np.trace(cov_b) - 2 * sqrt_cov_prod_trace
    return float(max(fid, 0))


def fluency_perplexity(train_corpus, test_corpus, n=3):
    """Train an n-gram LM on a held-out split of train_corpus, then report
    perplexity of held-out train-corpus text vs. test-corpus text under that
    same LM. Perplexity close to the train-corpus's own held-out perplexity
    means the test corpus reads about as fluently/predictably as the
    reference corpus under this LM; much higher means it doesn't."""
    random.seed(RANDOM_SEED)
    shuffled = train_corpus[:]
    random.shuffle(shuffled)
    split = max(1, int(len(shuffled) * 0.8))
    train_split, holdout_split = shuffled[:split], shuffled[split:]
    if len(train_split) < 5 or len(holdout_split) < 1:
        return None

    train_tok = [word_tokenize(p.lower()) for p in train_split]
    train_data, vocab = padded_everygram_pipeline(n, train_tok)
    lm = Laplace(n)
    lm.fit(train_data, vocab)

    def perplexity_of(posts):
        toks = [word_tokenize(p.lower()) for p in posts]
        test_data, _ = padded_everygram_pipeline(n, toks)
        ppls = []
        for sent_ngrams in test_data:
            sent_ngrams = list(sent_ngrams)
            if sent_ngrams:
                try:
                    ppls.append(lm.perplexity(sent_ngrams))
                except (ValueError, ZeroDivisionError):
                    continue
        finite = [p for p in ppls if math.isfinite(p)]
        return float(np.mean(finite)) if finite else None

    return {
        "reference_holdout_ppl": perplexity_of(holdout_split),
        "test_ppl": perplexity_of(test_corpus),
    }


# ════════════════════════════════════════════════════════════════════
#  Stylistic / affective metrics
# ════════════════════════════════════════════════════════════════════

def sentiment_profile_chisquare(posts_a, posts_b):
    """Bin each post into positive/neutral/negative via VADER, then chi-square
    test whether the two corpora's sentiment-label distributions differ."""
    analyzer = SentimentIntensityAnalyzer()

    def bin_sentiment(posts):
        counts = Counter({"positive": 0, "neutral": 0, "negative": 0})
        for p in posts:
            score = analyzer.polarity_scores(p)["compound"]
            if score >= 0.05:
                counts["positive"] += 1
            elif score <= -0.05:
                counts["negative"] += 1
            else:
                counts["neutral"] += 1
        return counts

    ca, cb = bin_sentiment(posts_a), bin_sentiment(posts_b)
    labels = ["positive", "neutral", "negative"]
    obs_a = np.array([ca[l] for l in labels], dtype=float)
    obs_b = np.array([cb[l] for l in labels], dtype=float)
    # rescale b to the same total as a so chisquare's expected-frequency check is valid
    if obs_b.sum() == 0 or obs_a.sum() == 0:
        return {"counts_a": dict(ca), "counts_b": dict(cb), "chi2": None, "p_value": None}
    obs_b_scaled = obs_b * (obs_a.sum() / obs_b.sum())
    chi2, pvalue = chisquare(f_obs=obs_b_scaled, f_exp=np.where(obs_a == 0, 1e-6, obs_a))
    return {"counts_a": dict(ca), "counts_b": dict(cb), "chi2": float(chi2), "p_value": float(pvalue)}


def readability_comparison(posts_a, posts_b):
    """Flesch Reading Ease (higher = easier to read), compared via mean + KS test."""
    if textstat is None:
        return None
    scores_a = [textstat.flesch_reading_ease(p) for p in posts_a if p.strip()]
    scores_b = [textstat.flesch_reading_ease(p) for p in posts_b if p.strip()]
    if not scores_a or not scores_b:
        return None
    stat, pvalue = ks_2samp(scores_a, scores_b)
    return {"mean_a": float(np.mean(scores_a)), "mean_b": float(np.mean(scores_b)),
            "ks_stat": float(stat), "p_value": float(pvalue)}


# ════════════════════════════════════════════════════════════════════
#  Orchestration / reporting
# ════════════════════════════════════════════════════════════════════

def run_all_metrics(corpus_a, corpus_b, label_a, label_b):
    a, b, n = sample_matched(corpus_a, corpus_b)
    print(f"\n  Comparing {label_a} (n={len(corpus_a)}) vs {label_b} (n={len(corpus_b)})")
    print(f"  Matched sample size for fair comparison: {n}\n")

    results = {}

    print("  -- Lexical --")
    results["self_bleu_a"] = self_bleu(a)
    results["self_bleu_b"] = self_bleu(b)
    print(f"    Self-BLEU            {label_a}: {results['self_bleu_a']:.4f}   {label_b}: {results['self_bleu_b']:.4f}   (lower = more diverse)")
    results["distinct_2_a"] = distinct_n(a, 2)
    results["distinct_2_b"] = distinct_n(b, 2)
    print(f"    Distinct-2            {label_a}: {results['distinct_2_a']:.4f}   {label_b}: {results['distinct_2_b']:.4f}   (higher = more diverse)")
    results["ttr_a"] = type_token_ratio(a)
    results["ttr_b"] = type_token_ratio(b)
    print(f"    Type-token ratio      {label_a}: {results['ttr_a']:.4f}   {label_b}: {results['ttr_b']:.4f}")

    print("\n  -- Distributional --")
    len_res = length_distribution_ks(a, b)
    results["length_ks"] = len_res
    print(f"    Post length (tokens)  {label_a} mean: {len_res['mean_a']:.1f}   {label_b} mean: {len_res['mean_b']:.1f}   "
          f"KS={len_res['ks_stat']:.4f} (p={len_res['p_value']:.4f})")
    ng1 = ngram_freq_js_divergence(a, b, n=1)
    results["unigram_js_div"] = ng1
    print(f"    Unigram JS divergence {ng1:.4f}   (0 = identical distributions, 1 = maximally different)")
    pos_js = pos_tag_distribution_js_divergence(a, b)
    results["pos_js_div"] = pos_js
    print(f"    POS-tag JS divergence {pos_js:.4f}")

    print("\n  -- Semantic --")
    sem = semantic_closeness(a, b)
    results["semantic_cosine"] = sem
    print(f"    Topical closeness (cosine sim. of corpus centroids): {sem:.4f}   (1 = identical topic space)")
    fid = frechet_distance(a, b)
    results["frechet_distance"] = fid
    print(f"    Fréchet-style embedding distance: {fid:.4f}   (0 = identical distributions, lower is closer)")
    ppl = fluency_perplexity(corpus_a, corpus_b)
    results["fluency_perplexity"] = ppl
    if ppl:
        print(f"    Fluency: {label_a} held-out perplexity {ppl['reference_holdout_ppl']:.2f} vs. "
              f"{label_b} perplexity {ppl['test_ppl']:.2f}   (closer = more similarly fluent)")
    else:
        print(f"    Fluency: not enough {label_a} data for a held-out split, skipped")

    print("\n  -- Stylistic / Affective --")
    sent = sentiment_profile_chisquare(a, b)
    results["sentiment"] = sent
    print(f"    Sentiment label counts   {label_a}: {sent['counts_a']}   {label_b}: {sent['counts_b']}")
    if sent["chi2"] is not None:
        print(f"    Chi-square test: chi2={sent['chi2']:.4f}, p={sent['p_value']:.4f}   "
              f"(p < 0.05 = sentiment profiles differ significantly)")
    read = readability_comparison(a, b)
    results["readability"] = read
    if read:
        print(f"    Flesch Reading Ease     {label_a}: {read['mean_a']:.1f}   {label_b}: {read['mean_b']:.1f}   "
              f"KS={read['ks_stat']:.4f} (p={read['p_value']:.4f})")
    else:
        print("    Readability: textstat not installed or empty corpus, skipped")

    return results


def write_results_csv(results, label_a, label_b, out_path):
    rows = [
        ("Self-BLEU", results["self_bleu_a"], results["self_bleu_b"], ""),
        ("Distinct-2", results["distinct_2_a"], results["distinct_2_b"], ""),
        ("Type-token ratio", results["ttr_a"], results["ttr_b"], ""),
        ("Mean post length (tokens)", results["length_ks"]["mean_a"], results["length_ks"]["mean_b"],
         f"KS={results['length_ks']['ks_stat']:.4f}, p={results['length_ks']['p_value']:.4f}"),
        ("Unigram JS divergence", "", "", results["unigram_js_div"]),
        ("POS-tag JS divergence", "", "", results["pos_js_div"]),
        ("Semantic closeness (cosine)", "", "", results["semantic_cosine"]),
        ("Fréchet-style distance", "", "", results["frechet_distance"]),
    ]
    if results.get("fluency_perplexity"):
        rows.append(("Fluency (perplexity)", results["fluency_perplexity"]["reference_holdout_ppl"],
                      results["fluency_perplexity"]["test_ppl"], ""))
    if results.get("sentiment", {}).get("chi2") is not None:
        rows.append(("Sentiment chi-square", "", "", f"chi2={results['sentiment']['chi2']:.4f}, "
                                                       f"p={results['sentiment']['p_value']:.4f}"))
    if results.get("readability"):
        rows.append(("Flesch Reading Ease", results["readability"]["mean_a"], results["readability"]["mean_b"],
                      f"KS={results['readability']['ks_stat']:.4f}, p={results['readability']['p_value']:.4f}"))

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", label_a, label_b, "Similarity / test statistic"])
        writer.writerows(rows)
    print(f"\n  Results written to {out_path} — paste straight into Table 6 of the paper.")


def main():
    parser = argparse.ArgumentParser(description="RQ1 fidelity evaluation for PolLab synthetic content.")
    parser.add_argument("--mode", choices=["real-vs-synthetic", "baseline-vs-enhanced", "baseline-vs-enhanced-csv"],
                         required=True)
    parser.add_argument("--csv", help="Path to the bot-content CSV export (required for real-vs-synthetic)")
    parser.add_argument("--baseline-csv", help="Baseline study's bot-content CSV export (for baseline-vs-enhanced-csv)")
    parser.add_argument("--enhanced-csv", help="Enhanced study's bot-content CSV export (for baseline-vs-enhanced-csv)")
    parser.add_argument("--baseline-db", default=os.path.join(BASE_DIR, "instance", "polarization_baseline.db"))
    parser.add_argument("--enhanced-db", default=os.path.join(BASE_DIR, "instance", "polarization_enhanced.db"))
    parser.add_argument("--out", default="rq1_results.csv", help="Where to write the results CSV")
    args = parser.parse_args()

    print("=" * 60)
    print("  RQ1 — Fidelity Evaluation")
    print("=" * 60)

    if args.mode == "real-vs-synthetic":
        if not args.csv:
            print("ERROR: --csv is required for --mode real-vs-synthetic")
            print("  (export it from the researcher dashboard: study detail page -> Export Bot Content -> CSV)")
            sys.exit(1)
        real, synthetic = load_real_vs_synthetic(args.csv)
        if len(real) < 2 or len(synthetic) < 2:
            print(f"ERROR: need at least 2 posts of each type, got real={len(real)}, synthetic={len(synthetic)}")
            sys.exit(1)
        results = run_all_metrics(real, synthetic, "Real", "Synthetic")
        write_results_csv(results, "Real", "Synthetic", args.out)

    elif args.mode == "baseline-vs-enhanced-csv":
        if not args.baseline_csv or not args.enhanced_csv:
            print("ERROR: --baseline-csv and --enhanced-csv are both required for --mode baseline-vs-enhanced-csv")
            print("  Export each study separately from the researcher dashboard (Export Bot Content -> CSV):")
            print("    one export for your baseline-config Online Polarization study,")
            print("    one export for your enhanced-config Online Polarization study.")
            sys.exit(1)
        baseline, enhanced = load_two_csvs(args.baseline_csv, args.enhanced_csv)
        if len(baseline) < 2 or len(enhanced) < 2:
            print(f"ERROR: need at least 2 posts of each type, got baseline={len(baseline)}, enhanced={len(enhanced)}")
            sys.exit(1)
        results = run_all_metrics(baseline, enhanced, "Baseline", "Enhanced")
        write_results_csv(results, "Baseline", "Enhanced", args.out)

    else:  # baseline-vs-enhanced (separate .db files)
        baseline, enhanced = load_baseline_vs_enhanced(args.baseline_db, args.enhanced_db)
        if len(baseline) < 2 or len(enhanced) < 2:
            print(f"ERROR: need at least 2 posts of each type, got baseline={len(baseline)}, enhanced={len(enhanced)}")
            sys.exit(1)
        results = run_all_metrics(baseline, enhanced, "Baseline", "Enhanced")
        write_results_csv(results, "Baseline", "Enhanced", args.out)

    print("\n" + "=" * 60)
    print("  Done.")
    print("=" * 60)


if __name__ == "__main__":
    main()