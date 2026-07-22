# analyze_selfbleu.py
# Self-BLEU diversity analysis — baseline vs enhanced
#
# Usage (run from inside your polarization_sim folder):
#   python analyze_selfbleu.py
#
# Requires: nltk
#   pip install nltk

import sqlite3
import os
import random
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
BASELINE_DB  = os.path.join(BASE_DIR, 'instance', 'polarization_baseline.db')
ENHANCED_DB  = os.path.join(BASE_DIR, 'instance', 'polarization_enhanced.db')

RANDOM_SEED  = 42  # fixed seed so results are reproducible


def get_posts(db_path):
    conn = sqlite3.connect(db_path)
    cur  = conn.cursor()
    cur.execute("SELECT content FROM bot_posts WHERE content IS NOT NULL AND content != ''")
    posts = [row[0] for row in cur.fetchall()]
    conn.close()
    return posts


def get_posts_by_condition(db_path):
    conn = sqlite3.connect(db_path)
    cur  = conn.cursor()
    cur.execute("""
        SELECT bp.content, sr.condition
        FROM bot_posts bp
        JOIN simulation_runs sr ON bp.simulation_run_id = sr.id
        WHERE bp.content IS NOT NULL AND bp.content != ''
    """)
    rows = cur.fetchall()
    conn.close()
    return rows


def compute_self_bleu(posts):
    """
    Self-BLEU: for each post, compute BLEU against all other posts.
    Higher = more repetitive. Lower = more diverse.
    """
    if len(posts) < 2:
        return None
    smoothing = SmoothingFunction().method1
    tokenized = [nltk.word_tokenize(p.lower()) for p in posts]
    scores = []
    for i, hypothesis in enumerate(tokenized):
        references = [tokenized[j] for j in range(len(tokenized)) if j != i]
        score = sentence_bleu(references, hypothesis, smoothing_function=smoothing)
        scores.append(score)
    return sum(scores) / len(scores)


def sample_posts(posts, n, seed=RANDOM_SEED):
    """Sample n posts from a list, with fixed seed for reproducibility."""
    random.seed(seed)
    if len(posts) <= n:
        return posts
    return random.sample(posts, n)


def print_sep():
    print("-" * 55)


def main():
    print("=" * 55)
    print("  Self-BLEU Diversity Analysis")
    print("  Baseline vs Enhanced Agents")
    print("=" * 55)

    for label, path in [("Baseline", BASELINE_DB), ("Enhanced", ENHANCED_DB)]:
        if not os.path.exists(path):
            print(f"\nERROR: {label} database not found at:\n  {path}")
            return

    baseline_posts = get_posts(BASELINE_DB)
    enhanced_posts = get_posts(ENHANCED_DB)

    print(f"\n  Raw post counts:")
    print(f"    Baseline : {len(baseline_posts)} posts")
    print(f"    Enhanced : {len(enhanced_posts)} posts")

    # Fair comparison: sample down to the smaller count
    n = min(len(baseline_posts), len(enhanced_posts))
    print(f"\n  Sampling {n} posts from each for fair comparison")
    print(f"  (random seed={RANDOM_SEED}, reproducible)")

    b_sample = sample_posts(baseline_posts, n)
    e_sample = sample_posts(enhanced_posts, n)

    print_sep()

    b_score = compute_self_bleu(b_sample)
    e_score = compute_self_bleu(e_sample)

    print(f"\n  OVERALL SELF-BLEU SCORES")
    print(f"  (lower = more diverse output)\n")
    print(f"  Baseline  : {b_score:.4f}")
    print(f"  Enhanced  : {e_score:.4f}")

    if b_score and e_score:
        diff = b_score - e_score
        pct  = abs(diff / b_score) * 100
        if e_score < b_score:
            print(f"\n  ✓ Enhanced agents are MORE diverse")
            print(f"    Improvement: {pct:.1f}% lower Self-BLEU")
        else:
            print(f"\n  ✗ Baseline agents are more diverse")
            print(f"    Difference: {pct:.1f}%")

    # ── Breakdown by condition ────────────────────────────────────
    print_sep()
    print(f"\n  BREAKDOWN BY CONDITION\n")

    baseline_rows = get_posts_by_condition(BASELINE_DB)
    enhanced_rows = get_posts_by_condition(ENHANCED_DB)

    for condition in ['polarized', 'moderate']:
        b_posts = [r[0] for r in baseline_rows if r[1] == condition]
        e_posts = [r[0] for r in enhanced_rows if r[1] == condition]

        n_cond = min(len(b_posts), len(e_posts))
        if n_cond < 2:
            print(f"  Condition: {condition.upper()} — not enough posts to compare")
            continue

        b_s = compute_self_bleu(sample_posts(b_posts, n_cond))
        e_s = compute_self_bleu(sample_posts(e_posts, n_cond))

        print(f"  Condition: {condition.upper()} (comparing {n_cond} posts each)")
        print(f"    Baseline  : {b_s:.4f}")
        print(f"    Enhanced  : {e_s:.4f}")
        if b_s and e_s:
            direction = "MORE diverse ✓" if e_s < b_s else "LESS diverse ✗"
            pct = abs((b_s - e_s) / b_s) * 100
            print(f"    Enhanced is {direction}  ({pct:.1f}% difference)")
        print()

    # ── Sample posts for manual inspection ───────────────────────
    print_sep()
    print(f"\n  SAMPLE POSTS (first 3 from each)\n")
    print("  -- BASELINE --")
    for i, p in enumerate(baseline_posts[:3], 1):
        print(f"  [{i}] {p[:140]}")
        print()
    print("  -- ENHANCED --")
    for i, p in enumerate(enhanced_posts[:3], 1):
        print(f"  [{i}] {p[:140]}")
        print()

    print("=" * 55)
    print("  Done. Save these results for your Week 7 report.")
    print("=" * 55)


if __name__ == '__main__':
    main()
