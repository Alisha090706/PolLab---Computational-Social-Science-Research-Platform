# analyze_emotion.py
# Emotional consistency check — Enhanced agents only
#
# Verifies that emotion values (anger/trust/fear/confidence) evolved
# logically over the simulation:
#   - Agents who disagreed a lot with someone -> higher anger, lower trust
#   - Agents who agreed a lot with someone    -> higher trust, lower anger
#
# Usage (run from inside your polarization_sim folder):
#   python analyze_emotion.py

import sqlite3
import json
import os

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
ENHANCED_DB  = os.path.join(BASE_DIR, 'instance', 'polarization_enhanced.db')


def get_simulation_states(db_path):
    """Return all simulation run state_jsons from the database."""
    conn = sqlite3.connect(db_path)
    cur  = conn.cursor()
    cur.execute("SELECT id, condition, agent_mode, state_json FROM simulation_runs")
    rows = cur.fetchall()
    conn.close()
    return rows


def print_sep():
    print("-" * 55)


def main():
    print("=" * 55)
    print("  Emotional Consistency Check")
    print("  Enhanced Agents — Anger & Trust Evolution")
    print("=" * 55)

    if not os.path.exists(ENHANCED_DB):
        print(f"\nERROR: Enhanced database not found at:\n  {ENHANCED_DB}")
        return

    runs = get_simulation_states(ENHANCED_DB)
    print(f"\n  Found {len(runs)} simulation run(s) in enhanced DB\n")

    all_relationships = []  # collect across all runs for summary stats

    for run_id, condition, agent_mode, state_json in runs:
        if not state_json:
            continue
        state = json.loads(state_json)
        agents = state.get('agents', [])

        print_sep()
        print(f"  Run {run_id} | condition={condition} | mode={agent_mode}")
        print_sep()

        run_relationships = []

        for agent in agents:
            memory = agent.get('memory', {})
            if not memory:
                continue  # baseline agent, skip

            relationships = memory.get('relationships', {})
            if not relationships:
                continue

            username = agent.get('username', agent.get('id', '?'))

            for other_id, rel in relationships.items():
                agree    = rel.get('agree_count', 0)
                disagree = rel.get('disagree_count', 0)
                total    = agree + disagree
                if total == 0:
                    continue

                emotion  = rel.get('emotion', {})
                anger    = emotion.get('anger', None)
                trust    = emotion.get('trust', None)
                fear     = emotion.get('fear', None)
                conf     = emotion.get('confidence', None)
                other_u  = rel.get('other_username', other_id[:8])

                run_relationships.append({
                    'agent': username,
                    'other': other_u,
                    'agree': agree,
                    'disagree': disagree,
                    'total': total,
                    'anger': anger,
                    'trust': trust,
                    'fear': fear,
                    'confidence': conf,
                })

        if not run_relationships:
            print("  No relationship data found for this run.\n")
            continue

        # Sort by total interactions descending
        run_relationships.sort(key=lambda x: x['total'], reverse=True)

        print(f"\n  {'Agent':<18} {'vs':<18} {'Agree':>5} {'Disagree':>8}  "
              f"{'Anger':>6} {'Trust':>6} {'Fear':>6} {'Conf':>6}")
        print(f"  {'-'*18} {'-'*18} {'-'*5} {'-'*8}  {'-'*6} {'-'*6} {'-'*6} {'-'*6}")

        for r in run_relationships[:15]:  # show top 15 most active relationships
            anger_s = f"{r['anger']:.3f}" if r['anger'] is not None else "  N/A"
            trust_s = f"{r['trust']:.3f}" if r['trust'] is not None else "  N/A"
            fear_s  = f"{r['fear']:.3f}"  if r['fear']  is not None else "  N/A"
            conf_s  = f"{r['confidence']:.3f}" if r['confidence'] is not None else "  N/A"
            print(f"  {r['agent'][:18]:<18} {r['other'][:18]:<18} "
                  f"{r['agree']:>5} {r['disagree']:>8}  "
                  f"{anger_s:>6} {trust_s:>6} {fear_s:>6} {conf_s:>6}")

        all_relationships.extend(run_relationships)
        print()

    # ── Consistency check ─────────────────────────────────────────
    if not all_relationships:
        print("\n  No relationship data found in enhanced database.")
        print("  Make sure USE_EMOTION_MODULE=true was set when running the simulation.")
        return

    print_sep()
    print("\n  CONSISTENCY CHECK\n")
    print("  Rule 1: High-disagreement relationships -> anger > 0.3")
    print("  Rule 2: High-agreement relationships    -> trust > 0.5\n")

    # High disagreement: disagree > agree
    hostile = [r for r in all_relationships if r['disagree'] > r['agree'] and r['anger'] is not None]
    # High agreement: agree > disagree
    friendly = [r for r in all_relationships if r['agree'] > r['disagree'] and r['trust'] is not None]

    if hostile:
        avg_anger_hostile = sum(r['anger'] for r in hostile) / len(hostile)
        angry_count = sum(1 for r in hostile if r['anger'] > 0.3)
        print(f"  Hostile relationships ({len(hostile)} total):")
        print(f"    Average anger : {avg_anger_hostile:.3f}")
        print(f"    anger > 0.3   : {angry_count}/{len(hostile)} ({100*angry_count/len(hostile):.0f}%)")
        if avg_anger_hostile > 0.3:
            print(f"    ✓ Anger elevated in hostile relationships")
        else:
            print(f"    ✗ Anger not elevated — emotion updates may be too slow")
    else:
        print("  No hostile relationships found.")

    print()

    if friendly:
        avg_trust_friendly = sum(r['trust'] for r in friendly) / len(friendly)
        trusting_count = sum(1 for r in friendly if r['trust'] > 0.5)
        print(f"  Friendly relationships ({len(friendly)} total):")
        print(f"    Average trust : {avg_trust_friendly:.3f}")
        print(f"    trust > 0.5   : {trusting_count}/{len(friendly)} ({100*trusting_count/len(friendly):.0f}%)")
        if avg_trust_friendly > 0.5:
            print(f"    ✓ Trust elevated in friendly relationships")
        else:
            print(f"    ✗ Trust not elevated — may need more iterations")
    else:
        print("  No friendly relationships found.")

    print()
    print_sep()

    # ── Starting vs final emotion values ─────────────────────────
    print("\n  EMOTION BASELINES vs OBSERVED\n")
    print("  Initial values set in code:")
    print("    anger=0.200  trust=0.500  fear=0.150  confidence=0.500\n")

    if all_relationships:
        angers = [r['anger'] for r in all_relationships if r['anger'] is not None]
        trusts = [r['trust'] for r in all_relationships if r['trust'] is not None]
        fears  = [r['fear']  for r in all_relationships if r['fear']  is not None]
        confs  = [r['confidence'] for r in all_relationships if r['confidence'] is not None]

        print(f"  Final observed averages across all relationships:")
        print(f"    anger      : {sum(angers)/len(angers):.3f}  (started at 0.200)")
        print(f"    trust      : {sum(trusts)/len(trusts):.3f}  (started at 0.500)")
        print(f"    fear       : {sum(fears)/len(fears):.3f}  (started at 0.150)")
        print(f"    confidence : {sum(confs)/len(confs):.3f}  (started at 0.500)")

    print()
    print("=" * 55)
    print("  Done. Save these results for your Week 7 report.")
    print("=" * 55)


if __name__ == '__main__':
    main()
