# network/recommender.py
# Recommendation system — equations 19-22 from paper

import numpy as np
from config import Config


class RecommendationSystem:
    """
    Two-mode recommendation system:
    1. Default (eq 21): popularity-based when user has no interaction history
    2. Collaborative (eq 22): popularity + ideological proximity + random
    """

    def __init__(self, social_network):
        self.network = social_network

    # ── Agent-to-agent recommendation (simulation) ────────────────

    def get_eligible_messages(self, agent, all_messages):
        """
        Equation 19: M_Ai = {m ∈ M : m not interacted by Ai AND author ≠ Ai}
        """
        return [
            m for m in all_messages
            if m['id'] not in agent.seen_messages
            and m['author_id'] != agent.id
        ]

    def recommend_for_agent(self, agent, all_messages, n=None):
        """
        Equation 20: R_Ai = topN messages ranked by eta(author)
        Pure influence-based for agent-to-agent simulation.
        """
        if n is None:
            n = Config.N_RECOMMENDATIONS
        eligible = self.get_eligible_messages(agent, all_messages)
        if not eligible:
            return []
        scored = []
        for msg in eligible:
            author = self.network.agent_map.get(msg['author_id'])
            if author:
                eta = self.network.get_influence_score(author)
                scored.append((eta, msg))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored[:n]]

    # ── Human participant recommendation ──────────────────────────

    def recommend_for_user(self, all_posts, seen_ids, bias,
                           has_interactions=False, user_opinion=None, n=20):
        """
        Dual recommendation system (Appendix B).
        has_interactions=False -> Equation 21 (popularity only)
        has_interactions=True  -> Equation 22 (collaborative)
        """
        eligible = [p for p in all_posts if p.id not in seen_ids]
        if not eligible:
            return []

        bias_cfg  = Config.BIAS_OPTIONS.get(bias, Config.BIAS_OPTIONS['neutral'])
        max_pop   = max((p.likes + 2*p.comments + 2*p.reposts for p in eligible), default=1)

        scored = []
        for post in eligible:
            sp = (post.likes + 2*post.comments + 2*post.reposts) / max(max_pop, 1)

            if not has_interactions:
                # Equation 21: Sp(m) = lm + 2cm + 2rm — pure popularity
                score = sp + np.random.uniform(0, 0.2)
            else:
                # Equation 22: Sc = wp*Sp/Smax + wi*(2-|ou-oa|)/2 + wr*epsilon
                wp = Config.REC_W_POPULARITY
                wi = Config.REC_W_IDEOLOGICAL
                wr = Config.REC_W_RANDOM

                # Ideological proximity
                if user_opinion is not None:
                    ideological = (2 - abs(user_opinion - post.author_opinion)) / 2
                else:
                    ideological = 0.5

                epsilon = np.random.uniform(0, 1)
                score   = wp * sp + wi * ideological + wr * epsilon

                # Apply recommendation bias weighting
                if post.author_stance == 'pro':
                    score *= (bias_cfg['pro'] * 2)
                elif post.author_stance == 'contra':
                    score *= (bias_cfg['contra'] * 2)

            scored.append((score, post))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[:n]]
