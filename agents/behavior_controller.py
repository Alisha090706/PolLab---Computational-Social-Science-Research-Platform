# agents/behavior_controller.py
# Behavior Controller — Layer 4 of the enhanced agent architecture
#
# This is the architectural centerpiece of the research proposal: instead
# of independently rolling a probability for each interaction type (like,
# comment, repost) the way the baseline paper does, the controller computes
# a single score for EVERY possible action — including IGNORE — using
# personality, memory, and emotion together, then picks the single highest
# scoring action.
#
# Original architecture (baseline, still used when this module is off):
#   for each interaction_type in [like, comment, repost]:
#       roll independently against reaction_probability(...)
#   -> can result in 0, 1, 2, or 3 simultaneous actions on one post
#
# Enhanced architecture (this file):
#   score every action -> {like, comment, repost, ignore}
#   pick the single highest scoring action
#   -> exactly one action per post, more realistic, matches how a real
#      person actually behaves (you don't simultaneously like+comment+
#      repost the same tweet in one motion — you pick one primary reaction)
#
# This is an OPTIONAL alternate path. Baseline agents (personality_profile
# and memory_store both None) NEVER call this module — engine.py routes
# them through the original per-type probability loop, completely untouched.
# Only agents with at least one enhanced layer active get routed through
# the BehaviorController, and only when config.USE_BEHAVIOR_CONTROLLER=True.

import numpy as np
from agents.agent import opinion_strength, rho


class BehaviorController:
    """
    Scores all possible actions for an agent reacting to a message,
    then selects the single highest-scoring one.

    Inputs combined into the score:
      - Opinion alignment (rho_sim / rho_opp) — same math as equation 7
      - Personality modifiers (agreeableness, openness) — same as Layer 1
      - Emotional state toward the specific author — same as Layer 3
      - A fixed IGNORE baseline score, so doing nothing is always a real
        possibility, not just "whatever doesn't get rolled"
    """

    # Base appeal of each action before any modifiers — roughly mirrors
    # the paper's pb values (likes easiest, comments/reposts more effortful)
    BASE_ACTION_SCORES = {
        'like':    0.55,
        'comment': 0.25,
        'repost':  0.20,
        'ignore':  0.35,   # doing nothing is always a live option
    }

    def __init__(self, agent):
        self.agent = agent

    def score_actions(self, message, pi_val):
        """
        Returns a dict {action_name: score} for all 4 possible actions
        on this message. Higher score = more likely to be chosen.

        ENHANCED LAYER 3b (cognitive bias module): if agent.bias_profile
        is set, an importance_weight is computed FIRST (confirmation +
        negativity + in-group bias combined) and applied as a multiplier
        on top of the personality/emotion-adjusted scores for like/comment/
        repost. This matches the proposal's architecture — bias modifies
        content importance BEFORE the behavior controller's action scoring,
        conceptually upstream of personality/emotion even though it's
        applied as a final multiplier here for implementation simplicity.
        High importance weight also makes 'ignore' less likely (you don't
        scroll past content that strongly grabbed your attention, even if
        you ultimately don't engage with it the same way).
        """
        oi = self.agent.opinion
        psi = opinion_strength(oi)

        # Cross-ideology factor varies by action — comments/reposts allow
        # more cross-ideology engagement than likes, same spirit as the
        # paper's per-type 'c' values
        c_by_action = {'like': 0.0, 'repost': 0.1, 'comment': 0.5, 'ignore': 0.0}

        personality = self.agent.personality_profile
        emotion = self.agent.get_emotion_state(message['author_id'])  # None if no memory module
        bias = self.agent.bias_profile  # None if no cognitive bias module

        # ENHANCED LAYER 3b: compute importance weight once, reused across actions
        importance_weight = 1.0
        if bias is not None:
            from agents.cognitive_bias import detect_hostile_tone
            author_opinion = message.get('author_opinion', pi_val)
            hostile = detect_hostile_tone(message.get('content', ''))
            importance_weight = bias.compute_importance_weight(
                agent_opinion=oi,
                message_opinion=pi_val,
                author_opinion=author_opinion,
                is_hostile_tone=hostile
            )

        scores = {}
        for action in ['like', 'comment', 'repost']:
            c = c_by_action[action]
            if personality is not None:
                c = float(np.clip(c + personality.cross_ideology_modifier(), 0.0, 1.0))

            rho_val = rho(oi, pi_val, c)
            score = self.BASE_ACTION_SCORES[action] * ((1 - 0.8) + 0.8 * psi) * rho_val

            if personality is not None:
                score *= personality.engagement_willingness_modifier()

            if emotion is not None:
                anger      = emotion.get('anger', 0.2)
                fear       = emotion.get('fear', 0.15)
                confidence = emotion.get('confidence', 0.5)
                if action in ('comment', 'repost'):
                    score *= (1.0 + (anger - 0.2) * 0.5)
                elif action == 'like':
                    score *= (1.0 - anger * 0.4)
                score *= (1.0 - fear * 0.3)
                if action == 'comment':
                    score *= (0.85 + confidence * 0.3)

            # ENHANCED LAYER 3b: apply content importance weight last, on
            # top of all other modifiers — a highly important message
            # (per this agent's biases) gets amplified engagement across
            # whichever action was already favored.
            score *= importance_weight

            scores[action] = max(0.0, score)

        # IGNORE score: high when nothing else is compelling — i.e. when
        # opinion alignment is weak (neither strong agreement nor the kind
        # of disagreement that provokes a reaction) or when fear is high
        ignore_score = self.BASE_ACTION_SCORES['ignore']
        # The less aligned (closer to neutral disagreement) the less reason
        # to act at all -- use the inverse of the like score's alignment term
        alignment_strength = rho(oi, pi_val, 0.0)
        ignore_score *= (1.0 - alignment_strength * 0.6)
        if emotion is not None:
            fear = emotion.get('fear', 0.15)
            ignore_score *= (1.0 + fear * 0.4)  # fear makes ignoring more appealing
        if bias is not None:
            # High importance weight makes ignoring LESS appealing.
            # importance_weight is always in [0.3, 2.0] (clipped in
            # CognitiveBiasProfile.compute_importance_weight), so this
            # produces a clean inverse scaling factor in roughly [0.0, 1.7].
            ignore_score *= max(0.1, 2.0 - importance_weight)
        scores['ignore'] = max(0.05, ignore_score)  # never fully zero — always a live option

        return scores

    def decide_action(self, message, pi_val):
        """
        Scores all actions and returns the single highest-scoring one
        as a string: 'like', 'comment', 'repost', or 'ignore'.

        Uses weighted random selection (not pure argmax) so the highest
        score is most likely but not guaranteed — keeps behavior
        probabilistic like the rest of the simulation rather than fully
        deterministic, which would look unnaturally robotic.
        """
        scores = self.score_actions(message, pi_val)
        actions = list(scores.keys())
        weights = np.array([scores[a] for a in actions])

        total = weights.sum()
        if total <= 0:
            return 'ignore', scores

        probs = weights / total
        chosen = np.random.choice(actions, p=probs)
        return chosen, scores

    def explain(self, scores):
        """Human-readable breakdown of the decision, useful for debugging/demo"""
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        lines = [f"  {action}: {score:.4f}" for action, score in ranked]
        return "\n".join(lines)
