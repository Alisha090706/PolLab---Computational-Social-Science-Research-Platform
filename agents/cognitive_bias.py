# agents/cognitive_bias.py
# Cognitive Bias Module — completes the 5-layer enhanced agent architecture
#
# This module is DELIBERATELY separate from personality and emotion, even
# though all three touch engagement probability somewhere. The distinction:
#
#   Personality (Layer 1) — fixed traits, set once at agent creation,
#                            never change. ("I am a generally agreeable person.")
#   Emotion     (Layer 3) — reactive state toward a SPECIFIC other agent,
#                            built from relationship history.
#                            ("I am currently angry AT Bob specifically.")
#   Cognitive Bias (this) — a content-level filter applied to EVERY message
#                            an agent sees, independent of who wrote it or
#                            how the agent feels about that author. It answers
#                            "how much attention/weight should this piece of
#                            content get?" BEFORE personality/emotion/behavior
#                            controller ever look at it.
#
# This matches the proposal's description: "the bias engine modifies content
# importance before behavior decisions are made" — i.e. it runs upstream of
# BehaviorController.score_actions(), not alongside it.
#
# Three biases implemented, as specified in the proposal:
#   1. Confirmation bias — content matching existing opinion gets weighted up
#   2. Negativity bias   — emotionally negative/hostile content gets weighted up
#   3. In-group bias     — content from ideologically-similar authors gets
#                          weighted up regardless of the content itself
#
# OPTIONAL layer: agents without a CognitiveBiasProfile attached produce an
# importance_weight of exactly 1.0 for every message (no-op), so baseline
# and personality/memory/emotion-only agents are completely unaffected
# unless this module is explicitly enabled.

import numpy as np


class CognitiveBiasProfile:
    """
    Holds per-agent bias strength values (how strongly each bias affects
    this particular agent) and computes an importance_weight multiplier
    for any given message.

    Bias strengths are generated in Python, similar to personality traits —
    no LLM call needed, since these are structural weighting parameters,
    not natural-language content.
    """

    def __init__(self, confirmation_strength=None, negativity_strength=None,
                 ingroup_strength=None):
        # Each strength is 0 (bias has no effect on this agent) to 1
        # (bias strongly dominates this agent's attention).
        # Beta(2,2) again — most agents moderately biased, few at extremes.
        self.confirmation_strength = (
            confirmation_strength if confirmation_strength is not None else self._sample()
        )
        self.negativity_strength = (
            negativity_strength if negativity_strength is not None else self._sample()
        )
        self.ingroup_strength = (
            ingroup_strength if ingroup_strength is not None else self._sample()
        )

    def _sample(self):
        return float(np.clip(np.random.beta(2, 2), 0.0, 1.0))

    def compute_importance_weight(self, agent_opinion, message_opinion,
                                   author_opinion, is_hostile_tone=False):
        """
        Returns a single multiplier (typically 0.4 to 1.8) representing how
        much attention/weight this message gets in the agent's eyes, BEFORE
        any behavior decision is made. This multiplier is applied to the
        base action scores in BehaviorController (or, in the simpler
        baseline-loop path, can scale reaction_probability directly).

        agent_opinion:    the agent's own opinion, -1 to 1
        message_opinion:  the LLM-assessed opinion expressed in the message (pi), -1 to 1
        author_opinion:   the message author's own opinion value, -1 to 1
                           (used for in-group bias — distinct from message_opinion,
                           since a message's expressed stance and its author's
                           underlying opinion are conceptually separate inputs
                           even though they're often correlated)
        is_hostile_tone:  bool, whether the message reads as emotionally
                           negative/confrontational (heuristic, see
                           agents/llm_service.py::_quick_opinion_sign style check
                           or an explicit tone flag from message generation)
        """
        weight = 1.0

        # ── Confirmation bias ──────────────────────────────────────────
        # Content agreeing with the agent's own opinion gets weighted UP.
        # Content disagreeing gets weighted DOWN (the agent pays less
        # attention to / discounts content that contradicts their views).
        alignment = 1.0 - abs(agent_opinion - message_opinion) / 2.0  # 0 (opposite) to 1 (identical)
        confirmation_effect = (alignment - 0.5) * 2.0  # -1 to +1
        weight += confirmation_effect * self.confirmation_strength * 0.4

        # ── Negativity bias ────────────────────────────────────────────
        # Hostile/negative content gets weighted UP regardless of alignment —
        # agents pay more attention to confrontational content even if they
        # disagree with it, which is what makes negativity bias distinct
        # from confirmation bias (it can push weight up even on opposing content).
        if is_hostile_tone:
            weight += self.negativity_strength * 0.35

        # ── In-group bias ──────────────────────────────────────────────
        # Content from an author whose underlying opinion is close to the
        # agent's own gets weighted up, independent of what this particular
        # message says (you trust your in-group's content more by default).
        author_alignment = 1.0 - abs(agent_opinion - author_opinion) / 2.0  # 0 to 1
        ingroup_effect = (author_alignment - 0.5) * 2.0  # -1 to +1
        weight += ingroup_effect * self.ingroup_strength * 0.3

        return float(np.clip(weight, 0.3, 2.0))

    def to_prompt_note(self):
        """
        Optional natural-language hint for the LLM prompt, describing the
        agent's general cognitive tendency. Kept short and only included
        when a bias is strongly dominant, to avoid prompt bloat.
        """
        notes = []
        if self.confirmation_strength > 0.7:
            notes.append("You tend to seek out and trust information that confirms what you already believe.")
        if self.negativity_strength > 0.7:
            notes.append("You're drawn to and react strongly to negative or confrontational content.")
        if self.ingroup_strength > 0.7:
            notes.append("You instinctively trust people who seem to share your views more than the content itself warrants.")
        return " ".join(notes)

    def to_dict(self):
        return {
            'confirmation_strength': round(self.confirmation_strength, 3),
            'negativity_strength': round(self.negativity_strength, 3),
            'ingroup_strength': round(self.ingroup_strength, 3),
        }

    @classmethod
    def from_dict(cls, d):
        if not d:
            return cls()
        return cls(
            confirmation_strength=d.get('confirmation_strength'),
            negativity_strength=d.get('negativity_strength'),
            ingroup_strength=d.get('ingroup_strength'),
        )

    def __repr__(self):
        return (f"CognitiveBias(confirm={self.confirmation_strength:.2f}, "
                f"negativity={self.negativity_strength:.2f}, ingroup={self.ingroup_strength:.2f})")


def detect_hostile_tone(text):
    """
    Lightweight heuristic for negativity bias — no LLM call needed.
    Distinct from agents/llm_service.py's _quick_opinion_sign (which guesses
    PRO/CONTRA stance); this checks emotional tone/hostility instead,
    regardless of which side the message is arguing for.
    """
    hostile_markers = [
        'destroy', 'wrong', 'stupid', 'ridiculous', 'never', 'fail',
        'disaster', 'dangerous', 'threat', 'liar', 'lazy', 'scam',
        'outrageous', 'absurd', 'pathetic', '!', 'how dare'
    ]
    text_lower = text.lower()
    hits = sum(1 for marker in hostile_markers if marker in text_lower)
    return hits >= 2
