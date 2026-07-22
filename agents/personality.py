# agents/personality.py
# Big Five Personality Module — Layer 1 of the enhanced agent architecture
#
# Each agent gets 5 unique trait scores between 0 and 1.
# These scores are generated in Python (no LLM call needed) and
# directly influence posting behavior, tone intensity, and engagement.
#
# This is an OPTIONAL layer — baseline agents (without this module)
# remain available for comparison. See agents/agent.py: Agent(..., personality_profile=None)
#
# Big Five traits:
#   Openness (O)          — curiosity, willingness to consider new ideas
#   Conscientiousness (C) — discipline, structured thinking
#   Extraversion (E)      — social activity, posting frequency
#   Agreeableness (A)     — cooperativeness, friendliness toward others
#   Neuroticism (N)       — emotional reactivity, sensitivity to hostile content

import numpy as np


class PersonalityProfile:
    """
    Stores Big Five trait scores and exposes behavioral modifiers
    that the agent and LLM prompt builder use.
    """

    def __init__(self, openness=None, conscientiousness=None,
                 extraversion=None, agreeableness=None, neuroticism=None):
        self.openness          = openness          if openness          is not None else self._sample()
        self.conscientiousness = conscientiousness if conscientiousness is not None else self._sample()
        self.extraversion      = extraversion      if extraversion      is not None else self._sample()
        self.agreeableness     = agreeableness     if agreeableness     is not None else self._sample()
        self.neuroticism       = neuroticism       if neuroticism       is not None else self._sample()

    def _sample(self):
        """Beta(2,2) distribution — values cluster around 0.5, few extremes,
        which mirrors how personality traits are distributed in real populations."""
        return float(np.clip(np.random.beta(2, 2), 0.0, 1.0))

    # ── Behavioral modifiers ──────────────────────────────────────

    def posting_frequency_modifier(self):
        """
        Extraversion controls posting frequency.
        Returns a multiplier applied to Ppost (equation 6).
        extraversion 0 -> 0.6x,  0.5 -> 1.0x,  1.0 -> 1.4x
        """
        return 0.6 + (self.extraversion * 0.8)

    def tone_intensity_modifier(self):
        """
        Neuroticism amplifies emotional intensity in posts.
        Returns an additive shift applied to |opinion| before
        intensity-level classification (Table 3). Range: -0.15 to +0.15
        """
        return (self.neuroticism - 0.5) * 0.3

    def engagement_willingness_modifier(self):
        """
        Agreeableness affects base reaction probability.
        Returns a multiplier on pb in equation 7. Range: 0.8 to 1.2
        """
        return 0.8 + (self.agreeableness * 0.4)

    def cross_ideology_modifier(self):
        """
        Openness affects willingness to engage with opposing views.
        Returns an additive modifier on cross-ideology factor c.
        Range: -0.1 to +0.15
        """
        return (self.openness - 0.4) * 0.25

    def uncertainty_expression_modifier(self):
        """
        Conscientiousness affects how much doubt/hedging an agent expresses.
        Used directly in the LLM prompt. Range: 0 to 1.
        """
        return self.conscientiousness

    def adjusted_intensity_level(self, opinion_value):
        """
        Returns intensity level ('low'/'moderate'/'high') accounting for
        neuroticism — neurotic agents express things more intensely than
        their opinion score alone would suggest.
        """
        adjusted_abs = abs(opinion_value) + self.tone_intensity_modifier()
        adjusted_abs = float(np.clip(adjusted_abs, 0.0, 1.0))
        if adjusted_abs < 0.3:
            return 'low'
        elif adjusted_abs <= 0.7:
            return 'moderate'
        return 'high'

    # ── Prompt description ────────────────────────────────────────

    def to_prompt_description(self):
        """
        Converts numeric trait scores into a natural language description
        the LLM can weave into generated text.
        """
        parts = []
        if self.openness > 0.6:
            parts.append("curious and open to new perspectives")
        elif self.openness < 0.4:
            parts.append("set in your views and resistant to new ideas")

        if self.conscientiousness > 0.6:
            parts.append("careful and precise in how you express yourself")
        elif self.conscientiousness < 0.4:
            parts.append("spontaneous and direct, rarely second-guessing yourself")

        if self.extraversion > 0.6:
            parts.append("outgoing and eager to share your thoughts publicly")
        elif self.extraversion < 0.4:
            parts.append("reserved and selective about when you speak up")

        if self.agreeableness > 0.6:
            parts.append("generally cooperative and charitable toward others")
        elif self.agreeableness < 0.4:
            parts.append("direct and critical, not afraid to challenge others")

        if self.neuroticism > 0.6:
            parts.append("emotionally reactive, prone to strong feelings about issues")
        elif self.neuroticism < 0.4:
            parts.append("emotionally stable and calm even when challenged")

        if parts:
            return "You are " + ", ".join(parts) + "."
        return ""

    # ── Serialization ──────────────────────────────────────────────

    def to_dict(self):
        return {
            'openness':          round(self.openness, 3),
            'conscientiousness': round(self.conscientiousness, 3),
            'extraversion':      round(self.extraversion, 3),
            'agreeableness':     round(self.agreeableness, 3),
            'neuroticism':       round(self.neuroticism, 3),
        }

    @classmethod
    def from_dict(cls, d):
        if not d:
            return cls()
        return cls(
            openness=d.get('openness'),
            conscientiousness=d.get('conscientiousness'),
            extraversion=d.get('extraversion'),
            agreeableness=d.get('agreeableness'),
            neuroticism=d.get('neuroticism'),
        )

    def __repr__(self):
        return (f"Personality(O={self.openness:.2f}, C={self.conscientiousness:.2f}, "
                f"E={self.extraversion:.2f}, A={self.agreeableness:.2f}, N={self.neuroticism:.2f})")
