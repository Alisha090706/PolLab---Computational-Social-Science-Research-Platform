# agents/memory.py
# Memory Module — Layer 2 of the enhanced agent architecture
#
# This is an OPTIONAL layer on top of the baseline Hi (interaction history,
# equation 2 in the paper). The baseline history is just a flat FIFO list of
# recent events — it has no concept of WHO an agent has interacted with
# repeatedly, or whether those past interactions were friendly or hostile.
#
# MemoryStore adds that missing piece: per-relationship tracking, so an
# agent can recall "this specific user has challenged me three times" and
# the LLM prompt can reflect that ongoing relationship instead of treating
# every interaction as if it's the first.
#
# Baseline agents (no MemoryStore attached) behave exactly as before —
# this module changes nothing unless explicitly enabled via
# config.USE_MEMORY_MODULE.

from collections import defaultdict
from datetime import datetime


class Relationship:
    """
    Tracks the history between this agent and one specific other agent.
    Sentiment score ranges -1 (consistently hostile) to +1 (consistently friendly).

    ENHANCED LAYER 3 (emotion module): each relationship also carries four
    live emotional state values — anger, trust, fear, confidence — each
    0 to 1. These are distinct from `sentiment`: sentiment is a slow-moving
    running average used for relationship *labeling* ("consistently hostile"),
    while emotion values are more reactive, shift more per single interaction,
    and are what actually gets injected into the LLM prompt and fed into
    reaction_probability (equation 7).
    """

    def __init__(self, other_agent_id, other_username):
        self.other_agent_id   = other_agent_id
        self.other_username   = other_username
        self.interaction_count = 0
        self.agree_count       = 0
        self.disagree_count    = 0
        self.sentiment          = 0.0   # running average, -1 to +1
        self.last_interaction   = None  # dict: {action, content, agreed}

        # ENHANCED LAYER 3: emotional state toward this specific agent.
        # All start at neutral baseline values.
        self.anger      = 0.2
        self.trust       = 0.5
        self.fear         = 0.15
        self.confidence    = 0.5

    def record(self, action, agreed, content=""):
        """Update relationship after a new interaction"""
        self.interaction_count += 1
        if agreed:
            self.agree_count += 1
        else:
            self.disagree_count += 1

        # Sentiment nudges toward +1 on agreement, -1 on disagreement,
        # weighted so recent interactions matter slightly more than old ones
        target = 1.0 if agreed else -1.0
        self.sentiment = self.sentiment * 0.7 + target * 0.3
        self.sentiment = max(-1.0, min(1.0, self.sentiment))

        # ENHANCED LAYER 3: update emotional state.
        # Hostile interaction (disagreement) -> anger up, trust down, fear up slightly
        # Friendly interaction (agreement)    -> trust up, confidence up, anger decays down
        if agreed:
            self.trust      = min(1.0, self.trust + 0.12)
            self.confidence = min(1.0, self.confidence + 0.08)
            self.anger       = max(0.0, self.anger - 0.10)
            self.fear         = max(0.0, self.fear - 0.05)
        else:
            self.anger      = min(1.0, self.anger + 0.15)
            self.trust       = max(0.0, self.trust - 0.12)
            self.fear         = min(1.0, self.fear + 0.06)
            # repeated disagreement erodes confidence slightly (being challenged a lot)
            self.confidence  = max(0.0, self.confidence - 0.04)

        self.last_interaction = {
            'action': action,
            'content': content[:80],
            'agreed': agreed,
            'timestamp': datetime.utcnow().isoformat(),
        }

    @property
    def relationship_label(self):
        """Human-readable label for prompt injection"""
        if self.interaction_count == 0:
            return "no prior interaction"
        if self.sentiment > 0.5:
            return "consistently friendly and agreeable"
        if self.sentiment > 0.15:
            return "generally on good terms"
        if self.sentiment < -0.5:
            return "consistently hostile and confrontational"
        if self.sentiment < -0.15:
            return "frequently in disagreement"
        return "mixed — sometimes agree, sometimes clash"

    @property
    def dominant_emotion(self):
        """
        ENHANCED LAYER 3: returns the strongest current emotion toward
        this specific agent as a (name, value) pair. Used to decide
        which emotion most colors the tone of a reply to this person.
        """
        emotions = {
            'anger': self.anger,
            'trust': self.trust,
            'fear': self.fear,
            'confidence': self.confidence,
        }
        name = max(emotions, key=emotions.get)
        return name, emotions[name]

    def emotion_prompt_description(self):
        """
        ENHANCED LAYER 3: natural-language description of current emotional
        state toward this specific agent, for LLM prompt injection.
        Returns empty string if emotions are still near neutral baseline
        (no point describing "you feel nothing in particular").
        """
        parts = []
        if self.anger > 0.6:
            parts.append("frustrated and irritated by this person")
        if self.trust > 0.7:
            parts.append("you trust what they say")
        elif self.trust < 0.3:
            parts.append("you're skeptical of anything they say")
        if self.fear > 0.5:
            parts.append("a bit wary of escalating things further with them")
        if self.confidence < 0.35:
            parts.append("less sure of your own position after talking with them")
        elif self.confidence > 0.75:
            parts.append("very confident in your stance when responding to them")

        if not parts:
            return ""
        return "Right now you feel " + ", ".join(parts) + "."

    def to_dict(self):
        return {
            'other_agent_id': self.other_agent_id,
            'other_username': self.other_username,
            'interaction_count': self.interaction_count,
            'agree_count': self.agree_count,
            'disagree_count': self.disagree_count,
            'sentiment': round(self.sentiment, 3),
            'emotion': {
                'anger': round(self.anger, 3),
                'trust': round(self.trust, 3),
                'fear': round(self.fear, 3),
                'confidence': round(self.confidence, 3),
            },
            'last_interaction': self.last_interaction,
        }


class MemoryStore:
    """
    Attached to an Agent as agent.memory_store when USE_MEMORY_MODULE=True.
    Holds one Relationship per other agent this agent has interacted with,
    plus a short rolling list of the most emotionally significant moments
    (used for "long-term" recall distinct from the baseline FIFO history).
    """

    MAX_SIGNIFICANT_EVENTS = 8       # "long-term memory" — strong moments only
    SIGNIFICANCE_THRESHOLD = 0.5     # |sentiment| needed to count as a significant relationship moment

    def __init__(self):
        self.relationships = {}          # other_agent_id -> Relationship
        self.significant_events = []     # list of dicts, most emotionally charged moments

    def get_or_create_relationship(self, other_agent_id, other_username):
        if other_agent_id not in self.relationships:
            self.relationships[other_agent_id] = Relationship(other_agent_id, other_username)
        return self.relationships[other_agent_id]

    def record_interaction(self, other_agent_id, other_username, action, agreed, content=""):
        """
        Call this whenever the agent interacts with a post authored by
        other_agent_id. Updates the relationship and, if the relationship
        has become clearly friendly or clearly hostile (|sentiment| crosses
        the threshold), stores it as a notable memory.
        """
        rel = self.get_or_create_relationship(other_agent_id, other_username)
        was_significant = abs(rel.sentiment) >= self.SIGNIFICANCE_THRESHOLD
        rel.record(action, agreed, content)
        is_significant = abs(rel.sentiment) >= self.SIGNIFICANCE_THRESHOLD

        # Record a memory the moment a relationship crosses into being
        # clearly friendly/hostile, and again periodically as it deepens
        # (every 3rd interaction past that point) rather than every single time
        if is_significant and (not was_significant or rel.interaction_count % 3 == 0):
            self.significant_events.append({
                'with_agent_id': other_agent_id,
                'with_username': other_username,
                'action': action,
                'agreed': agreed,
                'content': content[:80],
                'sentiment_after': round(rel.sentiment, 2),
            })
            if len(self.significant_events) > self.MAX_SIGNIFICANT_EVENTS:
                self.significant_events.pop(0)

    def get_relationship_context(self, other_agent_id, other_username):
        """
        Returns a short natural-language string describing the relationship
        with a specific agent, for injection into the LLM prompt when
        responding to/about that agent's post. Empty string if no history.

        ENHANCED LAYER 3: also appends the current emotional state toward
        that specific agent, if emotions have moved meaningfully from
        neutral baseline.
        """
        rel = self.relationships.get(other_agent_id)
        if rel is None or rel.interaction_count == 0:
            return ""
        base = (
            f"You have interacted with {other_username} {rel.interaction_count} time(s) before "
            f"and your relationship has been {rel.relationship_label} "
            f"({rel.agree_count} agreements, {rel.disagree_count} disagreements)."
        )
        emotion_desc = rel.emotion_prompt_description()
        if emotion_desc:
            base += " " + emotion_desc
        return base

    def get_emotion_state(self, other_agent_id):
        """
        ENHANCED LAYER 3: returns the raw emotion dict toward a specific
        agent, or neutral defaults if no relationship exists yet.
        Used by reaction_probability to scale engagement.
        """
        rel = self.relationships.get(other_agent_id)
        if rel is None:
            return {'anger': 0.2, 'trust': 0.5, 'fear': 0.15, 'confidence': 0.5}
        return {'anger': rel.anger, 'trust': rel.trust, 'fear': rel.fear, 'confidence': rel.confidence}

    def get_general_mood(self):
        """
        ENHANCED LAYER 3: returns an overall mood averaged across all
        known relationships. Used when generating a standalone post
        (not directed at any one specific agent) — captures whether
        an agent is, in general, feeling riled up or calm based on
        their recent interactions across the whole platform.
        Returns neutral baseline if no relationships exist yet.
        """
        if not self.relationships:
            return {'anger': 0.2, 'trust': 0.5, 'fear': 0.15, 'confidence': 0.5}
        n = len(self.relationships)
        return {
            'anger':      sum(r.anger for r in self.relationships.values()) / n,
            'trust':      sum(r.trust for r in self.relationships.values()) / n,
            'fear':       sum(r.fear for r in self.relationships.values()) / n,
            'confidence': sum(r.confidence for r in self.relationships.values()) / n,
        }

    def get_general_mood_description(self):
        """
        ENHANCED LAYER 3: natural-language summary of general mood,
        for injection into post-generation prompts. Empty string if
        mood is still near neutral baseline.
        """
        mood = self.get_general_mood()
        parts = []
        if mood['anger'] > 0.5:
            parts.append("a bit on edge from recent exchanges")
        if mood['trust'] < 0.35:
            parts.append("wary of others' arguments lately")
        elif mood['trust'] > 0.7:
            parts.append("generally feeling good about the conversations you've had")
        if mood['confidence'] < 0.35:
            parts.append("less certain than usual after being challenged")
        if not parts:
            return ""
        return "Overall lately you've been feeling " + ", ".join(parts) + "."

    def get_memory_summary(self, n=3):
        """
        Returns a short summary of the most significant past moments,
        used as general context (not tied to one specific other agent),
        for injection into post-generation prompts.
        """
        if not self.significant_events:
            return ""
        recent = self.significant_events[-n:]
        lines = []
        for e in recent:
            tone = "agreed with" if e['agreed'] else "clashed with"
            lines.append(f"- You {tone} {e['with_username']} over: \"{e['content']}\"")
        return "\n".join(lines)

    def known_agents_count(self):
        return len(self.relationships)

    def to_dict(self):
        return {
            'relationships': {k: v.to_dict() for k, v in self.relationships.items()},
            'significant_events': self.significant_events,
            'general_mood': {k: round(v, 3) for k, v in self.get_general_mood().items()},
        }
