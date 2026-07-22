# agents/agent.py
# Agent class + all math equations from the paper
#
# ENHANCED LAYER NOTE:
# This file supports an OPTIONAL personality_profile (Big Five traits).
# Agents created WITHOUT a personality_profile behave exactly as the
# baseline paper describes — nothing changes for existing code.
# Agents created WITH a personality_profile get modified posting
# frequency, tone intensity, and engagement probability.
# This lets us run baseline vs enhanced agents side by side for comparison.

import numpy as np
import math
import uuid
import os
import random
from config import Config


class _NameRegistry:
    """
    Loads the first-name / surname pools once and hands out unique
    combinations to agents, so no two bots in a single run can end up
    with the same (or a templated near-identical) handle.
    """
    _first = None
    _last = None
    _used = set()

    @classmethod
    def _load(cls):
        if cls._first is not None:
            return
        base = os.path.dirname(os.path.abspath(__file__))
        try:
            with open(os.path.join(base, 'data_first_names.txt'), encoding='utf-8') as f:
                cls._first = [l.strip() for l in f if l.strip()]
            with open(os.path.join(base, 'data_sur_names.txt'), encoding='utf-8') as f:
                cls._last = [l.strip() for l in f if l.strip()]
        except FileNotFoundError:
            # Fallback if the name files aren't present for some reason —
            # still avoids the old templated-collision pattern.
            cls._first = ["Asha", "Rohan", "Meera", "Kabir", "Priya", "Dev", "Tara", "Nikhil"]
            cls._last = ["Rao", "Verma", "Iyer", "Shah", "Nair", "Gupta", "Menon", "Khanna"]

    @classmethod
    def get_unique_name(cls):
        cls._load()
        for _ in range(200):
            first = random.choice(cls._first)
            last = random.choice(cls._last)
            key = (first, last)
            if key not in cls._used:
                cls._used.add(key)
                return first, last
        # Pool exhausted (shouldn't happen at this population size) —
        # disambiguate rather than collide.
        first = random.choice(cls._first)
        last = random.choice(cls._last)
        cls._used.add((first, last))
        return first, f"{last}{np.random.randint(2, 999)}"

    @classmethod
    def reset(cls):
        """Call at the start of a new simulation run so handles don't
        get artificially exhausted/reused across unrelated runs."""
        cls._used = set()


# ── Math equations (paper Section A) ─────────────────────────────

def sigmoid(x, beta=Config.BETA, theta=Config.THETA):
    """Equation 12: phi(x) = 1 / (1 + e^(-beta*(x-theta)))"""
    return 1.0 / (1.0 + math.exp(-beta * (x - theta)))


def opinion_strength(oi):
    """Equation 13: psi(oi) = phi(|oi|)"""
    return sigmoid(abs(oi))


def rho_sim(oi, pi_val, gamma=Config.GAMMA):
    """Equation 10: rho_sim = (1 - phi(|oi - pi|))^gamma"""
    return (1.0 - sigmoid(abs(oi - pi_val))) ** gamma


def rho_opp(oi, pi_val, gamma=Config.GAMMA):
    """Equation 11: rho_opp = (phi(|oi - pi|))^gamma"""
    return sigmoid(abs(oi - pi_val)) ** gamma


def rho(oi, pi_val, c):
    """Equation 9: rho = rho_sim + rho_opp * c"""
    return rho_sim(oi, pi_val) + rho_opp(oi, pi_val) * c


def reaction_probability(oi, pi_val, interaction_type, personality=None,
                          emotion_state=None, bias_weight=None):
    """
    Equation 7: P_react = pb * ((1-w) + w * psi(oi)) * rho(oi, pi)

    If a PersonalityProfile is passed, two modifiers are applied:
      - engagement_willingness_modifier (agreeableness) scales pb
      - cross_ideology_modifier (openness) shifts the cross-ideology factor c

    ENHANCED LAYER 3 (emotion module): if emotion_state is passed (a dict
    with 'anger','trust','fear','confidence' from MemoryStore relative to
    the message's author), it further scales pb:
      - High anger toward this author increases comment/repost probability
        (more likely to argue back) but does NOT boost likes (you don't
        like posts from someone you're angry at).
      - High fear toward this author decreases all engagement (avoidance).
      - High confidence slightly increases comment probability (more willing
        to speak up when self-assured).

    ENHANCED LAYER 3b (cognitive bias module): if bias_weight is passed
    (a float from CognitiveBiasProfile.compute_importance_weight, typically
    0.3 to 2.0), it scales pb directly — high-importance content (per this
    agent's confirmation/negativity/in-group biases) gets proportionally
    more engagement. This lets the bias module affect agents even when
    they're routed through the original baseline probability loop rather
    than the BehaviorController.

    Baseline behavior (personality=None, emotion_state=None, bias_weight=None)
    is mathematically identical to the original paper's equation 7 —
    nothing changes unless these are explicitly provided.
    """
    params = Config.REACTION_PARAMS[interaction_type]
    pb = params['pb']
    c  = params['c']
    w  = Config.W

    if personality is not None:
        pb = pb * personality.engagement_willingness_modifier()
        c  = float(np.clip(c + personality.cross_ideology_modifier(), 0.0, 1.0))

    if emotion_state is not None:
        anger      = emotion_state.get('anger', 0.2)
        fear       = emotion_state.get('fear', 0.15)
        confidence = emotion_state.get('confidence', 0.5)

        if interaction_type in ('comment', 'repost'):
            # Anger fuels willingness to argue/engage publicly (comments, reposts-to-rebut)
            pb = pb * (1.0 + (anger - 0.2) * 0.5)
        elif interaction_type == 'like':
            # Anger suppresses likes specifically — you don't like what angers you
            pb = pb * (1.0 - anger * 0.4)

        # Fear suppresses engagement across the board (avoidance behavior)
        pb = pb * (1.0 - fear * 0.3)

        # Confidence slightly boosts willingness to comment
        if interaction_type == 'comment':
            pb = pb * (0.85 + confidence * 0.3)

        pb = max(0.0, pb)

    if bias_weight is not None:
        pb = pb * bias_weight

    psi   = opinion_strength(oi)
    rho_v = rho(oi, pi_val, c)
    return pb * ((1 - w) + w * psi) * rho_v


# ── Agent class ───────────────────────────────────────────────────

class Agent:
    """
    Equation 2: Ai = {oi, di, bi, ui, Hi}
    oi = opinion value in [-1,1]
    di = personality description (generated by LLM)
    bi = biography (generated by LLM)
    ui = unique username
    Hi = interaction history (FIFO queue)
    """

    def __init__(self, opinion, is_influencer=False,
                 username=None, personality=None, biography=None,
                 personality_profile=None, memory_store=None, bias_profile=None):
        self.id            = str(uuid.uuid4())[:8]
        self.opinion       = float(np.clip(opinion, -1.0, 1.0))  # oi ∈ [-1, 1]
        self.is_influencer = is_influencer
        self.username      = username or self._make_username()
        self.personality   = personality or ""   # di — LLM-generated text description
        self.biography     = biography or ""     # bi
        self.history       = []                  # Hi — FIFO queue

        # ENHANCED LAYER 1: optional Big Five numeric profile.
        self.personality_profile = personality_profile

        # ENHANCED LAYER 2: optional relationship/memory tracking.
        # None = baseline agent (only the flat Hi FIFO queue above is used).
        # MemoryStore instance = enhanced agent with per-relationship memory.
        self.memory_store = memory_store

        # ENHANCED LAYER 3b: optional cognitive bias profile.
        # None = baseline agent, every message gets importance_weight=1.0
        # (no-op). CognitiveBiasProfile instance = confirmation/negativity/
        # in-group bias adjusts how much attention each message gets
        # BEFORE the behavior controller scores actions on it.
        self.bias_profile = bias_profile

        # Interest profile: category -> weight (0-1), assigned at population init
        # e.g. {"Technology & AI": 0.8, "Politics & Society": 0.3, ...}
        self.interest_profile = {}

        # Network state
        self.followers = set()
        self.following = set()

        # Track seen messages to avoid repeat recommendations
        self.seen_messages = set()

    @property
    def is_enhanced(self):
        """True if this agent has any enhanced module active"""
        return (self.personality_profile is not None
                or self.memory_store is not None
                or self.bias_profile is not None)

    @property
    def has_memory_module(self):
        return self.memory_store is not None

    @property
    def has_bias_module(self):
        return self.bias_profile is not None

    def _make_username(self):
        """
        Generates a realistic, unique handle from the first-name/surname
        pools (agents/data_first_names.txt, agents/data_sur_names.txt)
        instead of the old templated adjective+noun pattern (e.g.
        "EmpathyPulse42"), which made bots identifiable because many
        agents shared the same small adjective/noun vocabulary and
        only differed by a random 2-digit suffix.

        Uniqueness across the whole population is enforced via a
        class-level registry so no two agents in a run can collide.
        """
        import random
        first, last = _NameRegistry.get_unique_name()
        style = random.random()
        if style < 0.5:
            handle = f"{first}{last}"
        elif style < 0.8:
            handle = f"{first}.{last}"
        else:
            handle = f"{first}{last}{np.random.randint(1, 999)}"
        return handle

    @property
    def stance(self):
        """pro / contra / neutral — used internally only, never shown to participants"""
        if self.opinion > 0.05:  return 'pro'
        if self.opinion < -0.05: return 'contra'
        return 'neutral'

    @property
    def intensity_level(self):
        """
        Table 3: low / moderate / high based on |oi|.
        If a personality profile is set, neuroticism shifts this
        (see PersonalityProfile.adjusted_intensity_level).
        Baseline agents (no profile) use the original paper formula exactly.
        """
        if self.personality_profile is not None:
            return self.personality_profile.adjusted_intensity_level(self.opinion)
        a = abs(self.opinion)
        if a < 0.3:  return 'low'
        if a <= 0.7: return 'moderate'
        return 'high'

    def posting_probability(self):
        """
        Equation 6: Ppost.
        If a personality profile is set, extraversion scales this value.
        Baseline agents use the original paper formula exactly.
        """
        base = Config.P_POST_INFLUENCER if self.is_influencer else Config.P_POST_REGULAR
        if self.personality_profile is not None:
            base = base * self.personality_profile.posting_frequency_modifier()
        return float(np.clip(base, 0.0, 1.0))

    def should_post(self):
        return np.random.random() < self.posting_probability()

    def pick_topic(self):
        """
        Pick a topic to post about, weighted by this agent's interest profile.
        Falls back to a random category if no profile assigned yet.
        """
        from studies import active_study
        categories = active_study.INTEREST_CATEGORIES or Config.INTEREST_CATEGORIES
        if not self.interest_profile:
            return random.choice(categories)
        weights = [self.interest_profile.get(c, 0.05) for c in categories]
        total = sum(weights)
        weights = [w / total for w in weights]
        return random.choices(categories, weights=weights, k=1)[0]

    def add_to_history(self, item, max_size=20):
        """FIFO queue — simulates human memory constraints"""
        self.history.append(item)
        if len(self.history) > max_size:
            self.history.pop(0)

    def get_history_summary(self, n=5):
        if not self.history:
            return "No previous interactions."
        recent = self.history[-n:]
        lines = []
        for h in recent:
            if isinstance(h, dict):
                lines.append(
                    f"- {h.get('action','saw')} a post by "
                    f"{h.get('author','someone')}: \"{h.get('content','')[:70]}\""
                )
        return "\n".join(lines) if lines else "No previous interactions."

    def get_relationship_context(self, other_agent_id, other_username):
        """
        ENHANCED LAYER 2 (memory module): returns relationship context with
        a specific other agent if memory_store is active, else empty string.
        Used when generating a comment/reply directed at that agent's post.
        """
        if self.memory_store is None:
            return ""
        return self.memory_store.get_relationship_context(other_agent_id, other_username)

    def get_memory_recall(self, n=3):
        """
        ENHANCED LAYER 2 (memory module): returns a short summary of
        emotionally significant past moments, for general post-generation
        context. Empty string if memory module is not active.
        """
        if self.memory_store is None:
            return ""
        return self.memory_store.get_memory_summary(n)

    def get_emotion_state(self, other_agent_id):
        """
        ENHANCED LAYER 3 (emotion module): returns the agent's current
        emotional state (anger/trust/fear/confidence) specifically toward
        other_agent_id. Returns None if memory_store is not active —
        callers should treat None the same as "use baseline behavior".
        """
        if self.memory_store is None:
            return None
        return self.memory_store.get_emotion_state(other_agent_id)

    def get_general_mood_description(self):
        """
        ENHANCED LAYER 3 (emotion module): natural-language description of
        the agent's overall mood across all relationships, for injection
        into standalone post-generation prompts (not directed at anyone
        specific). Empty string if memory module is not active or mood
        is still near neutral baseline.
        """
        if self.memory_store is None:
            return ""
        return self.memory_store.get_general_mood_description()

    def remember_interaction(self, other_agent_id, other_username, action, agreed, content=""):
        """
        ENHANCED LAYER 2 (memory module): records this interaction into the
        relationship tracker if memory_store is active. No-op for baseline
        agents (memory_store is None).
        """
        if self.memory_store is not None:
            self.memory_store.record_interaction(other_agent_id, other_username, action, agreed, content)

    def to_dict(self):
        d = {
            'id': self.id,
            'username': self.username,
            'opinion': self.opinion,
            'stance': self.stance,
            'is_influencer': self.is_influencer,
            'personality': self.personality,
            'biography': self.biography,
            'followers': len(self.followers),
            'following': len(self.following),
            'is_enhanced': self.is_enhanced,
        }
        if self.personality_profile is not None:
            d['big_five'] = self.personality_profile.to_dict()
        if self.memory_store is not None:
            d['memory'] = self.memory_store.to_dict()
        if self.bias_profile is not None:
            d['cognitive_bias'] = self.bias_profile.to_dict()
        if self.interest_profile:
            d['interest_profile'] = self.interest_profile
        return d

    def __repr__(self):
        return f"Agent({self.username}, op={self.opinion:.2f}, {'inf' if self.is_influencer else 'reg'})"
