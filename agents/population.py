# agents/population.py
# Initializes agent population with opinion distributions from paper equations 4 & 5
#
# ENHANCED LAYER NOTE:
# Pass use_personality_module / use_memory_module / use_bias_module = True to
# attach the corresponding enhanced layer. All default to False, which
# produces baseline agents identical to the original paper's architecture.

import numpy as np
import random
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from agents.agent import Agent
from agents.llm_service import generate_agent_profile
from agents.personality import PersonalityProfile
from agents.memory import MemoryStore
from agents.cognitive_bias import CognitiveBiasProfile


def _assign_interest_profile():
    """
    Each agent gets 2-3 strong interests and the rest near-zero,
    mirroring how real users have a few things they actually care about.
    Returns a dict: {category: weight}
    """
    categories = Config.INTEREST_CATEGORIES
    n_strong = random.randint(2, 3)
    strong_cats = random.sample(categories, n_strong)
    profile = {}
    for cat in categories:
        if cat in strong_cats:
            profile[cat] = round(random.uniform(0.6, 1.0), 2)
        else:
            profile[cat] = round(random.uniform(0.02, 0.15), 2)
    return profile


def sample_polarized_opinions(n):
    """
    Equation 5: Bimodal distribution centered at ±0.8
    Half pro (+0.8), half contra (-0.8)
    """
    half    = n // 2
    pro     = np.random.normal(Config.POLARIZED_MU2, Config.POLARIZED_SIGMA, half)
    contra  = np.random.normal(Config.POLARIZED_MU1, Config.POLARIZED_SIGMA, n - half)
    return np.clip(np.concatenate([pro, contra]), -1.0, 1.0)


def sample_moderate_opinions(n):
    """Equation 4: Normal distribution centered at 0"""
    return np.clip(np.random.normal(Config.MODERATE_MU, Config.MODERATE_SIGMA, n), -1.0, 1.0)


def initialize_agent_population(condition='polarized', generate_profiles=True,
                                 use_personality_module=False,
                                 use_memory_module=False,
                                 use_bias_module=False):
    """
    Creates Config.N_AGENTS agents total:
      - 2 influencers: 1 pro + 1 contra (always exactly 2)
      - (Config.N_AGENTS - 2) regular users: opinion distribution based on condition

    use_personality_module=False (default) -> baseline agents, paper-exact behavior
    use_personality_module=True            -> each agent additionally gets a
                                               PersonalityProfile (Big Five traits)
                                               generated in Python

    use_memory_module=False (default)      -> baseline agents, only flat Hi FIFO history
    use_memory_module=True                 -> each agent additionally gets a
                                               MemoryStore for per-relationship tracking
                                               (also carries emotion state, Layer 3)

    use_bias_module=False (default)        -> baseline agents, every message has
                                               importance_weight=1.0 (no-op)
    use_bias_module=True                   -> each agent additionally gets a
                                               CognitiveBiasProfile (confirmation,
                                               negativity, in-group bias strengths)
    """
    from agents.agent import _NameRegistry
    _NameRegistry.reset()

    agents = []

    # Number of regular (non-influencer) agents: total requested population
    # minus the 2 fixed influencers (1 pro + 1 contra). Previously this used
    # the hardcoded Config.N_REGULAR (=8) constant instead of Config.N_AGENTS,
    # meaning the population size ALWAYS came out to 10 agents (2 influencers
    # + 8 regular) no matter what a researcher set in the study wizard --
    # Config.N_AGENTS was set correctly but never actually consumed here.
    n_regular = max(0, Config.N_AGENTS - 2)

    # Influencer opinions — fixed extreme values
    if condition == 'polarized':
        inf_ops = [0.88, -0.88]
        reg_ops = sample_polarized_opinions(n_regular)
    else:
        inf_ops = [0.38, -0.38]
        reg_ops = sample_moderate_opinions(n_regular)

    total = len(inf_ops) + len(reg_ops)
    mode_parts = []
    if use_personality_module: mode_parts.append("personality")
    if use_memory_module:      mode_parts.append("memory")
    if use_bias_module:        mode_parts.append("cognitive bias")
    mode_label = ("enhanced (+ " + ", ".join(mode_parts) + ")") if mode_parts else "baseline"
    print(f"  Agent mode: {mode_label}")

    # Create influencers
    for i, op in enumerate(inf_ops):
        profile = PersonalityProfile() if use_personality_module else None
        memory  = MemoryStore() if use_memory_module else None
        bias    = CognitiveBiasProfile() if use_bias_module else None
        agent = Agent(opinion=op, is_influencer=True,
                      personality_profile=profile, memory_store=memory,
                      bias_profile=bias)
        agent.interest_profile = _assign_interest_profile()
        if generate_profiles:
            print(f"  [{i+1}/{total}] Generating influencer profile (op={op:.2f})"
                  f"{' ' + str(profile) if profile else ''}"
                  f"{' ' + str(bias) if bias else ''}...")
            p, b = generate_agent_profile(op, is_influencer=True,
                                            interest_profile=agent.interest_profile)
            agent.personality = p
            agent.biography   = b
        agents.append(agent)

    # Create regular users
    for i, op in enumerate(reg_ops):
        profile = PersonalityProfile() if use_personality_module else None
        memory  = MemoryStore() if use_memory_module else None
        bias    = CognitiveBiasProfile() if use_bias_module else None
        agent = Agent(opinion=float(op), is_influencer=False,
                      personality_profile=profile, memory_store=memory,
                      bias_profile=bias)
        agent.interest_profile = _assign_interest_profile()
        if generate_profiles:
            print(f"  [{len(inf_ops)+i+1}/{total}] Generating regular profile (op={op:.2f})"
                  f"{' ' + str(profile) if profile else ''}"
                  f"{' ' + str(bias) if bias else ''}...")
            p, b = generate_agent_profile(float(op), is_influencer=False,
                                            interest_profile=agent.interest_profile)
            agent.personality = p
            agent.biography   = b
        agents.append(agent)

    inf_count = sum(1 for a in agents if a.is_influencer)
    print(f"\nPopulation ready: {len(agents)} agents ({inf_count} influencers, {len(agents)-inf_count} regular)")
    return agents
