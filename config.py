# config.py
# Central configuration file — change settings here, everything else picks them up automatically

import os
from dotenv import load_dotenv
load_dotenv()

class Config:
    # ── Flask ─────────────────────────────────────────────────────
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')

    # One shared database for all studies. Different studies' data stays
    # separated via the study_config_id foreign key on Participant and
    # SimulationRun (see models.py) — not via separate files. This means
    # creating a new study from the researcher dashboard just works, with
    # no .env editing or server restart required to keep studies apart.
    SQLALCHEMY_DATABASE_URI = 'sqlite:///pollab.db'
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # ── LLM Provider ──────────────────────────────────────────────
    # Options: 'groq', 'ollama', 'openai', 'gemini'
    LLM_PROVIDER = os.environ.get('LLM_PROVIDER', 'groq')

    # Groq (free at console.groq.com)
    GROQ_API_KEY  = os.environ.get('GROQ_API_KEY', '')
    GROQ_MODEL    = os.environ.get('GROQ_MODEL', 'llama-3.1-8b-instant')

    # Ollama (local, completely free, no internet needed)
    OLLAMA_BASE_URL = os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434')
    OLLAMA_MODEL    = os.environ.get('OLLAMA_MODEL', 'llama3')

    # OpenAI (paid)
    OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')
    OPENAI_MODEL   = os.environ.get('OPENAI_MODEL', 'gpt-4o-mini')

    # Google Gemini (free tier)
    GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', '')
    GEMINI_MODEL   = os.environ.get('GEMINI_MODEL', 'gemini-1.5-flash')

    # ── Simulation parameters (from paper appendix) ───────────────
    N_AGENTS              = int(os.environ.get('N_AGENTS', 10))
    N_INFLUENCERS_PER_SIDE = 1       # 1 pro + 1 contra = 2 influencers
    N_REGULAR             = 8
    N_ITERATIONS          = int(os.environ.get('N_ITERATIONS', 5))

    # ── Enhanced agent architecture (research proposal) ───────────
    # Layer 1: Personality module (Big Five traits)
    # False = baseline agents, exact replication of the paper
    # True  = agents get personality_profile attached (affects posting
    #         frequency, tone intensity, engagement willingness)
    USE_PERSONALITY_MODULE = os.environ.get('USE_PERSONALITY_MODULE', 'false').lower() == 'true'

    # Layer 2: Memory module (per-relationship tracking)
    # False = baseline agents, only the flat Hi FIFO history is used
    # True  = agents get a MemoryStore attached, tracking sentiment per
    #         relationship and recalling significant past moments
    USE_MEMORY_MODULE = os.environ.get('USE_MEMORY_MODULE', 'false').lower() == 'true'

    # Layer 3: Emotion module (anger/trust/fear/confidence per relationship)
    # Implemented INSIDE MemoryStore/Relationship since emotion is tracked
    # per-relationship, same as memory. This flag is separate from
    # USE_MEMORY_MODULE for clarity in logs/config, but emotion only takes
    # effect when memory is also active (it has no relationship to attach to
    # otherwise). If USE_EMOTION_MODULE=True but USE_MEMORY_MODULE=False,
    # memory is auto-enabled — see run_simulation.py.
    USE_EMOTION_MODULE = os.environ.get('USE_EMOTION_MODULE', 'false').lower() == 'true'

    # Layer 3b: Cognitive Bias module (confirmation/negativity/in-group bias)
    # False = baseline agents, every message has importance_weight=1.0 (no-op)
    # True  = agents get a CognitiveBiasProfile attached. Adjusts how much
    #         attention/weight each message gets BEFORE behavior is decided —
    #         affects both the baseline probability loop (as a pb multiplier)
    #         and the BehaviorController (as a score multiplier), whichever
    #         path the agent is routed through.
    USE_BIAS_MODULE = os.environ.get('USE_BIAS_MODULE', 'false').lower() == 'true'

    # Layer 4: Behavior Controller
    # False = ALL agents use the original baseline decision loop — independent
    #         probability roll per interaction type (equation 7), can produce
    #         0-3 simultaneous actions per post. This is the paper's exact
    #         mechanism, unaffected by personality/memory/emotion/bias being on or off.
    # True  = agents with at least one enhanced layer active (personality,
    #         memory, and/or bias) instead get routed through BehaviorController,
    #         which scores like/comment/repost/ignore as ONE decision and
    #         picks exactly one action. Pure baseline agents (no enhanced
    #         layers at all) always use the baseline loop regardless of
    #         this flag — there's nothing for the controller to score with.
    USE_BEHAVIOR_CONTROLLER = os.environ.get('USE_BEHAVIOR_CONTROLLER', 'false').lower() == 'true'
    N_RECOMMENDATIONS     = 8

    # Posting probabilities (paper: pinf=0.6, preg=0.2 — bumped for smaller agent count)
    P_POST_INFLUENCER = 0.8
    P_POST_REGULAR    = 0.4

    # Opinion distributions
    POLARIZED_MU1    = -0.8   # bimodal center (contra)
    POLARIZED_MU2    =  0.8   # bimodal center (pro)
    POLARIZED_SIGMA  =  0.1
    MODERATE_MU      =  0.0
    MODERATE_SIGMA   =  0.15

    # Reaction hyperparameters (paper Table in appendix)
    # likes:   pb=0.7, c=0.0  (only like agreeable content)
    # reposts: pb=0.3, c=0.1  (slight cross-ideology)
    # comments:pb=0.3, c=0.5  (engage across ideology)
    # follow:  pb=0.5, w=0, c=0
    REACTION_PARAMS = {
        'like':    {'pb': 0.7, 'c': 0.0},
        'repost':  {'pb': 0.3, 'c': 0.1},
        'comment': {'pb': 0.3, 'c': 0.5},
        'follow':  {'pb': 0.5, 'c': 0.0},
    }
    W     = 0.8   # opinion strength importance
    GAMMA = 10    # response steepness
    BETA  = 10    # sigmoid beta
    THETA = 0.5   # sigmoid midpoint

    # Network connection probabilities (pi > ps > pd)
    P_FOLLOW_INFLUENCER = 0.7
    P_FOLLOW_SAME       = 0.4
    P_FOLLOW_DIFF       = 0.1
    P_UNFOLLOW          = 0.05

    # 2x3 factorial design: recommendation bias options
    BIAS_OPTIONS = {
        'neutral': {'pro': 0.5, 'contra': 0.5},
        'pro':     {'pro': 0.7, 'contra': 0.3},
        'contra':  {'pro': 0.3, 'contra': 0.7},
    }

    # Collaborative recommendation weights (paper eq 22: wp=0.6, wi=0.2, wr=0.2)
    REC_W_POPULARITY   = 0.6
    REC_W_IDEOLOGICAL  = 0.2
    REC_W_RANDOM       = 0.2

    # ── Topic ─────────────────────────────────────────────────────
    # ── Study template ────────────────────────────────────────────
    # Options: 'polarization' | 'hate_speech'
    # Add new study types in studies/ folder without changing anything else.
    ACTIVE_STUDY = os.environ.get('ACTIVE_STUDY', 'polarization')

    # ── Interest categories (what bots post about) ────────────────
    # Bots pick from these based on their individual interest profile.
    # Add, remove, or rename categories here — nothing else needs changing.
    INTEREST_CATEGORIES = [
        "Technology & AI",
        "Politics & Society",
        "Sports & Fitness",
        "Entertainment & Pop Culture",
        "Career & Work",
        "Relationships & Mental Health",
        "Lifestyle & Travel",
        "Current Events & News",
    ]

    # ── General opinion scale ─────────────────────────────────────
    # The -1/+1 score is a general social/ideological leaning.
    # -1 = very agreeable / passive / goes with the flow
    # +1 = very confrontational / opinionated / challenges everything
    # Opinion score now represents engagement/interaction style
    # -1 = highly agreeable / passive / goes with the flow
    # +1 = highly confrontational / opinionated / challenges everything
    OPINION_PRO_LABEL = "confrontational / strongly opinionated"
    OPINION_CON_LABEL = "agreeable / passive / goes with the flow"

    # ── Researcher access ─────────────────────────────────────────
    RESEARCHER_KEY = os.environ.get('RESEARCHER_KEY', 'igdtuw2026')
