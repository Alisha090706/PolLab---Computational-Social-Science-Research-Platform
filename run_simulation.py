# run_simulation.py
# Run this ONCE before starting the web app.
# It pre-generates all bot content and saves to database.
#
# Usage:
#   python run_simulation.py          # all 6 conditions
#   python run_simulation.py --quick  # 1 condition only (for testing)

import sys, json, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import create_app
from models import db, SimulationRun, BotPost
from config import Config
from agents.population import initialize_agent_population
from network.social_network import SocialNetwork
from simulation.engine import SimulationEngine
from agents.llm_service import clear_cache
from studies import active_study, load_seed_content


def _load_seed_file():
    """
    Read seed_content.json if it exists (written by /researcher/setup).
    Returns (seed_posts, target_entity) or ([], None).
    """
    seed_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seed_content.json')
    if not os.path.exists(seed_path):
        return [], None
    with open(seed_path) as f:
        data = json.load(f)
    # Only load if it matches the current active study
    if data.get('study') != Config.ACTIVE_STUDY:
        print(f"  [seed] seed_content.json is for study '{data.get('study')}' "
              f"but ACTIVE_STUDY='{Config.ACTIVE_STUDY}' — skipping seed content.")
        return [], None
    posts  = data.get('posts', [])
    target = data.get('target_entity', None)
    print(f"  [seed] Loaded {len(posts)} seed posts"
          + (f" for target: '{target}'" if target else ""))
    return posts, target


def _inject_seed_posts(sim_run, seed_posts):
    """
    Inject researcher-uploaded seed posts directly into the database
    as BotPost entries so they appear in the participant's feed.
    Uses a realistic generated username so seed posts blend in
    indistinguishably with bot-generated posts.
    """
    if not seed_posts:
        return 0
    import uuid as _uuid, random
    from datetime import datetime
    from agents.agent import _NameRegistry

    # Maps each study's content-type label to the generic pro/contra/neutral
    # vocabulary that network/recommender.py actually filters on. Without
    # this mapping, seed posts' stance never matched 'pro'/'contra', so the
    # Pro/Neutral/Contra feed-bias condition had NO effect on how often
    # seed content was shown — it was invisible to the recommendation algorithm.
    STANCE_MAP = {
        'hate': 'pro', 'counter': 'contra',
        'positive': 'pro', 'negative': 'contra',
        'false': 'pro', 'correction': 'contra',
        'neutral': 'neutral',
    }
    OPINION_MAP = {
        'hate': 0.8, 'counter': -0.8,
        'positive': 0.8, 'negative': -0.8,
        'false': 0.8, 'correction': -0.8,
        'neutral': 0.0,
    }

    def _seed_username():
        first, last = _NameRegistry.get_unique_name()
        style = random.random()
        if style < 0.5:
            return f"{first}{last}"
        elif style < 0.8:
            return f"{first}.{last}"
        return f"{first}{last}{random.randint(1, 999)}"

    injected = 0
    for sp in seed_posts:
        content = (sp.get('content') or '').strip()
        if not content:
            continue
        ptype   = sp.get('type', 'neutral')
        stance  = STANCE_MAP.get(ptype, 'neutral')
        opinion = OPINION_MAP.get(ptype, 0.0)
        post = BotPost(
            id=str(_uuid.uuid4()),
            simulation_run_id=sim_run.id,
            author_id='seed_' + ptype,
            author_username=_seed_username(),
            author_opinion=opinion,
            author_stance=stance,
            author_is_influencer=False,
            author_personality='',
            author_biography='',
            content=content,
            timestamp=datetime.utcnow(),
            iteration=0,
            likes=0, comments=0, reposts=0,
            comment_list_json='[]'
        )
        db.session.add(post)
        injected += 1
    db.session.commit()
    return injected


def run_and_save(condition, bias, seed_posts=None, target_entity=None):
    # Emotion lives inside MemoryStore (per-relationship), so it needs
    # memory to be active to have anywhere to attach to.
    effective_memory = Config.USE_MEMORY_MODULE or Config.USE_EMOTION_MODULE

    mode_parts = []
    if Config.USE_PERSONALITY_MODULE: mode_parts.append("personality")
    if effective_memory and not Config.USE_EMOTION_MODULE: mode_parts.append("memory")
    if Config.USE_EMOTION_MODULE: mode_parts.append("memory+emotion")
    if Config.USE_BIAS_MODULE: mode_parts.append("cognitive-bias")
    agent_mode = "enhanced[" + "+".join(mode_parts) + "]" if mode_parts else "baseline"
    # Behavior controller only has effect if there's at least one enhanced
    # layer for it to score with — flag it in the label so it's visible
    # in the database which decision path was actually used
    if Config.USE_BEHAVIOR_CONTROLLER and mode_parts:
        agent_mode += "+controller"

    print(f"\n{'='*55}")
    print(f"  Running: condition={condition}  rec_bias={bias}  mode={agent_mode}")
    print(f"  Provider: {Config.LLM_PROVIDER}  Iterations: {Config.N_ITERATIONS}")
    print(f"{'='*55}")

    # Step 1: Initialize agents with LLM-generated profiles
    # USE_PERSONALITY_MODULE / USE_MEMORY_MODULE (or USE_EMOTION_MODULE,
    # which implies memory) / USE_BIAS_MODULE control which enhanced
    # layers get attached. Note: 'bias' here is the recommendation-bias
    # condition (pro/neutral/contra) from the paper's 2x3 design — distinct
    # from USE_BIAS_MODULE, which is the agent's cognitive bias layer.
    print("\n[1/4] Initializing agent population...")
    agents = initialize_agent_population(
        condition=condition,
        generate_profiles=True,
        use_personality_module=Config.USE_PERSONALITY_MODULE,
        use_memory_module=effective_memory,
        use_bias_module=Config.USE_BIAS_MODULE
    )

    # Step 2: Build social network (equations 14-17)
    print("\n[2/4] Building social network...")
    network = SocialNetwork(agents)
    network.initialize_network()

    # Step 3: Run simulation — agents interact for N iterations (Algorithm 1)
    # Human participants do NOT interact during this phase.
    print("\n[3/4] Running agent-only simulation...")
    engine = SimulationEngine(agents, network, condition=condition)
    engine.run(n_iterations=Config.N_ITERATIONS)

    # Step 4: Save everything to database
    print("\n[4/4] Saving to database...")
    state = engine.get_simulation_state()

    sim_run = SimulationRun(
        condition=condition,
        bias=bias,
        agent_mode=agent_mode,
        state_json=json.dumps(state)
    )
    db.session.add(sim_run)
    db.session.flush()  # get ID before adding posts

    saved = 0
    for msg in state['messages']:
        author = next((a for a in state['agents'] if a['id'] == msg['author_id']), {})
        post = BotPost(
            id=msg['id'],
            simulation_run_id=sim_run.id,
            author_id=msg['author_id'],
            author_username=msg['author_username'],
            author_opinion=msg['author_opinion'],
            author_stance=msg['author_stance'],
            author_is_influencer=msg['author_is_influencer'],
            author_personality=author.get('personality', ''),
            author_biography=author.get('biography', ''),
            content=msg['content'],
            timestamp=msg['timestamp'],
            iteration=msg['iteration'],
            likes=msg['likes'],
            comments=msg['comments'],
            reposts=msg['reposts'],
            comment_list_json=json.dumps(msg.get('comment_list', []))
        )
        db.session.add(post)
        saved += 1

    db.session.commit()
    clear_cache()  # clear opinion assessment cache between runs

    # Step 5: Inject researcher seed posts (hate speech / sentiment studies)
    if seed_posts:
        n_injected = _inject_seed_posts(sim_run, seed_posts)
        print(f"  Injected {n_injected} researcher seed posts into feed.")

    print(f"  Saved {saved} bot posts. Simulation run ID: {sim_run.id}")
    return sim_run.id


if __name__ == '__main__':
    app = create_app()
    quick = '--quick' in sys.argv

    # All 6 conditions from the paper's 2x3 factorial design
    all_conditions = [
        ('polarized', 'pro'),
        ('polarized', 'neutral'),
        ('polarized', 'contra'),
        ('moderate',  'pro'),
        ('moderate',  'neutral'),
        ('moderate',  'contra'),
    ]
    conditions = [('polarized', 'neutral')] if quick else all_conditions

    print("==" * 28)
    print("  PolLab — Pre-simulation")
    print("==" * 28)
    print(f"  Study:       {active_study.STUDY_NAME}  (ACTIVE_STUDY={Config.ACTIVE_STUDY})")
    print(f"  Database:    instance/pollab.db")
    print(f"  Provider:    {Config.LLM_PROVIDER}")
    print(f"  Agents:      {Config.N_AGENTS}")
    print(f"  Iterations:  {Config.N_ITERATIONS}")
    print(f"  Personality module: {'ON' if Config.USE_PERSONALITY_MODULE else 'off'}")
    print(f"  Memory module:      {'ON' if Config.USE_MEMORY_MODULE else 'off'}")
    print(f"  Emotion module:     {'ON' if Config.USE_EMOTION_MODULE else 'off'}{' (auto-enables memory)' if Config.USE_EMOTION_MODULE and not Config.USE_MEMORY_MODULE else ''}")
    print(f"  Cognitive bias module: {'ON' if Config.USE_BIAS_MODULE else 'off'}")
    any_enhanced_layer = (Config.USE_PERSONALITY_MODULE or Config.USE_MEMORY_MODULE
                          or Config.USE_EMOTION_MODULE or Config.USE_BIAS_MODULE)
    print(f"  Behavior controller:{' ON' if Config.USE_BEHAVIOR_CONTROLLER else ' off'}{' (no effect — no enhanced layers active)' if Config.USE_BEHAVIOR_CONTROLLER and not any_enhanced_layer else ''}")
    print(f"  Conditions:  {len(conditions)}")
    print("==" * 28)

    # Load researcher seed content if available
    seed_posts, target_entity = _load_seed_file()
    if seed_posts:
        load_seed_content(seed_posts, target_entity=target_entity)
        print(f"  Seed content loaded into study template for style grounding.")
    elif active_study.ACCEPTS_SEED_CONTENT:
        print(f"  [info] No seed content found. Visit /researcher/setup?key={Config.RESEARCHER_KEY}")
        print(f"         to upload real posts and ground the simulation in your data.")

    if Config.LLM_PROVIDER == 'groq' and not Config.GROQ_API_KEY:
        print("\nERROR: GROQ_API_KEY not set.")
        print("  1. Get free key at console.groq.com")
        print("  2. Add to .env: GROQ_API_KEY=your_key_here")
        sys.exit(1)

    with app.app_context():
        for condition, bias in conditions:
            try:
                run_and_save(condition, bias,
                             seed_posts=seed_posts,
                             target_entity=target_entity)
                print(f"  OK: {condition}/{bias}")
            except Exception as e:
                print(f"  FAILED: {condition}/{bias}: {e}")
                import traceback; traceback.print_exc()

    print("\n" + "="*55)
    print("  Done! Start the app with: python app.py")
    print("  Visit: http://localhost:5000")
    print("="*55)
