# researcher_routes.py
# All routes for the researcher-facing platform.
# Mounted under /researcher/ prefix in app.py.

from flask import Blueprint, render_template, request, jsonify, session, redirect, url_for, Response
from models import db, Participant, SimulationRun, BotPost, UserInteraction, UserPost, StudyConfig
from config import Config
from datetime import datetime
import json, os, threading, traceback, csv, io, random

researcher = Blueprint('researcher', __name__)

# ── Auth helpers ──────────────────────────────────────────────────

def researcher_logged_in():
    return session.get('researcher_authed') is True

def require_researcher(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if not researcher_logged_in():
            return redirect('/researcher/login')
        return f(*args, **kwargs)
    return decorated


# ── Pages ─────────────────────────────────────────────────────────

@researcher.route('/login')
def login_page():
    if researcher_logged_in():
        return redirect('/researcher/dashboard')
    return render_template('researcher_login.html')

@researcher.route('/logout')
def logout():
    session.pop('researcher_authed', None)
    return redirect('/researcher/login')

@researcher.route('/dashboard')
@require_researcher
def dashboard():
    return render_template('researcher_dashboard.html')

@researcher.route('/new-study')
@require_researcher
def new_study():
    return render_template('researcher_new_study.html')

@researcher.route('/study/<int:study_id>')
@require_researcher
def study_detail(study_id):
    study = StudyConfig.query.get_or_404(study_id)
    return render_template('researcher_study_detail.html', study=study)


# ── Auth API ──────────────────────────────────────────────────────

@researcher.route('/api/login', methods=['POST'])
def api_login():
    key = (request.json or {}).get('key', '')
    if key == Config.RESEARCHER_KEY:
        session['researcher_authed'] = True
        return jsonify({'ok': True})
    return jsonify({'ok': False}), 401


# ── Studies API ───────────────────────────────────────────────────

@researcher.route('/api/studies')
@require_researcher
def api_studies():
    studies = StudyConfig.query.order_by(StudyConfig.created_at.desc()).all()
    total_participants = Participant.query.count()
    return jsonify({
        'studies': [_study_summary(s) for s in studies],
        'total_participants': total_participants,
    })


@researcher.route('/api/create-study', methods=['POST'])
@require_researcher
def api_create_study():
    data = request.json or {}
    study_type = data.get('study_type', 'polarization')

    # Validate
    from studies import REGISTRY
    if study_type not in REGISTRY:
        return jsonify({'error': f'Unknown study type: {study_type}'}), 400

    seed_posts = data.get('seed_posts', [])

    study = StudyConfig(
        study_type      = study_type,
        study_name      = data.get('study_name') or None,
        target_entity   = data.get('target_entity') or None,
        n_agents        = int(data.get('n_agents', 10)),
        n_iterations    = int(data.get('n_iterations', 5)),
        use_personality = bool(data.get('use_personality', True)),
        use_memory      = bool(data.get('use_memory', True)),
        use_emotion     = bool(data.get('use_emotion', True)),
        use_bias        = bool(data.get('use_bias', True)),
        use_controller  = bool(data.get('use_controller', True)),
        seed_posts_json = json.dumps(seed_posts),
        status          = 'configured',
        status_message  = 'Study created. Click Run Simulation to generate the participant platform.',
    )
    db.session.add(study)
    db.session.commit()

    # Auto-start simulation in background
    _start_simulation_thread(study.id)

    return jsonify({'study_id': study.id, 'status': 'running'})


@researcher.route('/api/run-simulation/<int:study_id>', methods=['POST'])
@require_researcher
def api_run_simulation(study_id):
    study = StudyConfig.query.get_or_404(study_id)
    if study.status == 'running':
        return jsonify({'ok': False, 'error': 'Already running'})
    study.status = 'running'
    study.status_message = 'Starting simulation...'
    db.session.commit()
    _start_simulation_thread(study_id)
    return jsonify({'ok': True})


@researcher.route('/api/study-status/<int:study_id>')
def api_study_status(study_id):
    study = StudyConfig.query.get(study_id)
    if not study:
        return jsonify({'error': 'Not found'}), 404
    return jsonify({
        'status':         study.status,
        'status_message': study.status_message,
        'progress':       _estimate_progress(study),
        'participant_link': study.participant_link,
    })


@researcher.route('/api/study-detail/<int:study_id>')
@require_researcher
def api_study_detail(study_id):
    study = StudyConfig.query.get_or_404(study_id)
    participants = Participant.query.filter_by(study_config_id=study_id).all()

    from studies import get_study
    tmpl = get_study(study.study_type)

    # Build participant data with opinion shift
    ps_data = []
    for p in participants:
        pre  = p.get_pre_survey()  if hasattr(p, 'get_pre_survey')  else {}
        post_raw = p.get_post_survey() if hasattr(p, 'get_post_survey') else {}
        post = post_raw if isinstance(post_raw, dict) else {}

        # Calculate opinion shift: average of matching pre/post question scores
        shift = _calc_opinion_shift(pre, post)

        interactions = UserInteraction.query.filter_by(participant_session=p.session_id).all()
        likes    = sum(1 for i in interactions if i.interaction_type == 'like')
        comments = sum(1 for i in interactions if i.interaction_type == 'comment')
        reposts  = sum(1 for i in interactions if i.interaction_type == 'repost')
        follows  = sum(1 for i in interactions if i.interaction_type == 'follow')

        dur = None
        if p.interaction_start and p.interaction_end:
            dur = (p.interaction_end - p.interaction_start).total_seconds() / 60

        ps_data.append({
            'session_id':       p.session_id,
            'condition':        p.condition,
            'bias':             p.recommendation_bias,
            'age_group':        p.age_group,
            'gender':           p.gender,
            'pre_survey':       bool(pre),
            'post_survey':      bool(post),
            'post_survey_data': post,
            'opinion_shift':    shift,
            'interaction_count': len(interactions),
            'likes':    likes,
            'comments': comments,
            'reposts':  reposts,
            'follows':  follows,
            'duration_minutes': dur,
        })

    # Platform experience labels from study template
    pexp_labels = {id_: text for id_, text in tmpl.post_survey_platform_exp_questions()}

    return jsonify({
        'id':             study.id,
        'study_type':     study.study_type,
        'study_name':     study.study_name,
        'target_entity':  study.target_entity,
        'n_agents':       study.n_agents,
        'n_iterations':   study.n_iterations,
        'use_personality': study.use_personality,
        'use_memory':     study.use_memory,
        'use_emotion':    study.use_emotion,
        'use_bias':       study.use_bias,
        'use_controller': study.use_controller,
        'seed_count':     len(study.get_seed_posts()),
        'status':         study.status,
        'status_message': study.status_message,
        'progress':       _estimate_progress(study),
        'participant_link': study.participant_link,
        'created_at':     study.created_at.isoformat(),
        'participants':   ps_data,
        'platform_exp_labels': pexp_labels,
    })


# ── Export ────────────────────────────────────────────────────────

@researcher.route('/api/export-csv/<int:study_id>')
@require_researcher
def api_export_csv(study_id):
    study = StudyConfig.query.get_or_404(study_id)
    participants = Participant.query.filter_by(study_config_id=study_id).all()

    output = io.StringIO()
    writer = csv.writer(output)

    # Header
    writer.writerow([
        'session_id', 'condition', 'recommendation_bias',
        'age_group', 'gender', 'education', 'social_media_hours',
        'opinion_shift', 'interaction_count', 'likes', 'comments', 'reposts', 'follows',
        'duration_minutes', 'study_type', 'study_name', 'target_entity',
    ])

    for p in participants:
        pre  = p.get_pre_survey()  if hasattr(p, 'get_pre_survey')  else {}
        post = p.get_post_survey() if hasattr(p, 'get_post_survey') else {}
        if isinstance(post, str):
            try: post = json.loads(post)
            except: post = {}
        shift = _calc_opinion_shift(pre, post)

        interactions = UserInteraction.query.filter_by(participant_session=p.session_id).all()
        likes    = sum(1 for i in interactions if i.interaction_type == 'like')
        comments = sum(1 for i in interactions if i.interaction_type == 'comment')
        reposts  = sum(1 for i in interactions if i.interaction_type == 'repost')
        follows  = sum(1 for i in interactions if i.interaction_type == 'follow')

        dur = None
        if p.interaction_start and p.interaction_end:
            dur = round((p.interaction_end - p.interaction_start).total_seconds() / 60, 2)

        writer.writerow([
            p.session_id, p.condition, p.recommendation_bias,
            p.age_group, p.gender, p.education, p.social_media_hours,
            shift, len(interactions), likes, comments, reposts, follows,
            dur, study.study_type, study.study_name, study.target_entity,
        ])

    output.seek(0)
    filename = f"pollab_study_{study_id}_{study.study_type}.csv"
    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': f'attachment;filename={filename}'}
    )


@researcher.route('/api/export-json/<int:study_id>')
@require_researcher
def api_export_json(study_id):
    study = StudyConfig.query.get_or_404(study_id)
    participants = Participant.query.filter_by(study_config_id=study_id).all()
    data = []
    for p in participants:
        interactions = UserInteraction.query.filter_by(participant_session=p.session_id).all()
        user_posts   = UserPost.query.filter_by(participant_session=p.session_id).all()
        pre  = p.get_pre_survey()  if hasattr(p, 'get_pre_survey')  else {}
        post = p.get_post_survey() if hasattr(p, 'get_post_survey') else {}
        data.append({
            'session_id':          p.session_id,
            'condition':           p.condition,
            'recommendation_bias': p.recommendation_bias,
            'age_group':           p.age_group,
            'gender':              p.gender,
            'education':           p.education,
            'social_media_hours':  p.social_media_hours,
            'pre_survey':          pre,
            'post_survey':         post,
            'opinion_shift':       _calc_opinion_shift(pre, post),
            'interaction_start':   p.interaction_start.isoformat() if p.interaction_start else None,
            'interaction_end':     p.interaction_end.isoformat()   if p.interaction_end   else None,
            'interactions': [{
                'type':      i.interaction_type,
                'post_id':   i.post_id,
                'content':   i.content,
                'timestamp': i.timestamp.isoformat(),
            } for i in interactions],
            'user_posts': [{
                'content':   up.content,
                'timestamp': up.timestamp.isoformat(),
            } for up in user_posts],
        })
    filename = f"pollab_study_{study_id}_{study.study_type}.json"
    return Response(
        json.dumps({'study': {
            'id': study.id, 'type': study.study_type,
            'name': study.study_name, 'target_entity': study.target_entity,
        }, 'participants': data}, indent=2),
        mimetype='application/json',
        headers={'Content-Disposition': f'attachment;filename={filename}'}
    )


@researcher.route('/api/export-bot-content/<int:study_id>')
@require_researcher
def api_export_bot_content(study_id):
    """
    Exports every bot-generated post/comment for this study as JSON, split
    clearly into synthetic (LLM-generated) vs real (researcher-uploaded seed
    content that was injected directly into the feed).

    This is the piece that was missing before: participant survey/interaction
    data was exportable, but the actual bot-authored text (needed for RQ1
    Self-BLEU/fidelity comparison and RQ2 TSTR classifier training) was not.

    Each post includes a `label`, reverse-mapped from its stance back to the
    study's own vocabulary (e.g. hate/counter/neutral for Hate Speech,
    false/correction/neutral for Misinformation) so this file can be fed
    straight into a training script without any manual relabeling.
    """
    study = StudyConfig.query.get_or_404(study_id)
    sim_runs = SimulationRun.query.filter_by(study_config_id=study_id).all()
    sim_run_ids = [sr.id for sr in sim_runs]
    run_lookup = {sr.id: sr for sr in sim_runs}

    # Reverses the STANCE_MAP used at seed-injection time (see
    # _run_simulation_for_study), so exported posts carry the same
    # vocabulary the researcher originally uploaded, not just pro/contra/neutral.
    REVERSE_LABEL_MAP = {
        'hate_speech':        {'pro': 'hate',     'contra': 'counter',    'neutral': 'neutral'},
        'misinformation':     {'pro': 'false',    'contra': 'correction', 'neutral': 'neutral'},
        'sentiment_analysis': {'pro': 'positive', 'contra': 'negative',   'neutral': 'neutral'},
        'polarization':       {'pro': 'pro',      'contra': 'contra',     'neutral': 'neutral'},
        'moral_contagion':    {'pro': 'pro',      'contra': 'contra',     'neutral': 'neutral'},
    }
    label_map = REVERSE_LABEL_MAP.get(study.study_type, {'pro': 'pro', 'contra': 'contra', 'neutral': 'neutral'})

    if not sim_run_ids:
        posts = []
    else:
        posts = BotPost.query.filter(BotPost.simulation_run_id.in_(sim_run_ids)).all()

    # Build an agent_id -> opinion lookup per simulation run, so we can
    # derive each COMMENTING agent's own stance/label. The comment dict
    # itself (see simulation/engine.py's _apply_interaction) only stores
    # author_id/author_username/content -- not opinion -- since it's built
    # during the interaction loop, not the post-creation loop.
    opinion_lookup_by_run = {}
    for sr in sim_runs:
        state = sr.get_state()
        opinion_lookup_by_run[sr.id] = {
            a['id']: a.get('opinion', 0.0) for a in state.get('agents', [])
        }

    def _stance_from_opinion(opinion):
        if opinion > 0.1:
            return 'pro'
        elif opinion < -0.1:
            return 'contra'
        return 'neutral'

    synthetic_posts, real_seed_posts = [], []
    skipped_comments = 0
    for bp in posts:
        sr = run_lookup.get(bp.simulation_run_id)
        entry = {
            'content':          bp.content,
            'stance':           bp.author_stance,
            'label':            label_map.get(bp.author_stance, bp.author_stance),
            'opinion':          bp.author_opinion,
            'is_influencer':    bp.author_is_influencer,
            'content_type':     'post',
            'condition':        sr.condition if sr else None,
            'bias':             sr.bias if sr else None,
            'timestamp':        bp.timestamp.isoformat() if bp.timestamp else None,
        }
        is_seed = bool(bp.author_id and bp.author_id.startswith('seed_'))
        if is_seed:
            real_seed_posts.append(entry)
        else:
            synthetic_posts.append(entry)

        # Comments come from two different code paths with two different
        # shapes, and conflating them was the actual bug:
        #   1. Engine-generated bot-to-bot comments (pre-simulation phase,
        #      simulation/engine.py) DO carry 'author_id', matching the
        #      agent_id -> opinion lookup built above.
        #   2. Participant-interaction-triggered bot replies (routes.py's
        #      deliver_due_replies) carry 'author_opinion' EMBEDDED
        #      DIRECTLY in the dict, but have NO 'author_id' key at all --
        #      looking those up by id always missed, silently defaulting
        #      every one of them to opinion=0.0 (neutral), which is what
        #      collapsed the label distribution almost entirely into
        #      'not_misinformation'.
        # Fix: prefer the embedded opinion when present, fall back to the
        # id lookup, and if NEITHER source resolves, skip the comment
        # entirely rather than injecting a confidently-wrong label.
        opinion_lookup = opinion_lookup_by_run.get(bp.simulation_run_id, {})
        for c in bp.get_comments():
            if 'author_opinion' in c and c['author_opinion'] is not None:
                commenter_opinion = c['author_opinion']
            else:
                commenter_id = c.get('author_id')
                if commenter_id is None or commenter_id not in opinion_lookup:
                    skipped_comments += 1
                    continue  # can't determine a real label -- exclude, don't guess
                commenter_opinion = opinion_lookup[commenter_id]

            commenter_stance = _stance_from_opinion(commenter_opinion)
            synthetic_posts.append({
                'content':        c.get('content', ''),
                'stance':         commenter_stance,
                'label':          label_map.get(commenter_stance, commenter_stance),
                'opinion':        commenter_opinion,
                'is_influencer':  False,
                'content_type':   'comment',
                'condition':      sr.condition if sr else None,
                'bias':           sr.bias if sr else None,
                'timestamp':      None,
            })

    csv_format = request.args.get('format', 'json').lower() == 'csv'

    if csv_format:
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['content', 'label', 'source', 'content_type', 'stance', 'opinion', 'condition', 'bias', 'timestamp'])
        for entry in synthetic_posts:
            if not entry['content']:
                continue
            writer.writerow([entry['content'], entry['label'], 'synthetic', entry.get('content_type', 'post'),
                              entry['stance'], entry['opinion'], entry['condition'], entry['bias'], entry['timestamp']])
        for entry in real_seed_posts:
            if not entry['content']:
                continue
            writer.writerow([entry['content'], entry['label'], 'real_seed', entry.get('content_type', 'post'),
                              entry['stance'], entry['opinion'], entry['condition'], entry['bias'], entry['timestamp']])
        filename = f"pollab_study_{study_id}_{study.study_type}_bot_content.csv"
        return Response(
            output.getvalue(),
            mimetype='text/csv',
            headers={'Content-Disposition': f'attachment;filename={filename}'}
        )

    filename = f"pollab_study_{study_id}_{study.study_type}_bot_content.json"
    return Response(
        json.dumps({
            'study': {'id': study.id, 'type': study.study_type, 'name': study.study_name},
            'synthetic_posts': synthetic_posts,
            'real_seed_posts': real_seed_posts,
            'counts': {
                'synthetic': len(synthetic_posts),
                'real_seed': len(real_seed_posts),
                'synthetic_posts_only': sum(1 for e in synthetic_posts if e.get('content_type') == 'post'),
                'synthetic_comments_only': sum(1 for e in synthetic_posts if e.get('content_type') == 'comment'),
                'comments_skipped_unresolvable_label': skipped_comments,
            },
        }, indent=2),
        mimetype='application/json',
        headers={'Content-Disposition': f'attachment;filename={filename}'}
    )


# ── Simulation runner ─────────────────────────────────────────────

def _start_simulation_thread(study_id):
    """Run simulation in background thread so browser doesn't block."""
    from flask import current_app
    app = current_app._get_current_object()

    def run():
        with app.app_context():
            study = StudyConfig.query.get(study_id)
            if not study:
                return
            try:
                study.status = 'running'
                study.status_message = 'Initializing agents...'
                db.session.commit()

                _run_simulation_for_study(study)

                study.status         = 'ready'
                study.status_message = 'Simulation complete. Platform ready for participants.'
                study.completed_at   = datetime.utcnow()
                study.participant_link = f'/?study={study.id}'  # unique per study — see routes.py index()
                db.session.commit()

            except Exception as e:
                study.status         = 'failed'
                study.status_message = str(e)[:500]
                db.session.commit()
                traceback.print_exc()

    t = threading.Thread(target=run, daemon=True)
    t.start()


def _run_simulation_for_study(study):
    """
    Runs the full pre-simulation for a study config:
    applies config overrides, loads seed content, runs all 6 conditions.
    """
    import os as _os

    # Apply study settings to Config flags
    Config.N_AGENTS                 = study.n_agents
    Config.N_ITERATIONS             = study.n_iterations
    Config.USE_PERSONALITY_MODULE   = study.use_personality
    Config.USE_MEMORY_MODULE        = study.use_memory or study.use_emotion
    Config.USE_EMOTION_MODULE       = study.use_emotion
    Config.USE_BIAS_MODULE          = study.use_bias
    Config.USE_BEHAVIOR_CONTROLLER  = study.use_controller
    Config.ACTIVE_STUDY             = study.study_type

    # Load seed content into study template
    seed_posts = study.get_seed_posts()
    from studies import load_seed_content, get_study

    # Update active study singleton to match FIRST — load_seed_content
    # branches on active_study.STUDY_ID, so this must happen before
    # calling it, or it'll silently no-op and target_entity never gets set.
    import studies as _studies
    _studies.active_study = get_study(study.study_type)

    load_seed_content(seed_posts, target_entity=study.target_entity)

    study.status_message = f'Running simulation ({study.n_agents} agents, {study.n_iterations} iterations)...'
    db.session.commit()

    # Import simulation components
    from agents.population     import initialize_agent_population
    from network.social_network import SocialNetwork
    from simulation.engine      import SimulationEngine
    from agents.llm_service     import clear_cache
    from models                 import SimulationRun

    conditions = [
        ('polarized', 'pro'), ('polarized', 'neutral'), ('polarized', 'contra'),
        ('moderate',  'pro'), ('moderate',  'neutral'), ('moderate',  'contra'),
    ]

    for idx, (condition, bias) in enumerate(conditions):
        study.status_message = f'Condition {idx+1}/6: {condition}/{bias}...'
        db.session.commit()

        agents = initialize_agent_population(
            condition=condition,
            generate_profiles=True,
            use_personality_module = study.use_personality,
            use_memory_module      = study.use_memory or study.use_emotion,
            use_bias_module        = study.use_bias,
        )

        network = SocialNetwork(agents)
        engine  = SimulationEngine(agents, network)

        for iteration in range(study.n_iterations):
            engine.step(iteration)

        # Save simulation run — capture the engine's actual state, which
        # includes every message (post) it generated during the loop above.
        state = engine.get_simulation_state()
        sim_run = SimulationRun(
            condition  = condition,
            bias       = bias,
            study_config_id = study.id,
            state_json = json.dumps(state)
        )
        db.session.add(sim_run)
        db.session.flush()

        # Save bot posts — read from state['messages'], which is what
        # engine.step() actually populates (see simulation/engine.py's
        # self.all_messages). The previous version of this loop read from
        # agent.posts instead, an attribute that is never assigned anywhere
        # in the codebase, so it always iterated zero times: every
        # simulation launched from the dashboard silently saved NO real
        # bot-generated posts at all, only injected seed content (below)
        # ever made it into the database. This matches the same working
        # pattern run_simulation.py's CLI entrypoint already used.
        import uuid as _post_uuid
        saved = 0
        agents_by_id = {a['id']: a for a in state.get('agents', [])}
        for msg in state.get('messages', []):
            author = agents_by_id.get(msg.get('author_id'), {})
            bp = BotPost(
                id                   = msg.get('id') or str(_post_uuid.uuid4()),
                simulation_run_id    = sim_run.id,
                author_id            = msg.get('author_id', ''),
                author_username      = msg.get('author_username', ''),
                author_opinion       = msg.get('author_opinion', 0.0),
                author_stance        = msg.get('author_stance', 'neutral'),
                author_is_influencer = msg.get('author_is_influencer', False),
                author_personality   = author.get('personality', ''),
                author_biography     = author.get('biography', ''),
                content              = msg.get('content', ''),
                timestamp            = datetime.utcnow(),
                iteration            = msg.get('iteration', 0),
                likes    = msg.get('likes', 0),
                comments = msg.get('comments', 0),
                reposts  = msg.get('reposts', 0),
                comment_list_json = json.dumps(msg.get('comment_list', [])),
            )
            db.session.add(bp)
            saved += 1

        # Inject researcher seed posts
        if seed_posts:
            import uuid as _uuid
            from agents.agent import _NameRegistry

            # Maps each study's content-type label to the generic pro/contra/
            # neutral vocabulary the recommender actually filters on
            # (network/recommender.py only checks author_stance == 'pro'/'contra').
            # Without this mapping, seed posts were being scored as neither —
            # meaning the Pro/Neutral/Contra feed-bias condition had NO effect
            # on how often seed content was shown.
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
                """Same first/surname handle style as real bot agents, so
                seed posts are indistinguishable from generated ones —
                participants should never be able to spot injected content."""
                first, last = _NameRegistry.get_unique_name()
                style = random.random()
                if style < 0.5:
                    return f"{first}{last}"
                elif style < 0.8:
                    return f"{first}.{last}"
                return f"{first}{last}{random.randint(1, 999)}"

            for sp in seed_posts:
                content = (sp.get('content') or '').strip()
                if not content:
                    continue
                ptype   = sp.get('type', 'neutral')
                stance  = STANCE_MAP.get(ptype, 'neutral')
                opinion = OPINION_MAP.get(ptype, 0.0)
                db.session.add(BotPost(
                    id=str(_uuid.uuid4()),
                    simulation_run_id    = sim_run.id,
                    author_id            = 'seed_' + ptype,
                    author_username      = _seed_username(),
                    author_opinion       = opinion,
                    author_stance        = stance,
                    author_is_influencer = False,
                    author_personality   = '',
                    author_biography     = '',
                    content              = content,
                    timestamp            = datetime.utcnow(),
                    iteration            = 0,
                    likes=0, comments=0, reposts=0,
                    comment_list_json='[]',
                ))

        db.session.commit()
        clear_cache()


def _estimate_progress(study):
    """Rough progress estimate while simulation is running."""
    if study.status == 'ready':   return 100
    if study.status == 'failed':  return 0
    if study.status != 'running': return 0
    msg = study.status_message or ''
    # Parse "Condition X/6"
    import re
    m = re.search(r'Condition (\d+)/6', msg)
    if m:
        return int(int(m.group(1)) / 6 * 90)
    if 'Initializing' in msg: return 5
    return 10


def _study_summary(study):
    return {
        'id':            study.id,
        'study_type':    study.study_type,
        'study_name':    study.study_name,
        'target_entity': study.target_entity,
        'n_agents':      study.n_agents,
        'n_iterations':  study.n_iterations,
        'status':        study.status,
        'participant_link': study.participant_link,
        'participant_count': Participant.query.filter_by(study_config_id=study.id).count(),
        'created_at':    study.created_at.isoformat(),
    }


def _calc_opinion_shift(pre, post):
    """
    Calculate mean opinion shift across matching pre/post survey items.
    Pre keys: q1..q10 | Post keys: pq1..pq10
    """
    if not pre or not post:
        return None
    ubi = post.get('ubi', {})
    shifts = []
    for i in range(1, 11):
        pre_key  = f'q{i}'
        post_key = f'pq{i}'
        pre_val  = pre.get(pre_key)
        post_val = ubi.get(post_key)
        if pre_val is not None and post_val is not None:
            try:
                shifts.append(float(post_val) - float(pre_val))
            except:
                pass
    return round(sum(shifts) / len(shifts), 3) if shifts else None
