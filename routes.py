# routes.py
from flask import Blueprint, render_template, request, jsonify, session, redirect, url_for
from models import db, Participant, SimulationRun, BotPost, UserInteraction, UserPost, PendingBotReply
from config import Config
from datetime import datetime, timedelta
import json, uuid, random, os

main = Blueprint('main', __name__)

# ── helpers ──────────────────────────────────────────────────────

def get_participant():
    sid = session.get('participant_id')
    if not sid: return None
    return Participant.query.filter_by(session_id=sid).first()

def get_active_study_for_session():
    """
    Resolves which study template to use for the current visitor.
    Prefers the study they arrived via (session['study_type'], set by
    index() from ?study=<id> in their participant link). Falls back to
    the global Config.ACTIVE_STUDY for the no-dashboard CLI workflow
    (run_simulation.py run directly, no StudyConfig row involved).
    """
    from studies import get_study
    return get_study(session.get('study_type'))

def get_sim_run(participant):
    q = SimulationRun.query.filter_by(
        condition=participant.condition,
        bias=participant.recommendation_bias
    )
    # Scope to this participant's specific study when known. Without this,
    # two studies sharing the same condition/bias combination would collide —
    # whichever SimulationRun was created most recently would silently win
    # for everyone, regardless of which study a participant actually joined.
    if participant.study_config_id:
        q = q.filter_by(study_config_id=participant.study_config_id)
    return q.order_by(SimulationRun.created_at.desc()).first()


def schedule_bot_replies(participant, target_type, target_id, content,
                          max_replies=2, parent_comment_id=None,
                          replying_to_username=None):
    """
    Schedules bot replies into a thread the participant just engaged
    with (a new post, or a comment on a bot's post / their own post).

    Two things make this read as an actual back-and-forth instead of a
    flat list of one-liners aimed only at the participant:

    1. Selection deliberately draws from BOTH stances when possible
       (one agent leaning toward each side of the opinion spectrum)
       rather than a single random sample, so a thread reliably shows
       more than one point of view instead of either silence or a
       one-sided pile-on.
    2. The pause before a reply appears is short (a handful of
       seconds), not the multi-minute delay real async social media
       has — appropriate for someone actively reading the feed right
       now rather than checking back later.

    parent_comment_id / replying_to_username let this same function
    schedule a reply to a *specific comment* in the thread (used for
    bot-to-bot follow-ups) rather than always replying to the root
    post/comment.
    """
    sim_run = get_sim_run(participant)
    if not sim_run:
        return
    state = sim_run.get_state()
    agents_data = state.get('agents', [])
    if not agents_data:
        return

    if replying_to_username is None:
        replying_to_username = getattr(participant, 'display_name', None) or 'You'

    n = random.randint(1, max_replies)
    bias = getattr(participant, 'recommendation_bias', 'neutral') if participant else 'neutral'

    # Assess the sentiment/tone of the participant's content so we can
    # pick bots that genuinely agree or disagree with it.
    # Positive score = confrontational/opinionated content
    # Negative score = calm/agreeable content
    from agents.llm_service import assess_message_opinion
    content_score = assess_message_opinion(f"reply-select-{target_id}", content)

    # Bots that would AGREE with this content: similar opinion direction
    # Bots that would DISAGREE: opposite opinion direction
    agreeing_pool    = [a for a in agents_data
                        if (a.get('opinion', 0) * content_score) >= 0]
    disagreeing_pool = [a for a in agents_data
                        if (a.get('opinion', 0) * content_score) < 0]

    # Fallback if pools are empty
    if not agreeing_pool:    agreeing_pool    = agents_data
    if not disagreeing_pool: disagreeing_pool = agents_data

    # pro   → bots mostly AGREE with participant (supportive feed)
    # contra → bots mostly DISAGREE (challenging feed)
    # neutral → balanced mix
    if bias == 'pro':
        pools   = [agreeing_pool,    disagreeing_pool]
        weights = [0.80,             0.20]
    elif bias == 'contra':
        pools   = [disagreeing_pool, agreeing_pool]
        weights = [0.80,             0.20]
    else:
        pools   = [agreeing_pool,    disagreeing_pool]
        weights = [0.50,             0.50]

    chosen = []
    for _ in range(n):
        pool = random.choices(pools, weights=weights, k=1)[0]
        already_ids = {a.get('id') for a in chosen}
        candidates  = [a for a in pool if a.get('id') not in already_ids]
        if not candidates:
            candidates = [a for a in agents_data if a.get('id') not in already_ids]
        if candidates:
            chosen.append(random.choice(candidates))

    now = datetime.utcnow()
    for i, a in enumerate(chosen):
        delay_seconds = random.randint(20, 60) + i * random.randint(15, 30)
        db.session.add(PendingBotReply(
            target_type=target_type,
            target_id=str(target_id),
            parent_comment_id=parent_comment_id,
            replying_to_username=replying_to_username,
            agent_id=a.get('id', ''),
            agent_username=a.get('username', 'User'),
            agent_opinion=a.get('opinion', 0.0),
            agent_personality=a.get('personality', ''),
            agent_biography=a.get('biography', ''),
            source_content=content,
            due_at=now + timedelta(seconds=delay_seconds),
        ))
    db.session.commit()


def _schedule_bot_to_bot_followup(participant, target_type, target_id, new_comment, sim_run):
    """
    Gives a second bot a chance to jump into the thread by replying to
    the comment that was just posted (rather than to the participant),
    which is what actually produces a visible thread of disagreement
    instead of N separate replies that all dead-end at the root post.

    Picks an agent whose opinion leans the opposite way from whoever
    just commented when possible, so the follow-up reads as a genuine
    counterpoint rather than another voice repeating the same view.
    Only fires probabilistically so threads don't endlessly chain.
    """
    if random.random() > 0.55:
        return
    state = sim_run.get_state()
    agents_data = state.get('agents', [])
    if not agents_data:
        return

    commenter_opinion = new_comment.get('author_opinion', 0.0)
    opposite_pool = [a for a in agents_data
                     if a.get('username') != new_comment.get('author_username')
                     and a.get('opinion', 0) * commenter_opinion < 0]
    pool = opposite_pool or [a for a in agents_data
                              if a.get('username') != new_comment.get('author_username')]
    if not pool:
        return
    agent = random.choice(pool)

    now = datetime.utcnow()
    db.session.add(PendingBotReply(
        target_type=target_type,
        target_id=str(target_id),
        parent_comment_id=new_comment['id'],
        replying_to_username=new_comment.get('author_username', 'User'),
        agent_id=agent.get('id', ''),
        agent_username=agent.get('username', 'User'),
        agent_opinion=agent.get('opinion', 0.0),
        agent_personality=agent.get('personality', ''),
        agent_biography=agent.get('biography', ''),
        source_content=new_comment.get('content', ''),
        due_at=now + timedelta(seconds=random.randint(30, 90)),
    ))
    db.session.commit()


def deliver_due_replies(target_type, target_id):
    """
    Generates text for, and attaches to the target post, any scheduled
    bot replies whose pause has elapsed. Called lazily whenever the
    relevant post is fetched, so reply text is only generated once it's
    actually about to be shown.

    Each delivered reply that targets a comment (not the root) carries
    author_opinion on the stored comment, and has a chance to trigger a
    further bot-to-bot follow-up — this chaining is what turns a single
    participant action into a visible multi-voice thread.
    """
    from agents.llm_service import generate_comment, assess_message_opinion

    due = PendingBotReply.query.filter_by(
        target_type=target_type, target_id=str(target_id), delivered=False
    ).filter(PendingBotReply.due_at <= datetime.utcnow()).all()
    if not due:
        return

    if target_type == 'bot_post':
        target = BotPost.query.get(target_id)
    else:
        target = UserPost.query.get(target_id)
    if not target:
        for r in due:
            r.delivered = True
        db.session.commit()
        return

    class _StubAgent:
        pass

    sim_run = None

    for r in due:
        source_text = r.source_content or ''
        pi_val = assess_message_opinion(
            f"thread-{target_type}-{target_id}-{r.id}", source_text
        )
        agree = (pi_val * r.agent_opinion) >= 0
        stub = _StubAgent()
        stub.username = r.agent_username
        stub.opinion = r.agent_opinion
        stub.personality = r.agent_personality
        stub.personality_profile = None
        stub.memory_store = None
        stub.get_relationship_context = lambda *a, **k: None

        text = generate_comment(
            stub, source_text, r.replying_to_username or 'You', agree
        )
        if text:
            new_comment = {
                'author_username': r.agent_username,
                'author_opinion': r.agent_opinion,
                'content': text,
                'timestamp': datetime.utcnow().isoformat(),
                'likes': 0,
                'parent_comment_id': r.parent_comment_id,
            }
            target.add_comment(new_comment)
            if target_type == 'bot_post':
                target.comments = (target.comments or 0) + 1

            # Give another bot a chance to jump into this thread and
            # reply to what was just said, building an actual back-and-forth.
            if sim_run is None:
                from flask import session as _session
                participant = Participant.query.filter_by(
                    session_id=_session.get('participant_id')
                ).first()
                sim_run = get_sim_run(participant) if participant else None
            if sim_run:
                _schedule_bot_to_bot_followup(None, target_type, target_id, new_comment, sim_run)
        r.delivered = True

    db.session.commit()




def format_post(post, participant):
    """
    Format a bot post for the frontend.
    NOTE: author_stance is NOT included — participants should not see
    whether an agent is pro or contra. This preserves ecological validity.
    """
    deliver_due_replies('bot_post', post.id)

    liked = UserInteraction.query.filter_by(
        participant_session=participant.session_id,
        post_id=post.id, interaction_type='like').first() is not None
    reposted = UserInteraction.query.filter_by(
        participant_session=participant.session_id,
        post_id=post.id, interaction_type='repost').first() is not None
    following = post.author_id in participant.get_following()

    return {
        'id': post.id,
        'author_id': post.author_id,
        'author': post.author_username,
        'author_is_influencer': post.author_is_influencer,  # blue tick only
        'author_biography': post.author_biography or '',
        'content': post.content,
        'likes': post.likes,
        'comments': post.comments,
        'reposts': post.reposts,
        'comment_list': post.get_comments()[:3],
        'liked': liked,
        'reposted': reposted,
        'following': following,
        'type': 'bot',
    }

# ── pages ─────────────────────────────────────────────────────────

@main.route('/')
def index():
    study_id = request.args.get('study', type=int)
    if study_id:
        from models import StudyConfig
        sc = StudyConfig.query.get(study_id)
        if sc:
            session['study_config_id'] = sc.id
            session['study_type']      = sc.study_type
    return render_template('index.html')

@main.route('/pre-survey', methods=['GET', 'POST'])
def pre_survey():
    if request.method == 'POST':
        data = request.json
        condition  = random.choice(['polarized', 'moderate'])
        bias       = random.choice(['pro', 'neutral', 'contra'])
        session_id = str(uuid.uuid4())
        raw_name = (data.get('display_name') or '').strip()
        display_name = raw_name if raw_name else 'You'
        p = Participant(
            session_id=session_id,
            condition=condition,
            recommendation_bias=bias,
            study_config_id=session.get('study_config_id'),
            study_type=session.get('study_type'),
            display_name=display_name,
            age_group=data.get('age_group'),
            gender=data.get('gender'),
            education=data.get('education'),
            social_media_hours=data.get('social_media_hours'),
            pre_survey=json.dumps(data.get('opinions', {}))
        )
        db.session.add(p)
        db.session.commit()
        session['participant_id'] = session_id
        return jsonify({'redirect': '/platform'})
    active_study = get_active_study_for_session()
    return render_template('pre_survey.html',
        study=active_study,
        pre_questions=active_study.pre_survey_questions(),
        topic_categories=active_study.INTEREST_CATEGORIES,
    )

@main.route('/platform')
def platform():
    p = get_participant()
    if not p: return redirect(url_for('main.pre_survey'))
    if not p.interaction_start:
        p.interaction_start = datetime.utcnow()
        db.session.commit()
    return render_template('platform.html', participant=p)

@main.route('/post-survey', methods=['GET', 'POST'])
def post_survey():
    if request.method == 'POST':
        p = get_participant()
        if p:
            p.post_survey = json.dumps(request.json)
            p.interaction_end = datetime.utcnow()
            db.session.commit()
        return jsonify({'redirect': '/debrief'})
    from studies import get_study
    p = get_participant()
    active_study = get_study(p.study_type if p else session.get('study_type'))
    return render_template('post_survey.html',
        study=active_study,
        post_questions=active_study.post_survey_ubi_questions(),
        platform_exp_questions=active_study.post_survey_platform_exp_questions(),
    )

@main.route('/debrief')
def debrief():
    return render_template('debrief.html')

@main.route('/my-profile')
def my_profile():
    p = get_participant()
    if not p: return redirect(url_for('main.pre_survey'))
    my_posts = UserPost.query.filter_by(
        participant_session=p.session_id
    ).order_by(UserPost.timestamp.desc()).all()
    following_count = len(p.get_following())
    return render_template('my_profile.html', participant=p,
                           posts=my_posts, following_count=following_count)


# ── API: feed ─────────────────────────────────────────────────────

@main.route('/api/feed')
def get_feed():
    p = get_participant()
    if not p: return jsonify({'error': 'No session'}), 401

    page     = int(request.args.get('page', 1))
    per_page = 15
    sim = get_sim_run(p)
    if not sim: return jsonify({'posts': [], 'has_more': False,
                                'message': 'No simulation data. Run run_simulation.py first.'})

    bias_cfg = Config.BIAS_OPTIONS.get(p.recommendation_bias, Config.BIAS_OPTIONS['neutral'])

    # Check if participant has interactions yet (dual recommendation system)
    # Equation 21 (default popularity) vs Equation 22 (collaborative)
    has_interactions = UserInteraction.query.filter_by(
        participant_session=p.session_id).first() is not None

    all_posts = BotPost.query.filter_by(simulation_run_id=sim.id).all()
    if not all_posts:
        return jsonify({'posts': [], 'has_more': False})

    max_pop = max((b.likes + 2*b.comments + 2*b.reposts for b in all_posts), default=1)

    scored = []
    for post in all_posts:
        if not has_interactions:
            # Equation 21: default popularity-based scoring
            # Sp(m) = lm + 2cm + 2rm  (no ideological factor yet)
            sp = (post.likes + 2*post.comments + 2*post.reposts) / max(max_pop, 1)
            rand = random.uniform(0, 0.3)
            score = 0.7 * sp + 0.3 * rand
        else:
            # Equation 22: collaborative scoring with bias
            sp_norm = (post.likes + 2*post.comments + 2*post.reposts) / max(max_pop, 1)
            # Use actual bot opinion score to determine alignment with bias
            # pro bias  → surface high-opinion (confrontational) bots more
            # contra    → surface low-opinion (agreeable) bots more
            # neutral   → no preference
            bot_opinion = post.author_opinion if hasattr(post, 'author_opinion') and post.author_opinion is not None else 0.0
            if bias_cfg['pro'] > 0.5:
                # pro bias — reward higher opinion scores
                bias_w = (bot_opinion + 1) / 2   # map -1..1 → 0..1
            elif bias_cfg['pro'] < 0.5:
                # contra bias — reward lower opinion scores
                bias_w = (1 - bot_opinion) / 2
            else:
                bias_w = 0.5
            rand  = random.uniform(0, 1)
            score = 0.6 * sp_norm + 0.2 * bias_w + 0.2 * rand

        scored.append((score, post))

    scored.sort(key=lambda x: x[0], reverse=True)
    sorted_posts = [p2 for _, p2 in scored]

    result = []
    # First page: prepend user's own posts
    if page == 1:
        my_posts = UserPost.query.filter_by(
            participant_session=p.session_id
        ).order_by(UserPost.timestamp.desc()).limit(5).all()
        for mp in my_posts:
            deliver_due_replies('user_post', mp.id)
            result.append({
                'id': str(mp.id),
                'author_id': 'me',
                'author': p.display_name or 'You',
                'author_is_influencer': False,
                'author_biography': '',
                'content': mp.content,
                'likes': mp.likes,
                'comments': len(mp.get_comments()),
                'reposts': 0,
                'comment_list': mp.get_comments()[:3],
                'liked': False,
                'reposted': False,
                'following': False,
                'type': 'user',
            })

    start = (page - 1) * per_page
    end   = start + per_page
    for post in sorted_posts[start:end]:
        result.append(format_post(post, p))

    return jsonify({'posts': result, 'has_more': end < len(sorted_posts)})

# ── API: search ───────────────────────────────────────────────────

@main.route('/api/search')
def search():
    p = get_participant()
    if not p: return jsonify({'error': 'No session'}), 401
    q = request.args.get('q', '').strip().lower()
    if not q: return jsonify({'posts': [], 'agents': []})

    sim = get_sim_run(p)
    if not sim: return jsonify({'posts': [], 'agents': []})

    all_posts = BotPost.query.filter_by(simulation_run_id=sim.id).all()
    matched_posts = [format_post(post, p) for post in all_posts
                     if q in post.content.lower()][:10]

    state = sim.get_state()
    following = p.get_following()
    matched_agents = [
        {
            'id': a['id'],
            'username': a['username'],
            'is_influencer': a['is_influencer'],
            'biography': a.get('biography', ''),
            'followers': a.get('followers', 0),
            'following': a['id'] in following,
        }
        for a in state.get('agents', [])
        if q in a['username'].lower() or q in a.get('biography', '').lower()
    ][:5]

    return jsonify({'posts': matched_posts, 'agents': matched_agents})

# ── API: agents list ──────────────────────────────────────────────

@main.route('/api/agents')
def get_agents():
    p = get_participant()
    if not p: return jsonify({'error': 'No session'}), 401
    sim = get_sim_run(p)
    if not sim: return jsonify({'agents': []})
    state = sim.get_state()
    following = p.get_following()
    return jsonify({'agents': [
        {
            'id': a['id'],
            'username': a['username'],
            'is_influencer': a['is_influencer'],
            'biography': a.get('biography', ''),
            'followers': a.get('followers', 0),
            'following': a['id'] in following,
        }
        for a in state.get('agents', [])
    ]})

# ── API: single agent ─────────────────────────────────────────────

@main.route('/api/agent/<agent_id>')
def get_agent(agent_id):
    p = get_participant()
    if not p: return jsonify({'error': 'No session'}), 401
    sim = get_sim_run(p)
    if not sim: return jsonify({'error': 'No sim'}), 404
    state = sim.get_state()
    agent = next((a for a in state.get('agents', []) if a['id'] == agent_id), None)
    if not agent: return jsonify({'error': 'Not found'}), 404
    posts = BotPost.query.filter_by(
        simulation_run_id=sim.id, author_id=agent_id
    ).order_by(BotPost.timestamp.desc()).limit(20).all()
    return jsonify({
        'agent': {**agent, 'is_following': agent_id in p.get_following()},
        'posts': [format_post(post, p) for post in posts]
    })

# ── API: follow / unfollow ────────────────────────────────────────

@main.route('/api/follow', methods=['POST'])
def follow_agent():
    p = get_participant()
    if not p: return jsonify({'error': 'No session'}), 401
    data     = request.json
    agent_id = data.get('agent_id')
    action   = data.get('action', 'follow')
    if action == 'follow':
        p.follow(agent_id)
    else:
        p.unfollow(agent_id)
    db.session.add(UserInteraction(
        participant_session=p.session_id,
        post_id=agent_id,
        interaction_type=action
    ))
    db.session.commit()
    return jsonify({'status': 'ok', 'now_following': agent_id in p.get_following()})

# ── API: interact with bot post ───────────────────────────────────

@main.route('/api/interact', methods=['POST'])
def interact():
    p = get_participant()
    if not p: return jsonify({'error': 'No session'}), 401
    data       = request.json
    post_id    = data.get('post_id')
    itype      = data.get('type')
    content    = data.get('content', '')
    post_type  = data.get('post_type', 'bot_post')  # 'bot_post' or 'user_post'
    parent_comment_id = data.get('parent_comment_id')  # which bubble you hit "Reply" on, if any

    if post_type == 'user_post':
        post = UserPost.query.get(post_id)
    else:
        post = BotPost.query.get(post_id)

    # Toggle for like / repost
    if itype in ('like', 'repost'):
        existing = UserInteraction.query.filter_by(
            participant_session=p.session_id,
            post_id=post_id,
            interaction_type=itype
        ).first()
        if existing:
            db.session.delete(existing)
            if post:
                if itype == 'like':   post.likes   = max(0, post.likes - 1)
                if itype == 'repost' and hasattr(post, 'reposts'):
                    post.reposts = max(0, post.reposts - 1)
            db.session.commit()
            return jsonify({'status': 'ok', 'active': False,
                            'likes': post.likes if post else 0,
                            'reposts': getattr(post, 'reposts', 0) if post else 0})

    # New interaction
    db.session.add(UserInteraction(
        participant_session=p.session_id,
        post_id=post_id,
        post_type=('user' if post_type == 'user_post' else 'bot'),
        interaction_type=itype,
        content=content
    ))
    if post:
        if itype == 'like':   post.likes   += 1
        if itype == 'repost' and hasattr(post, 'reposts'): post.reposts += 1
        if itype == 'comment' and content:
            if hasattr(post, 'comments'):
                post.comments += 1
            # Figure out whose bubble you're actually replying to, so the
            # right bot (not a random one) gets pinged back.
            replying_to_username = p.display_name or 'You'
            if parent_comment_id:
                for c in post.get_comments():
                    if c.get('id') == parent_comment_id:
                        replying_to_username = c.get('author_username', p.display_name or 'You')
                        break
            post.add_comment({
                'author_username': p.display_name or 'You',
                'content': content,
                'timestamp': datetime.utcnow().isoformat(),
                'likes': 0,
                'parent_comment_id': parent_comment_id,
            })
            schedule_bot_replies(p, post_type, post.id, content,
                                  max_replies=1 if p.condition == 'moderate' else 2,
                                  parent_comment_id=parent_comment_id,
                                  replying_to_username=replying_to_username)
    db.session.commit()
    return jsonify({
        'status': 'ok',
        'active': True,
        'likes': post.likes if post else 0,
        'comments': (post.comments if hasattr(post, 'comments') else len(post.get_comments())) if post else 0,
        'reposts': getattr(post, 'reposts', 0) if post else 0,
    })

# ── API: user writes a post ───────────────────────────────────────

@main.route('/api/post', methods=['POST'])
def user_post():
    p = get_participant()
    if not p: return jsonify({'error': 'No session'}), 401
    content = (request.json or {}).get('content', '').strip()
    if not content: return jsonify({'error': 'Empty'}), 400
    up = UserPost(participant_session=p.session_id, content=content)
    db.session.add(up)
    db.session.commit()
    schedule_bot_replies(p, 'user_post', up.id, content,
                          max_replies=1 if p.condition == 'moderate' else 2)
    return jsonify({
        'status': 'ok',
        'post': {
            'id': str(up.id),
            'author_id': 'me',
            'author': p.display_name or 'You',
            'author_is_influencer': False,
            'author_biography': '',
            'content': content,
            'likes': 0, 'comments': 0, 'reposts': 0,
            'comment_list': [],
            'liked': False, 'reposted': False, 'following': False,
            'type': 'user',
        }
    })

# ── API: poll a thread for new bot replies ─────────────────────────

@main.route('/api/thread/<post_type>/<post_id>')
def get_thread(post_type, post_id):
    """
    Returns the current comment list for a single post, delivering any
    bot replies whose pause has elapsed first. The frontend polls this
    for a thread the participant has open, so replies (including
    bot-to-bot follow-ups) appear while they're reading instead of only
    on the next full feed refresh.
    """
    p = get_participant()
    if not p: return jsonify({'error': 'No session'}), 401

    if post_type not in ('bot_post', 'user_post'):
        return jsonify({'error': 'Invalid post_type'}), 400

    deliver_due_replies(post_type, post_id)

    if post_type == 'bot_post':
        target = BotPost.query.get(post_id)
    else:
        target = UserPost.query.get(post_id)
    if not target:
        return jsonify({'error': 'Not found'}), 404

    return jsonify({
        'comments': target.get_comments(),
        'comment_count': target.comments if post_type == 'bot_post' else len(target.get_comments()),
    })

# ── API: poll for new bot replies across every thread the participant
#         is part of, so the bell icon can notify outside an open modal ──

@main.route('/api/notifications/check')
def check_notifications():
    """
    Looks at every thread the participant has touched (their own posts,
    plus any bot post / user post they've commented on), delivers any
    bot replies whose pause has elapsed, then returns whichever of those
    replies are newer than `since` (an ISO timestamp the frontend sends
    back from the previous check). Frontend polls this regardless of
    whether a comment modal is open, so a reply can surface as a toast
    or browser notification even while reading somewhere else on the page.
    """
    p = get_participant()
    if not p: return jsonify({'error': 'No session'}), 401

    since_str = request.args.get('since')
    try:
        since = datetime.fromisoformat(since_str) if since_str else (datetime.utcnow() - timedelta(seconds=30))
    except ValueError:
        since = datetime.utcnow() - timedelta(seconds=30)

    # Threads to check: the participant's own posts...
    targets = [('user_post', str(up.id)) for up in
               UserPost.query.filter_by(participant_session=p.session_id).all()]

    # ...plus anything (bot post or user post) they've left a comment on.
    commented = db.session.query(UserInteraction.post_id, UserInteraction.post_type).filter_by(
        participant_session=p.session_id, interaction_type='comment'
    ).distinct().all()
    for post_id, post_type in commented:
        ttype = 'user_post' if post_type == 'user' else 'bot_post'
        key = (ttype, str(post_id))
        if key not in targets:
            targets.append(key)

    notifications = []
    for ttype, tid in targets:
        deliver_due_replies(ttype, tid)
        target = (UserPost if ttype == 'user_post' else BotPost).query.get(tid)
        if not target:
            continue
        content = target.content or ''
        preview = content[:60] + '…' if len(content) > 60 else content
        for c in target.get_comments():
            my_name = p.display_name or 'You'
            if (c.get('author_username') or my_name) == my_name:
                continue  # that's the participant's own comment, not a bot reply
            ts = c.get('timestamp')
            if isinstance(ts, datetime):
                c_time = ts
            elif isinstance(ts, str):
                try:
                    c_time = datetime.fromisoformat(ts)
                except ValueError:
                    c_time = None
            else:
                c_time = None
            if c_time and c_time.tzinfo is not None:
                c_time = c_time.replace(tzinfo=None)

            if since and since.tzinfo is not None:
                since = since.replace(tzinfo=None)
            if c_time and c_time > since:
                notifications.append({
                    'post_id': tid,
                    'post_type': ttype,
                    'author': c.get('author_username', 'Someone'),
                    'content': c.get('content', ''),
                    'post_preview': preview,
                    'timestamp': ts,
                })

    notifications.sort(key=lambda n: n['timestamp'] or '')
    return jsonify({'notifications': notifications, 'checked_at': datetime.utcnow().isoformat()})
