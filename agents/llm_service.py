# agents/llm_service.py
# Supports multiple LLM providers: groq, ollama, openai, gemini
# Switch provider in config.py or .env: LLM_PROVIDER=groq

import os, json, re, time, requests
from config import Config
from studies import active_study

_opinion_cache = {}  # message_id -> float, avoids redundant API calls

# ── Provider clients (lazy loaded) ───────────────────────────────
_groq_client   = None
_openai_client = None

# ── Proactive rate limiting ──────────────────────────────────────
# Groq's free tier allows ~30 requests/minute. Rather than only reacting
# after a 429 comes back, we space calls out up front so we rarely hit
# the limit in the first place. Override with GROQ_MIN_INTERVAL_SECONDS
# in .env if your account's actual limit (check console.groq.com) is
# different from the default free-tier assumption.
_last_call_ts = 0.0
_MIN_CALL_INTERVAL = float(os.environ.get('GROQ_MIN_INTERVAL_SECONDS', '2.2'))  # ~27 req/min, under the 30 RPM cap

def _throttle():
    global _last_call_ts
    elapsed = time.time() - _last_call_ts
    if elapsed < _MIN_CALL_INTERVAL:
        time.sleep(_MIN_CALL_INTERVAL - elapsed)
    _last_call_ts = time.time()

def _get_groq():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        if not Config.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not set. Get free key at console.groq.com")
        _groq_client = Groq(api_key=Config.GROQ_API_KEY)
    return _groq_client

def _get_openai():
    global _openai_client
    if _openai_client is None:
        import openai
        if not Config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not set.")
        _openai_client = openai.OpenAI(api_key=Config.OPENAI_API_KEY)
    return _openai_client

# ── Core call dispatcher ──────────────────────────────────────────
def _call_llm(prompt, max_tokens=300, temperature=0.85, retries=6):
    provider = Config.LLM_PROVIDER.lower()
    for attempt in range(retries):
        if provider == 'groq':
            _throttle()  # wait until we're safely spaced out before even trying
        try:
            if provider == 'groq':
                return _call_groq(prompt, max_tokens, temperature)
            elif provider == 'ollama':
                return _call_ollama(prompt, max_tokens, temperature)
            elif provider == 'openai':
                return _call_openai(prompt, max_tokens, temperature)
            elif provider == 'gemini':
                return _call_gemini(prompt, max_tokens, temperature)
            else:
                raise ValueError(f"Unknown LLM provider: {provider}. Use groq/ollama/openai/gemini")
        except Exception as e:
            err = str(e).lower()
            if 'rate' in err or '429' in err or 'quota' in err:
                wait = min(60, 3 * (2 ** attempt))  # 3s, 6s, 12s, 24s, 48s, 60s
                print(f"  [{provider}] Rate limited. Waiting {wait}s... (attempt {attempt + 1}/{retries})")
                time.sleep(wait)
            else:
                print(f"  [{provider}] Error: {e}")
                if attempt == retries - 1:
                    return None
    print(f"  [{provider}] Gave up after {retries} attempts — still rate limited.")
    return None

def _call_groq(prompt, max_tokens, temperature):
    kwargs = dict(
        model=Config.GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    model_lower = Config.GROQ_MODEL.lower()
    if 'gpt-oss' in model_lower:
        kwargs['reasoning_effort'] = 'low'
        kwargs['max_tokens'] = max_tokens + 400
    elif 'qwen3' in model_lower:
        kwargs['reasoning_effort'] = 'none'
        kwargs['max_tokens'] = max_tokens + 200
    else:
        kwargs['max_tokens'] = max_tokens

    resp = _get_groq().chat.completions.create(**kwargs)
    content = resp.choices[0].message.content
    return content.strip() if content else None

def _call_ollama(prompt, max_tokens, temperature):
    # Ollama runs locally — no API key needed
    resp = requests.post(
        f"{Config.OLLAMA_BASE_URL}/api/generate",
        json={
            "model": Config.OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens}
        },
        timeout=60
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()

def _call_openai(prompt, max_tokens, temperature):
    resp = _get_openai().chat.completions.create(
        model=Config.OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()

def _call_gemini(prompt, max_tokens, temperature):
    if not Config.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY not set.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{Config.GEMINI_MODEL}:generateContent"
    resp = requests.post(
        url,
        params={"key": Config.GEMINI_API_KEY},
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}
        },
        timeout=30
    )
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()

# ── Public functions ──────────────────────────────────────────────

def generate_agent_profile(opinion, is_influencer=False, interest_profile=None):
    """Generate personality (di) and biography (bi) for an agent. Table 4."""
    # Describe interests so personality feels grounded in real hobbies/passions
    interest_desc = ""
    if interest_profile:
        top = sorted(interest_profile.items(), key=lambda x: -x[1])[:3]
        interest_desc = f"\nThis person is mainly interested in: {', '.join(cat for cat, _ in top)}."

    prompt = active_study.agent_profile_instruction(opinion, is_influencer, interest_desc)

    result = _call_llm(prompt, max_tokens=200, temperature=0.9)
    if result:
        try:
            data = json.loads(re.sub(r'```json|```', '', result).strip())
            return data.get('personality', ''), data.get('biography', '')
        except:
            pass
    p = f"A {'passionate' if abs(opinion)>0.5 else 'chill'} person who says what they think online."
    b = "Just here to share thoughts and argue with strangers."
    return p, b


def generate_post(agent, topic_description=None):
    """
    Generate a social media post. Uses Table 3 intensity levels and Table 4 prompt components.

    ENHANCED LAYER: if agent.personality_profile is set (Big Five module active),
    its natural-language description is appended to the PERSONALITY block,
    and agent.intensity_level already reflects the neuroticism-adjusted value
    (see agents/agent.py -> intensity_level property).
    """
    intensity = {
        'low': "Use balanced argumentation. Acknowledge multiple perspectives. Use conditional statements. Emphasize uncertainty.",
        'moderate': "Show clear directional bias. Express in-group preference. Emotional undertones with reasoned discourse.",
        'high': "Use strong emotional language. Pronounced group identification. Portray opposing views as threatening. Express strong conviction.",
    }
    label = (
        "strong positive" if agent.opinion > 0.7 else
        "moderate positive" if agent.opinion > 0.3 else
        "weak positive" if agent.opinion > 0.05 else
        "neutral" if abs(agent.opinion) <= 0.05 else
        "weak negative" if agent.opinion > -0.3 else
        "moderate negative" if agent.opinion > -0.7 else
        "strong negative"
    )

    personality_block = agent.personality
    uncertainty_note = ""
    if agent.personality_profile is not None:
        big_five_desc = agent.personality_profile.to_prompt_description()
        if big_five_desc:
            personality_block = f"{agent.personality} {big_five_desc}".strip()
        # Conscientiousness -> hedge more or less
        u = agent.personality_profile.uncertainty_expression_modifier()
        if u > 0.65:
            uncertainty_note = "\nYou tend to hedge your statements and acknowledge when you're not fully certain."
        elif u < 0.35:
            uncertainty_note = "\nYou state your views directly without hedging or qualifying them."

    # ENHANCED LAYER 3b (cognitive bias module): brief tendency note, only
    # included when a bias is strongly dominant for this agent — describes
    # HOW the agent generally processes information, distinct from mood
    # (which describes how they currently FEEL) and personality (which
    # describes WHO they are).
    bias_note = ""
    if agent.bias_profile is not None:
        note = agent.bias_profile.to_prompt_note()
        if note:
            bias_note = "\n" + note

    # ENHANCED LAYER 2 (memory module): recall emotionally significant past
    # moments — distinct from the flat RECENT ACTIVITY log below, this
    # surfaces relationships and conflicts that mattered, not just the
    # last few events chronologically.
    memory_block = ""
    recall = agent.get_memory_recall(n=3)
    if recall:
        memory_block = f"\n\nTHINGS YOU REMEMBER:\n{recall}"

    # ENHANCED LAYER 3 (emotion module): overall mood across all relationships,
    # injected when generating a standalone post not directed at anyone specific.
    mood_block = ""
    mood_desc = agent.get_general_mood_description()
    if mood_desc:
        mood_block = f"\n\nCURRENT MOOD: {mood_desc}"

    # Agent picks a topic based on its interest profile
    topic = agent.pick_topic()

    # Map opinion score to engagement style — works across any topic
    style_label = (
        "very opinionated and confrontational" if agent.opinion > 0.5 else
        "moderately opinionated, speaks your mind" if agent.opinion > 0.1 else
        "balanced and neutral" if abs(agent.opinion) <= 0.1 else
        "mostly chill and agreeable" if agent.opinion > -0.5 else
        "very passive and laid-back online"
    )

    study_instruction = active_study.post_instruction(style_label, topic)

    prompt = f"""You are a social media user named {agent.username}.

TOPIC YOU ARE POSTING ABOUT: {topic}

{study_instruction}

PERSONALITY: {personality_block}{uncertainty_note}{bias_note}{mood_block}

RECENT ACTIVITY:
{agent.get_history_summary()}{memory_block}

STYLE: {intensity[agent.intensity_level]}

LANGUAGE: Write exactly like you'd text a friend or post a quick tweet — NOT like
an essay, report, or LinkedIn post. Be very informal and easy to read:
- Use simple, everyday words only. No buzzwords, no corporate/academic jargon
  (avoid words like "leverage," "paradigm," "discourse," "narrative,"
  "framework," "nuanced," "holistic").
- Short sentences/fragments are totally fine. Skip perfect grammar/punctuation
  if that's how a real person would type it.
- Lean into casual slang and texting habits where it fits this person's vibe —
  things like "ngl," "tbh," "fr," "lowkey," "highkey," "no cap," "lol," "lmao,"
  "idk," "kinda," "literally," "fyi," "imo," contractions (don't, can't, gonna,
  wanna), or even casual Indian-English/Hinglish touches like "yaar," "bro,"
  "arre," "bas," "tbh same" — only if it feels natural for this person, don't
  force every single one of these into one post.
- Sound like an actual person ranting or venting on Twitter/Instagram about
  work, not a think-piece. A little messy/emotional is good.

Write ONE realistic social media post (max 280 characters) about {topic}.
Sound like a real human. No hashtags unless very natural.
Output ONLY the post text, nothing else."""
    return _call_llm(prompt, max_tokens=150, temperature=0.85)


def generate_comment(agent, original_content, original_author, agree, original_author_id=None):
    """
    Generate a context-aware comment that directly addresses specific
    points in the original post.

    ENHANCED LAYER: Big Five description appended to personality block when present.
    ENHANCED LAYER 2 (memory module): if original_author_id is provided and
    agent.memory_store is active, the agent's relationship history with that
    specific author is injected — so a reply to someone they've clashed with
    repeatedly reads differently than a reply to a stranger.
    """
    stance = active_study.comment_instruction(agree)

    personality_block = agent.personality
    if agent.personality_profile is not None:
        big_five_desc = agent.personality_profile.to_prompt_description()
        if big_five_desc:
            personality_block = f"{agent.personality} {big_five_desc}".strip()

    relationship_block = ""
    if original_author_id is not None:
        rel_context = agent.get_relationship_context(original_author_id, original_author)
        if rel_context:
            relationship_block = f"\n\nRELATIONSHIP CONTEXT: {rel_context}"

    prompt = f"""You are {agent.username}, a social media user.
Engagement style: {agent.opinion:.2f} (-1=very agreeable/passive, +1=very confrontational/opinionated)
Personality: {personality_block}

Original post by {original_author}:
"{original_content}"
{relationship_block}

{stance}

Write a short reply (max 200 characters) that:
- Directly references specific points from the original post
- Sounds like a real human replying fast on their phone, not writing an essay
- Matches your personality
- If you have a relationship history with this person, let it subtly influence your tone (e.g. more weary if you've clashed before, warmer if you've agreed before)
- Uses plain, simple, everyday English — no buzzwords, no corporate or
  academic jargon (avoid words like "leverage," "paradigm," "discourse,"
  "narrative," "framework," "nuanced"). Keep it short, messy, and casual —
  fragments are fine, skip perfect grammar if that's how a real reply would
  read. Slang like "ngl," "tbh," "fr," "lol," "lmao," "idk," or casual
  Indian-English touches like "yaar," "bro," "arre" are welcome if they fit
  your personality, but don't force every single one in.

Output ONLY the reply text."""
    return _call_llm(prompt, max_tokens=100, temperature=0.85)


def assess_message_opinion(message_id, message_content):
    """
    Equation 8: pi(Ai, m) -> [-1, 1]
    Cached per message to avoid redundant API calls.
    """
    if message_id in _opinion_cache:
        return _opinion_cache[message_id]
    prompt = active_study.assess_opinion_instruction(message_content)

    result = _call_llm(prompt, max_tokens=10, temperature=0.1)
    val = 0.0
    if result:
        try:
            val = float(re.search(r'-?\d+\.?\d*', result).group())
            val = max(-1.0, min(1.0, val))
        except:
            pass
    _opinion_cache[message_id] = val
    return val


def clear_cache():
    _opinion_cache.clear()