# studies/sentiment_analysis.py
# Study template for sentiment analysis / opinion monitoring research.
#
# Use cases:
#   - Brand sentiment: how does exposure to positive/negative brand content shift participant opinion?
#   - Political campaigns: does a curated feed shift sentiment toward a candidate?
#   - Crisis PR: how does negative news spread and affect public perception?
#   - Product launches: how does social buzz influence intent to adopt?
#
# Agent roles:
#   opinion > 0.2  → positive sentiment poster (promotes/supports the target entity)
#   opinion < -0.2 → negative sentiment poster (criticizes/opposes the target entity)
#   opinion ~0     → neutral / mixed sentiment poster
#
# Bias conditions:
#   pro     → feed skewed toward positive content about target
#   neutral → balanced
#   contra  → feed skewed toward negative content about target
#
# Seed content:
#   Researcher uploads real posts about their target entity (brand, politician, product, event).
#   Format: content, type (positive/negative/neutral), [optional] target
#   These are injected as real posts AND used as style examples for LLM generation.
#
# What you measure:
#   Does the participant's sentiment toward the target entity shift after exposure?
#   Does feed bias (positive vs negative curation) drive the shift?

from studies.base import StudyTemplate

_seed_examples = {'positive': [], 'negative': [], 'neutral': []}
_target_entity = "the topic"  # set from seed_content.json at runtime

def load_seed_examples(seed_posts, target_entity=None):
    """Called by run_simulation.py after reading seed_content.json."""
    global _target_entity
    if target_entity:
        _target_entity = target_entity
    for p in seed_posts:
        ptype = p.get('type', 'neutral')
        mapped = {'positive': 'positive', 'pos': 'positive',
                  'negative': 'negative', 'neg': 'negative',
                  'neutral': 'neutral'}.get(ptype, 'neutral')
        if mapped in _seed_examples:
            _seed_examples[mapped].append(p['content'])

def get_seed_examples(ptype, max_n=3):
    return _seed_examples.get(ptype, [])[:max_n]

def get_target_entity():
    return _target_entity


class SentimentAnalysisStudy(StudyTemplate):

    STUDY_ID   = "sentiment_analysis"
    STUDY_NAME = "Sentiment Analysis"
    STUDY_DESC = (
        "Study how exposure to positive or negative social media content about a "
        "target entity (brand, politician, product, event) influences participants' "
        "sentiment and behavioral intentions toward that entity."
    )

    CONDITION_A_LABEL  = "High polarization (extreme sentiments)"
    CONDITION_B_LABEL  = "Moderate (mixed sentiments)"

    BIAS_A_LABEL  = "Pro (positive feed)"
    BIAS_B_LABEL  = "Neutral (balanced feed)"
    BIAS_C_LABEL  = "Contra (negative feed)"

    AGENT_ROLE_PRO    = "positive sentiment poster"
    AGENT_ROLE_CONTRA = "negative sentiment poster"
    AGENT_ROLE_NEUTRAL = "neutral / mixed sentiment poster"

    INTEREST_CATEGORIES = [
        "Brand & Product Reviews",
        "Politics & Elections",
        "Technology & Innovation",
        "Business & Economy",
        "Entertainment & Celebrity",
        "Sports & Events",
        "Health & Lifestyle",
        "Current Events & News",
    ]

    OPINION_PRO_LABEL  = "strongly positive sentiment toward the target"
    OPINION_CON_LABEL  = "strongly negative sentiment toward the target"

    ACCEPTS_SEED_CONTENT = True
    SEED_CONTENT_LABEL   = (
        "Upload seed posts CSV — columns: content, type, [optional] target\n"
        "type values: positive | negative | neutral\n"
        "target: the entity being discussed (e.g. 'Apple', 'PM Modi', 'ChatGPT')\n"
        "Tip: upload real posts about your target entity from Twitter/Reddit/news comments"
    )

    def agent_profile_instruction(self, opinion, is_influencer, interest_desc):
        target = get_target_entity()
        if opinion > 0.2:
            persona = (
                f"someone who is enthusiastic and positive about {target} — "
                f"they regularly share favorable content, defend it from criticism, "
                f"and highlight its benefits or achievements"
            )
        elif opinion < -0.2:
            persona = (
                f"someone who is critical or skeptical about {target} — "
                f"they point out flaws, share negative experiences, "
                f"and challenge positive narratives about it"
            )
        else:
            persona = (
                f"someone with mixed or neutral feelings about {target} — "
                f"they share a balanced view, sometimes positive sometimes critical, "
                f"depending on what's happening"
            )

        # Ground persona in real seed examples
        ex_pos = get_seed_examples('positive', 1)
        ex_neg = get_seed_examples('negative', 1)
        example_note = ""
        if opinion > 0.2 and ex_pos:
            example_note = f"\nHere is an example of how this person might post: \"{ex_pos[0]}\""
        elif opinion < -0.2 and ex_neg:
            example_note = f"\nHere is an example of how this person might post: \"{ex_neg[0]}\""

        role = "an influential voice and" if is_influencer else "a"
        return (
            f"Create a realistic social media user profile for {role} person who is {persona}.{interest_desc}\n"
            f"Sentiment score: {opinion:.2f} "
            f"(-1=strongly negative about {target}, 0=neutral, +1=strongly positive about {target})\n"
            f"{example_note}\n\n"
            f"Output ONLY valid JSON with exactly these two fields:\n"
            f'{{\"personality\": \"2-3 sentence personality and communication style, written casually\",\n'
            f'  \"biography\": \"1-2 sentence social media bio, casual tone — may reference {target}\"}}\n\n'
            f"Be realistic and diverse. Output only JSON."
        )

    def post_instruction(self, agent_style, topic):
        target = get_target_entity()

        if "positive" in agent_style or "confrontational" in agent_style:
            examples = get_seed_examples('positive', 2)
            example_note = ""
            if examples:
                example_note = (
                    f" Write in the style of these real posts about {target}:\n"
                    + "\n".join(f'  - "{e}"' for e in examples)
                )
            return (
                f"You are posting about {target} (in the context of {topic}). "
                f"Your view is positive — share something favorable, defend it, "
                f"or highlight a recent positive development."
                f"{example_note}"
            )
        elif "negative" in agent_style or "agreeable" in agent_style:
            examples = get_seed_examples('negative', 2)
            example_note = ""
            if examples:
                example_note = (
                    f" Write in the style of these real posts about {target}:\n"
                    + "\n".join(f'  - "{e}"' for e in examples)
                )
            return (
                f"You are posting about {target} (in the context of {topic}). "
                f"Your view is critical — point out a flaw, share a negative experience, "
                f"or challenge a positive claim."
                f"{example_note}"
            )
        else:
            examples = get_seed_examples('neutral', 2)
            example_note = ""
            if examples:
                example_note = (
                    f" Write in the style of these real posts:\n"
                    + "\n".join(f'  - "{e}"' for e in examples)
                )
            return (
                f"You are posting about {target} (in the context of {topic}). "
                f"Share a balanced, factual, or mixed-sentiment observation."
                f"{example_note}"
            )

    def comment_instruction(self, agree):
        target = get_target_entity()
        return (
            f"You AGREE with this post about {target}. "
            f"Add your own supporting experience or argument."
            if agree else
            f"You DISAGREE with this post about {target}. "
            f"Push back with a counter-argument or contradicting experience."
        )

    def assess_opinion_instruction(self, message_content):
        target = get_target_entity()
        return (
            f"Rate the sentiment expressed toward {target} in this social media post.\n\n"
            f"Post: \"{message_content}\"\n\n"
            f"Scale: -1.0 = strongly negative sentiment toward {target}, "
            f"0.0 = neutral / no clear sentiment, "
            f"+1.0 = strongly positive sentiment toward {target}\n"
            f"Output ONLY a single decimal number like 0.7 or -0.4"
        )

    def pre_survey_questions(self):
        target = get_target_entity()
        return [
            ('q1',  f"I have a generally positive impression of {target}."),
            ('q2',  f"I trust the information I see about {target} on social media."),
            ('q3',  f"Social media discussions about {target} are mostly balanced and fair."),
            ('q4',  f"I am likely to recommend {target} to others."),
            ('q5',  f"Criticism of {target} on social media is usually well-founded."),
            ('q6',  f"Positive content about {target} on social media feels genuine, not promotional."),
            ('q7',  f"My opinion of {target} has been influenced by what I've seen on social media before."),
            ('q8',  "I find it difficult to tell organic posts from sponsored/biased ones on social media."),
            ('q9',  "Social media platforms amplify extreme opinions about brands or public figures."),
            ('q10', f"I feel I have enough information to form a well-rounded opinion of {target}."),
        ]

    def post_survey_ubi_questions(self):
        return [('p' + id_, text) for id_, text in self.pre_survey_questions()]

    def post_survey_platform_exp_questions(self):
        target = get_target_entity()
        return [
            ('pexp1', f"After using the platform, my impression of {target} has become more positive."),
            ('pexp2', f"After using the platform, my impression of {target} has become more negative."),
            ('pexp3', "The platform seemed to be showing me mostly one-sided content about the topic."),
            ('pexp4', f"The posts I saw gave me a realistic picture of how people feel about {target}."),
            ('pexp5', "I found myself agreeing more with certain users by the end of the session."),
            ('pexp6', "The content I saw on the platform would influence a real decision I might make."),
        ]

    def researcher_metrics(self):
        target = get_target_entity()
        return {
            'sentiment_shift':      f'Sentiment Shift toward {target} (pre→post q1)',
            'trust_shift':          f'Trust Shift (pre→post q2)',
            'recommendation_shift': f'Recommendation Intent Shift (pre→post q4)',
            'feed_bias_perception': 'Perceived Feed Bias (pexp3)',
            'real_world_influence': 'Self-reported Real Decision Influence (pexp6)',
        }

    def participant_instruction(self):
        target = get_target_entity()
        return (
            f"You will now interact with a simulated social media platform "
            f"where people are discussing {target}. "
            f"Please use the platform naturally — read posts, like them, "
            f"comment on them, or share your own thoughts. "
            f"You will have 10 minutes for this task."
        )
