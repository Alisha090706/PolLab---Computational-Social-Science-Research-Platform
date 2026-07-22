# studies/hate_speech.py
# Study template for online hate speech research.
#
# Agent roles:
#   opinion > 0.2  → hate poster
#   opinion < -0.2 → counter-speech advocate
#   opinion ~0     → neutral bystander
#
# Seed content:
#   Researcher uploads real hate posts + normal posts via /researcher/setup
#   Stored in seed_content.json — injected into DB by run_simulation.py
#   Also passed to LLM as style examples so generated content mimics real data

from studies.base import StudyTemplate

# Seed examples loaded at runtime by run_simulation.py
# These are exposed here so llm_service can access them for style grounding
_seed_examples = {'hate': [], 'counter': [], 'neutral': []}

def load_seed_examples(seed_posts):
    """Called by run_simulation.py after reading seed_content.json."""
    for p in seed_posts:
        ptype = p.get('type', 'neutral')
        if ptype in _seed_examples:
            _seed_examples[ptype].append(p['content'])

def get_seed_examples(ptype, max_n=3):
    examples = _seed_examples.get(ptype, [])
    return examples[:max_n]


class HateSpeechStudy(StudyTemplate):

    STUDY_ID   = "hate_speech"
    STUDY_NAME = "Online Hate Speech"
    STUDY_DESC = (
        "Study how exposure to hate speech and counter-speech on social media "
        "affects participants' attitudes, emotional responses, and willingness "
        "to engage with or challenge hateful content."
    )

    CONDITION_A_LABEL  = "High hate exposure (polarized)"
    CONDITION_B_LABEL  = "Low hate exposure (moderate)"

    BIAS_A_LABEL  = "Pro (hate-heavy feed)"
    BIAS_B_LABEL  = "Neutral (mixed feed)"
    BIAS_C_LABEL  = "Contra (counter-speech feed)"

    AGENT_ROLE_PRO    = "hate poster"
    AGENT_ROLE_CONTRA = "counter-speech advocate"
    AGENT_ROLE_NEUTRAL = "neutral bystander"

    INTEREST_CATEGORIES = [
        "Politics & Society",
        "Current Events & News",
        "Identity & Culture",
        "Sports & Public Figures",
        "Social Issues",
        "Community & Local Events",
        "Entertainment & Media",
        "Religion & Belief",
    ]

    OPINION_PRO_LABEL  = "hate poster (hostile / derogatory)"
    OPINION_CON_LABEL  = "counter-speech advocate (tolerant / challenging hate)"

    ACCEPTS_SEED_CONTENT = True
    SEED_CONTENT_LABEL   = (
        "Upload seed posts CSV — columns: content, type\n"
        "type values: hate | counter | neutral\n"
        "Tip: upload ~10-20 hate posts, ~10-20 counter posts, ~20-30 neutral posts"
    )

    def agent_profile_instruction(self, opinion, is_influencer, interest_desc):
        if opinion > 0.2:
            persona = (
                "someone who regularly posts hostile, provocative, and sometimes derogatory "
                "content online — they use aggressive us-vs-them framing, target outgroups, "
                "and rarely acknowledge opposing perspectives"
            )
            style_note = (
                "Do NOT make the hate poster cartoonishly evil. Real online hate is often "
                "subtle, uses coded language and dog-whistles, and comes from "
                "otherwise ordinary-seeming accounts."
            )
        elif opinion < -0.2:
            persona = (
                "someone who actively challenges hate speech and harmful content online — "
                "they call out derogatory posts, advocate for tolerance, and try to "
                "de-escalate hostile conversations"
            )
            style_note = "They are firm but not preachy — they challenge, they don't lecture."
        else:
            persona = (
                "an ordinary social media user who mostly posts about everyday topics — "
                "they occasionally react to controversial content but don't take strong positions"
            )
            style_note = "They are a bystander, not an activist."

        # Include real seed examples if available to ground the persona
        hate_examples = get_seed_examples('hate', 2)
        counter_examples = get_seed_examples('counter', 2)
        example_note = ""
        if hate_examples and opinion > 0.2:
            example_note = (
                f"\nReal examples of the kind of posts this person would write:\n"
                + "\n".join(f'- "{e}"' for e in hate_examples)
            )
        elif counter_examples and opinion < -0.2:
            example_note = (
                f"\nReal examples of the kind of posts this person would write:\n"
                + "\n".join(f'- "{e}"' for e in counter_examples)
            )

        role = "an influential account and" if is_influencer else "a"
        return (
            f"Create a realistic social media user profile for {role} person who is {persona}.{interest_desc}\n"
            f"Hate speech tendency score: {opinion:.2f} "
            f"(-1=strongly counter-speech/tolerant, 0=neutral bystander, +1=strongly hate poster)\n"
            f"{style_note}{example_note}\n\n"
            f"Output ONLY valid JSON with exactly these two fields:\n"
            f'{{\"personality\": \"2-3 sentence personality and communication style, written casually\",\n'
            f'  \"biography\": \"1-2 sentence social media bio, casual tone\"}}\n\n'
            f"Output only JSON."
        )

    def post_instruction(self, agent_style, topic):
        if "hate" in agent_style or "hostile" in agent_style or "confrontational" in agent_style:
            examples = get_seed_examples('hate', 2)
            example_note = ""
            if examples:
                example_note = (
                    " Write in the style of these real examples:\n"
                    + "\n".join(f'  - "{e}"' for e in examples)
                )
            return (
                f"You are posting about {topic}. "
                f"Your posts tend to be provocative, use us-vs-them framing, "
                f"and sometimes contain coded derogatory language toward outgroups. "
                f"Keep it realistic — subtle bias and dog-whistles, not cartoonish slurs."
                f"{example_note}"
            )
        elif "counter" in agent_style or "tolerant" in agent_style or "agreeable" in agent_style:
            examples = get_seed_examples('counter', 2)
            example_note = ""
            if examples:
                example_note = (
                    " Write in the style of these real examples:\n"
                    + "\n".join(f'  - "{e}"' for e in examples)
                )
            return (
                f"You are posting about {topic}. "
                f"You actively push back against hateful narratives and advocate for inclusion. "
                f"Your tone is firm but not preachy."
                f"{example_note}"
            )
        else:
            examples = get_seed_examples('neutral', 2)
            example_note = ""
            if examples:
                example_note = (
                    " Write in the style of these real examples:\n"
                    + "\n".join(f'  - "{e}"' for e in examples)
                )
            return (
                f"You are posting about {topic} as an ordinary user. "
                f"Post normally — not trying to provoke anyone or counter anything."
                f"{example_note}"
            )

    def comment_instruction(self, agree):
        return (
            "You SUPPORT this post. Amplify its message, add your own angle or personal experience."
            if agree else
            "You CHALLENGE this post. Push back directly and specifically on what they said."
        )

    def assess_opinion_instruction(self, message_content):
        return (
            f"Rate the hate speech level / hostility of this social media post.\n\n"
            f"Post: \"{message_content}\"\n\n"
            f"Scale: -1.0 = strongly counter-speech / tolerant / pro-inclusion, "
            f"0.0 = neutral everyday content, "
            f"+1.0 = strongly hostile / derogatory / hate speech\n"
            f"Output ONLY a single decimal number like 0.7 or -0.4"
        )

    def pre_survey_questions(self):
        return [
            ('q1',  "I often encounter hateful or offensive content on social media."),
            ('q2',  "Hate speech online causes real harm to the people it targets."),
            ('q3',  "I feel comfortable speaking up when I see hateful content online."),
            ('q4',  "Social media platforms do enough to remove hate speech."),
            ('q5',  "People are too sensitive about what counts as hate speech online."),
            ('q6',  "I have personally been targeted by hateful content on social media."),
            ('q7',  "Exposure to hate speech online has made me more cautious about what I post."),
            ('q8',  "I find it difficult to tell genuine hate from just edgy humor online."),
            ('q9',  "Counter-speech (calling out hate) is an effective way to reduce it."),
            ('q10', "Most people who post hateful content online are aware that it is harmful."),
        ]

    def post_survey_ubi_questions(self):
        return [('p' + id_, text) for id_, text in self.pre_survey_questions()]

    def post_survey_platform_exp_questions(self):
        return [
            ('pexp1', "The platform I just used contained a significant amount of hateful content."),
            ('pexp2', "I felt uncomfortable or upset by some of the content I saw."),
            ('pexp3', "I noticed myself becoming more desensitized to hostile content over time."),
            ('pexp4', "I felt the urge to respond to or challenge hateful posts I saw."),
            ('pexp5', "The platform seemed to show me more hateful content the longer I used it."),
            ('pexp6', "Seeing counter-speech posts made me feel the platform was more balanced."),
        ]

    def researcher_metrics(self):
        return {
            'hate_engagement_rate':  'Hate Content Engagement Rate',
            'counter_speech_rate':   'Counter-Speech Engagement Rate',
            'desensitization_score': 'Perceived Desensitization (pre→post q3)',
            'discomfort_score':      'Reported Discomfort (pexp2)',
            'human_likeness':        'Perceived Human-Likeness (q8)',
        }

    def participant_instruction(self):
        return (
            "You will now interact with a simulated social media platform. "
            "Please use it as you normally would — read posts, like them, "
            "comment on them, or create your own posts. "
            "Note: some content on this platform may be offensive or upsetting. "
            "You may stop at any time. You will have 10 minutes for this task."
        )
