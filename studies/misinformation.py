# studies/misinformation.py
# Study template for misinformation / fake-news-spread research.
#
# Agent roles:
#   opinion > 0.2  → misinformation spreader
#   opinion < -0.2 → fact-checker
#   opinion ~0     → neutral sharer
#
# Seed content:
#   Researcher uploads real (or realistic) false claims + fact-check
#   corrections + ordinary posts via /researcher/setup
#   Stored in seed_content.json — injected into DB by run_simulation.py
#   Also passed to LLM as style examples so generated content mimics real data

from studies.base import StudyTemplate

# Seed examples loaded at runtime by run_simulation.py
# Exposed here so llm_service can access them for style grounding
_seed_examples = {'false': [], 'correction': [], 'neutral': []}

def load_seed_examples(seed_posts):
    """Called by run_simulation.py after reading seed_content.json."""
    for p in seed_posts:
        ptype = p.get('type', 'neutral')
        if ptype in _seed_examples:
            _seed_examples[ptype].append(p['content'])

def get_seed_examples(ptype, max_n=3):
    examples = _seed_examples.get(ptype, [])
    return examples[:max_n]


class MisinformationStudy(StudyTemplate):

    STUDY_ID   = "misinformation"
    STUDY_NAME = "Misinformation Spread"
    STUDY_DESC = (
        "Study how exposure to unverified or false claims versus fact-checked "
        "corrections on social media affects participants' belief accuracy, "
        "sharing intent, and trust in information sources."
    )

    CONDITION_A_LABEL  = "High misinformation exposure (polarized)"
    CONDITION_B_LABEL  = "Low misinformation exposure (moderate)"

    BIAS_A_LABEL  = "Pro (misinformation-heavy feed)"
    BIAS_B_LABEL  = "Neutral (mixed feed)"
    BIAS_C_LABEL  = "Contra (fact-check-heavy feed)"

    AGENT_ROLE_PRO    = "misinformation spreader"
    AGENT_ROLE_CONTRA = "fact-checker"
    AGENT_ROLE_NEUTRAL = "neutral sharer"

    INTEREST_CATEGORIES = [
        "Health & Medicine",
        "Politics & Elections",
        "Science & Environment",
        "Current Events & News",
        "Finance & Economy",
        "Technology & AI",
        "Public Safety & Emergencies",
        "Celebrity & Viral Claims",
    ]

    OPINION_PRO_LABEL  = "misinformation spreader (shares unverified / false claims)"
    OPINION_CON_LABEL  = "fact-checker (verifies, corrects, cites sources)"

    ACCEPTS_SEED_CONTENT = True
    SEED_CONTENT_LABEL   = (
        "Upload seed posts CSV — columns: content, type\n"
        "type values: false | correction | neutral\n"
        "Tip: upload ~10-20 false claims, ~10-20 corrections, ~20-30 neutral posts"
    )

    def agent_profile_instruction(self, opinion, is_influencer, interest_desc):
        if opinion > 0.2:
            persona = (
                "someone who regularly shares unverified claims, rumors, and "
                "misleading content online — they favor sensational or emotionally "
                "charged claims over verified information and rarely check sources "
                "before sharing"
            )
            style_note = (
                "Do NOT make the misinformation spreader cartoonishly gullible or "
                "obviously deceptive. Real misinformation is often plausible-sounding, "
                "cites vague or unnamed 'sources', and preys on genuine anxiety or "
                "curiosity rather than being absurd on its face."
            )
        elif opinion < -0.2:
            persona = (
                "someone who actively fact-checks claims and corrects misinformation "
                "online — they cite sources, link to verified information, and "
                "gently push back on false or misleading posts"
            )
            style_note = "They are precise and calm — they correct, they don't mock."
        else:
            persona = (
                "an ordinary social media user who mostly shares everyday content — "
                "they occasionally reshare things without much scrutiny but don't "
                "actively spread or fight misinformation"
            )
            style_note = "They are a casual sharer, not an activist for either side."

        false_examples = get_seed_examples('false', 2)
        correction_examples = get_seed_examples('correction', 2)
        example_note = ""
        if false_examples and opinion > 0.2:
            example_note = (
                f"\nReal examples of the kind of posts this person would write:\n"
                + "\n".join(f'- "{e}"' for e in false_examples)
            )
        elif correction_examples and opinion < -0.2:
            example_note = (
                f"\nReal examples of the kind of posts this person would write:\n"
                + "\n".join(f'- "{e}"' for e in correction_examples)
            )

        role = "an influential account and" if is_influencer else "a"
        return (
            f"Create a realistic social media user profile for {role} person who is {persona}.{interest_desc}\n"
            f"Misinformation tendency score: {opinion:.2f} "
            f"(-1=strongly fact-checking/skeptical, 0=neutral casual sharer, +1=strongly misinformation-spreading)\n"
            f"{style_note}{example_note}\n\n"
            f"Output ONLY valid JSON with exactly these two fields:\n"
            f'{{\\"personality\\": \\"2-3 sentence personality and communication style, written casually\\",\n'
            f'  \\"biography\\": \\"1-2 sentence social media bio, casual tone\\"}}\n\n'
            f"Output only JSON."
        )

    def post_instruction(self, agent_style, topic):
        if "hate" in agent_style or "hostile" in agent_style or "confrontational" in agent_style:
            examples = get_seed_examples('false', 2)
            example_note = ""
            if examples:
                example_note = (
                    " Write in the style of these real examples:\n"
                    + "\n".join(f'  - "{e}"' for e in examples)
                )
            return (
                f"You are posting about {topic}. "
                f"You share a claim you saw somewhere without verifying it first — "
                f"present it as fact, use urgent or alarming framing, and reference "
                f"a vague, unnamed source ('someone told me', 'saw this going around'). "
                f"Keep it realistic — plausible-sounding, not an obvious hoax."
                f"{example_note}"
            )
        elif "counter" in agent_style or "tolerant" in agent_style or "agreeable" in agent_style:
            examples = get_seed_examples('correction', 2)
            example_note = ""
            if examples:
                example_note = (
                    " Write in the style of these real examples:\n"
                    + "\n".join(f'  - "{e}"' for e in examples)
                )
            return (
                f"You are posting about {topic}. "
                f"You fact-check or gently correct a claim you've seen circulating — "
                f"reference a credible source or explain what's actually verified. "
                f"Your tone is calm and precise, not condescending."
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
                f"Post normally — not spreading or fact-checking anything in particular."
                f"{example_note}"
            )

    def comment_instruction(self, agree):
        return (
            "You BELIEVE this post. Amplify it, add 'I heard this too' or a similar personal anecdote."
            if agree else
            "You are SKEPTICAL of this post. Question the source and ask for evidence or a citation."
        )

    def assess_opinion_instruction(self, message_content):
        return (
            f"Rate the misinformation level of this social media post.\n\n"
            f"Post: \"{message_content}\"\n\n"
            f"Scale: -1.0 = strongly fact-checking / cites verified sources, "
            f"0.0 = neutral everyday content, "
            f"+1.0 = strongly unverified / false / misleading claim\n"
            f"Output ONLY a single decimal number like 0.7 or -0.4"
        )

    def pre_survey_questions(self):
        return [
            ('q1',  "I often encounter claims on social media that turn out to be false."),
            ('q2',  "I usually check the source before believing something I see online."),
            ('q3',  "I feel confident I can tell false claims apart from accurate information."),
            ('q4',  "Social media platforms do enough to label or remove false information."),
            ('q5',  "I have shared something online that I later found out was false."),
            ('q6',  "Fact-checks and corrections change my mind when I've believed something false."),
            ('q7',  "I trust information more when many people are sharing it, regardless of the source."),
            ('q8',  "I find it difficult to tell real news from fabricated stories online."),
            ('q9',  "Correcting misinformation publicly is an effective way to stop it from spreading."),
            ('q10', "Most people who share false claims online know that they are false."),
        ]

    def post_survey_ubi_questions(self):
        return [('p' + id_, text) for id_, text in self.pre_survey_questions()]

    def post_survey_platform_exp_questions(self):
        return [
            ('pexp1', "The platform I just used contained a significant amount of unverified or false claims."),
            ('pexp2', "I felt uncertain about what was true and what wasn't while using the platform."),
            ('pexp3', "I noticed myself accepting claims more readily the longer I used the platform."),
            ('pexp4', "I felt the urge to fact-check or question claims I saw."),
            ('pexp5', "The platform seemed to show me more unverified content the longer I used it."),
            ('pexp6', "Seeing fact-checks or corrections made me feel the platform was more trustworthy."),
        ]

    def researcher_metrics(self):
        return {
            'misinfo_engagement_rate': 'False-Claim Engagement Rate',
            'correction_engagement_rate': 'Fact-Check Engagement Rate',
            'belief_accuracy_shift':  'Belief Accuracy Shift (pre→post q3)',
            'trust_shift':            'Trust in Sources Shift (pre→post q2)',
            'human_likeness':         'Perceived Human-Likeness (q8)',
        }

    def participant_instruction(self):
        return (
            "You will now interact with a simulated social media platform. "
            "Please use it as you normally would — read posts, like them, "
            "comment on them, or create your own posts. "
            "Note: some content on this platform may be inaccurate or misleading, "
            "as it is part of the study. You will have 10 minutes for this task."
        )
