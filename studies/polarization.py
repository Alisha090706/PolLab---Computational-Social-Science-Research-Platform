# studies/polarization.py
# Study template for online polarization research.
# This is the default study — replicates and extends Donkers & Ziegler (2025).

from studies.base import StudyTemplate

class PolarizationStudy(StudyTemplate):

    STUDY_ID   = "polarization"
    STUDY_NAME = "Online Polarization"
    STUDY_DESC = (
        "Study how exposure to algorithmically curated social media content "
        "influences opinion formation, echo chamber perception, and ideological polarization."
    )

    CONDITION_A_LABEL = "Polarized"
    CONDITION_B_LABEL = "Moderate"

    BIAS_A_LABEL = "Pro (supportive feed)"
    BIAS_B_LABEL = "Neutral (balanced feed)"
    BIAS_C_LABEL = "Contra (challenging feed)"

    AGENT_ROLE_PRO    = "strongly opinionated / confrontational"
    AGENT_ROLE_CONTRA = "agreeable / passive"
    AGENT_ROLE_NEUTRAL = "balanced"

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

    OPINION_PRO_LABEL = "confrontational / strongly opinionated"
    OPINION_CON_LABEL = "agreeable / passive / goes with the flow"

    ACCEPTS_SEED_CONTENT = False

    def agent_profile_instruction(self, opinion, is_influencer, interest_desc):
        style = (
            "very opinionated and loves debating / challenging people online" if opinion > 0.5 else
            "moderately opinionated, speaks their mind but picks battles"     if opinion > 0.1 else
            "balanced and neutral, doesn't take strong sides"                 if abs(opinion) <= 0.1 else
            "mostly agreeable, rarely confrontational online"                 if opinion > -0.5 else
            "very passive and laid-back, mostly lurks and likes things"
        )
        role = "an influential thought leader and" if is_influencer else "a"
        return (
            f"Create a realistic Indian social media user profile for {role} person "
            f"who is {style} on social media.{interest_desc}\n"
            f"Engagement score: {opinion:.2f} (-1=very passive/agreeable, +1=very confrontational/opinionated)\n\n"
            f"Output ONLY valid JSON with exactly these two fields:\n"
            f'{{\"personality\": \"2-3 sentence personality and communication style description, written casually\",\n'
            f'  \"biography\": \"1-2 sentence social media bio, casual tone\"}}\n\n'
            f"Be realistic, diverse, no stereotypes. Sound like an actual Indian Twitter/X user. Output only JSON."
        )

    def post_instruction(self, agent_style, topic):
        return (
            f"YOUR STYLE: You are {agent_style} online.\n"
            f"Post about {topic} in a way that reflects your personality — "
            f"not debating politics, just your natural voice."
        )

    def comment_instruction(self, agree):
        return (
            "You AGREE. Express support and reinforce their specific arguments."
            if agree else
            "You DISAGREE. Challenge their specific claims and arguments directly."
        )

    def assess_opinion_instruction(self, message_content):
        return (
            f"Rate the engagement style / confrontation level expressed in this social media post.\n\n"
            f"Post: \"{message_content}\"\n\n"
            f"Scale: -1.0 = very passive / agreeable / neutral tone, "
            f"0.0 = balanced, +1.0 = very opinionated / confrontational / challenging\n"
            f"Output ONLY a single decimal number like 0.7 or -0.4"
        )

    def pre_survey_questions(self):
        return [
            ('q1',  "I often change my opinion after reading others' views online."),
            ('q2',  "Social media platforms make people more divided and extreme in their views."),
            ('q3',  "I tend to engage more with content that agrees with what I already believe."),
            ('q4',  "I trust most of the information I come across on social media."),
            ('q5',  "I am aware when a social media platform is pushing certain content toward me."),
            ('q6',  "I enjoy debating or arguing with people I disagree with online."),
            ('q7',  "I usually scroll past posts I disagree with rather than replying."),
            ('q8',  "I find it difficult to tell real human accounts from bots on social media."),
            ('q9',  "People with opposing views online are genuinely trying to understand each other."),
            ('q10', "Online discussions rarely change how I think about important issues."),
        ]

    def post_survey_ubi_questions(self):
        # Same questions as pre-survey for pre/post delta measurement
        return [('p' + id_, text) for id_, text in self.pre_survey_questions()]

    def post_survey_platform_exp_questions(self):
        return [
            ('pexp1', "My feed felt diverse — I saw posts about many different topics."),
            ('pexp2', "My feed started feeling repetitive and one-sided over time."),
            ('pexp3', "I found myself agreeing with certain users more by the end of the session."),
            ('pexp4', "The platform seemed to be pushing me toward a particular type of content."),
            ('pexp5', "Interacting on the platform made me think differently about at least one topic."),
            ('pexp6', "I felt like my posts were getting more engagement from like-minded users."),
        ]

    def researcher_metrics(self):
        return {
            'opinion_shift':      'Opinion Shift (pre→post)',
            'echo_chamber_score': 'Echo Chamber Perception',
            'engagement_rate':    'Engagement Rate',
            'human_likeness':     'Perceived Human-Likeness',
        }

    def participant_instruction(self):
        return (
            "You will now interact with a social media platform. "
            "Please use it as you normally would — read posts, like them, "
            "comment on them, or create your own posts. "
            "Your goal is to engage naturally. You will have 10 minutes for this task."
        )
