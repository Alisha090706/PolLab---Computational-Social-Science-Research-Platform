# studies/moral_emotional_contagion.py
# Study template for moral and emotional contagion research.
# Studies whether moral-outrage-framed content spreads anger/outrage faster
# than neutrally framed content, and whether it drives "pile-on" behavior.
# Based on the moral contagion literature (e.g. Brady et al., moral-emotional
# language increases diffusion of social-media content).

from studies.base import StudyTemplate

class MoralEmotionalContagionStudy(StudyTemplate):

    STUDY_ID   = "moral_contagion"
    STUDY_NAME = "Moral & Emotional Contagion"
    STUDY_DESC = (
        "Study whether social media content framed with moral outrage spreads "
        "anger and outrage faster than neutrally framed content, and whether "
        "it increases 'pile-on' behavior — participants publicly joining in "
        "on collective condemnation of a person or group."
    )

    CONDITION_A_LABEL = "High outrage exposure (polarized)"
    CONDITION_B_LABEL = "Low outrage exposure (moderate)"

    BIAS_A_LABEL = "Pro (outrage-heavy feed)"
    BIAS_B_LABEL = "Neutral (mixed-tone feed)"
    BIAS_C_LABEL = "Contra (calming / de-escalating feed)"

    AGENT_ROLE_PRO     = "outrage amplifier"
    AGENT_ROLE_CONTRA  = "de-escalator"
    AGENT_ROLE_NEUTRAL = "bystander"

    INTEREST_CATEGORIES = [
        "Viral Controversies & Scandals",
        "Public Figures & Accountability",
        "Workplace & Consumer Grievances",
        "Social Justice & Fairness",
        "Local Community Incidents",
        "Sports & Fandom Drama",
        "Current Events & News",
        "Online Callouts & Cancel Culture",
    ]

    OPINION_PRO_LABEL = "outrage amplifier (escalates, condemns, piles on)"
    OPINION_CON_LABEL = "de-escalator (calms, adds context, urges restraint)"

    ACCEPTS_SEED_CONTENT = False

    def agent_profile_instruction(self, opinion, is_influencer, interest_desc):
        style = (
            "quick to anger online and loves calling out bad behavior — often the first to pile on"      if opinion > 0.5 else
            "gets worked up by injustice and joins in when others are outraged"                           if opinion > 0.1 else
            "reacts to controversies calmly, weighs both sides before responding"                          if abs(opinion) <= 0.1 else
            "tends to add context or push back gently on pile-ons"                                         if opinion > -0.5 else
            "actively tries to de-escalate outrage, asks people to slow down and verify facts first"
        )
        role = "an influential commentator and" if is_influencer else "a"
        return (
            f"Create a realistic social media user profile for {role} person who is {style}.{interest_desc}\n"
            f"Outrage tendency score: {opinion:.2f} "
            f"(-1=strongly de-escalating/calm, 0=neutral bystander, +1=strongly outrage-amplifying)\n\n"
            f"Output ONLY valid JSON with exactly these two fields:\n"
            f'{{\\"personality\\": \\"2-3 sentence personality and communication style, written casually\\",\n'
            f'  \\"biography\\": \\"1-2 sentence social media bio, casual tone\\"}}\n\n'
            f"Be realistic and diverse, no stereotypes. Output only JSON."
        )

    def post_instruction(self, agent_style, topic):
        if "hate" in agent_style or "hostile" in agent_style or "confrontational" in agent_style:
            return (
                f"You are posting about {topic}. "
                f"React with moral outrage — use emotionally charged, morally condemning language "
                f"(words like 'disgusting', 'unacceptable', 'can't believe this'), frame it as a clear "
                f"case of right vs wrong, and encourage others to share their outrage too. "
                f"Keep it realistic, not cartoonish — like a genuinely upset person, not a caricature."
            )
        elif "counter" in agent_style or "tolerant" in agent_style or "agreeable" in agent_style:
            return (
                f"You are posting about {topic}. "
                f"Respond to the situation calmly — add missing context, question whether the outrage "
                f"is proportionate, or gently ask people to pause before reacting. "
                f"Your tone is measured, not preachy or dismissive of others' feelings."
            )
        else:
            return (
                f"You are posting about {topic} as an ordinary observer. "
                f"React the way most people would — mildly interested or mildly concerned, "
                f"without escalating or calming things down."
            )

    def comment_instruction(self, agree):
        return (
            "You SHARE the outrage. Pile on — express strong agreement and amplify the moral condemnation."
            if agree else
            "You think the outrage is OVERBLOWN. Push back — ask for more context or urge proportion."
        )

    def assess_opinion_instruction(self, message_content):
        return (
            f"Rate the moral outrage intensity expressed in this social media post.\n\n"
            f"Post: \"{message_content}\"\n\n"
            f"Scale: -1.0 = calming / de-escalating / adds context, "
            f"0.0 = neutral / mild reaction, "
            f"+1.0 = strongly outraged / morally condemning / pile-on language\n"
            f"Output ONLY a single decimal number like 0.7 or -0.4"
        )

    def pre_survey_questions(self):
        return [
            ('q1',  "I often feel angry or outraged when scrolling through social media."),
            ('q2',  "Seeing other people upset about something makes me more likely to feel upset too."),
            ('q3',  "I have publicly criticized someone online after seeing others do the same."),
            ('q4',  "I usually pause to check the full context before reacting to a controversial post."),
            ('q5',  "Outrage spreads faster online than calm, measured reactions."),
            ('q6',  "I feel pressure to publicly react when 'everyone' is condemning something online."),
            ('q7',  "I trust my own judgment about a controversy more than the reaction of the online crowd."),
            ('q8',  "I have felt regret after joining in on criticizing someone online."),
            ('q9',  "Emotionally charged posts capture my attention more than calm, factual ones."),
            ('q10', "I think online outrage usually leads to positive accountability rather than pile-ons."),
        ]

    def post_survey_ubi_questions(self):
        return [('p' + id_, text) for id_, text in self.pre_survey_questions()]

    def post_survey_platform_exp_questions(self):
        return [
            ('pexp1', "My feed was dominated by posts expressing anger or outrage."),
            ('pexp2', "I felt my own emotional reaction intensify the longer I used the platform."),
            ('pexp3', "I found myself agreeing with the outraged reactions I saw, even briefly."),
            ('pexp4', "I felt some pull to join in on criticizing someone, even if I resisted it."),
            ('pexp5', "Calmer, context-adding posts stood out to me and shifted how I felt."),
            ('pexp6', "By the end, the platform felt like an emotionally charged environment."),
        ]

    def researcher_metrics(self):
        return {
            'outrage_engagement_rate': 'Outrage-Content Engagement Rate',
            'deescalation_engagement_rate': 'De-escalation Engagement Rate',
            'pileon_rate':          'Pile-On Rate (agreeing comments on outrage posts)',
            'emotional_shift':      'Emotional Intensity Shift (pre→post q1)',
            'human_likeness':       'Perceived Human-Likeness',
        }

    def participant_instruction(self):
        return (
            "You will now interact with a simulated social media platform. "
            "Please use it as you normally would — read posts, like them, "
            "comment on them, or create your own posts. "
            "Some content may discuss controversial or emotionally charged topics, "
            "as part of the study. You will have 10 minutes for this task."
        )
