# studies/base.py
# Abstract base class for all study templates.
# To add a new study type, subclass StudyTemplate and implement all methods.

class StudyTemplate:
    # ── Identity ──────────────────────────────────────────────────
    STUDY_ID   = "base"
    STUDY_NAME = "Base Study"
    STUDY_DESC = "Generic social media study."

    # ── Experimental conditions ───────────────────────────────────
    # Labels shown in researcher dashboard
    CONDITION_A_LABEL = "Polarized"
    CONDITION_B_LABEL = "Moderate"

    BIAS_A_LABEL = "Pro"
    BIAS_B_LABEL = "Neutral"
    BIAS_C_LABEL = "Contra"

    # ── Agent roles ───────────────────────────────────────────────
    # Each study defines what bot roles exist and how opinion score maps to them
    # opinion > 0  → role_pro
    # opinion < 0  → role_contra
    # opinion ~0   → role_neutral
    AGENT_ROLE_PRO     = "pro"
    AGENT_ROLE_CONTRA  = "contra"
    AGENT_ROLE_NEUTRAL = "neutral"

    # ── Interest categories ───────────────────────────────────────
    # What topics bots can post about in this study
    INTEREST_CATEGORIES = []

    # ── Opinion scale ─────────────────────────────────────────────
    OPINION_PRO_LABEL = "pro"
    OPINION_CON_LABEL = "contra"

    # ── LLM prompt instructions ───────────────────────────────────
    def agent_profile_instruction(self, opinion, is_influencer, interest_desc):
        raise NotImplementedError

    def post_instruction(self, agent_style, topic):
        raise NotImplementedError

    def comment_instruction(self, agree):
        raise NotImplementedError

    def assess_opinion_instruction(self, message_content):
        raise NotImplementedError

    # ── Survey questions ──────────────────────────────────────────
    def pre_survey_questions(self):
        """Returns list of (id, question_text) tuples."""
        raise NotImplementedError

    def post_survey_ubi_questions(self):
        """Same questions as pre-survey for pre/post comparison."""
        raise NotImplementedError

    def post_survey_platform_exp_questions(self):
        """Platform experience questions specific to this study."""
        raise NotImplementedError

    # ── Researcher dashboard labels ───────────────────────────────
    def researcher_metrics(self):
        """Returns dict of metric_key -> display_label for researcher dashboard."""
        return {}

    # ── Participant instructions ───────────────────────────────────
    def participant_instruction(self):
        """Shown to participant before interaction phase."""
        return "Please interact with the platform naturally."

    # ── Seed content ──────────────────────────────────────────────
    ACCEPTS_SEED_CONTENT = False
    SEED_CONTENT_LABEL   = "Upload seed posts (CSV)"
