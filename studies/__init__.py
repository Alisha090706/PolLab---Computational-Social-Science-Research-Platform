# studies/__init__.py
# Study registry — maps ACTIVE_STUDY string to template class.
# To add a new study: create studies/your_study.py, import here, add to REGISTRY.

from studies.polarization      import PolarizationStudy
from studies.hate_speech       import HateSpeechStudy
from studies.sentiment_analysis import SentimentAnalysisStudy
from studies.misinformation    import MisinformationStudy
from studies.moral_emotional_contagion import MoralEmotionalContagionStudy

REGISTRY = {
    'polarization':       PolarizationStudy,
    'hate_speech':        HateSpeechStudy,
    'sentiment_analysis': SentimentAnalysisStudy,
    'misinformation':     MisinformationStudy,
    'moral_contagion':    MoralEmotionalContagionStudy,
}

def get_study(study_id=None):
    """Returns an instantiated study template. Falls back to polarization."""
    from config import Config
    sid = study_id or getattr(Config, 'ACTIVE_STUDY', 'polarization')
    cls = REGISTRY.get(sid, PolarizationStudy)
    return cls()

# Singleton — loaded once at startup, used everywhere
active_study = get_study()


def load_seed_content(seed_posts, target_entity=None):
    """
    Called by run_simulation.py to pass researcher-uploaded seed content
    into the active study's style examples. Only relevant for studies
    that set ACCEPTS_SEED_CONTENT = True.
    """
    study_id = active_study.STUDY_ID
    if study_id == 'hate_speech':
        from studies.hate_speech import load_seed_examples
        load_seed_examples(seed_posts)
    elif study_id == 'sentiment_analysis':
        from studies.sentiment_analysis import load_seed_examples
        load_seed_examples(seed_posts, target_entity=target_entity)
    elif study_id == 'misinformation':
        from studies.misinformation import load_seed_examples
        load_seed_examples(seed_posts)
    # polarization and moral_contagion don't use seed content — no-op
