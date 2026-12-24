"""Built-in artifact plugins. Importing this package registers them (see deslopper/artifacts/__init__.py)."""
from . import era_lexicon, profiles, contrast, suite, sentence_mood, academic_discourse, user_corrections  # noqa: F401
from . import discourse_models, opaque_modifiers  # noqa: F401  (model-based and generalized phrase detectors)
