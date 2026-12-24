"""MCP adapter for the strict full-mode Deslopper library."""
import os
import tempfile

from deslopper import paragraph_loop
from deslopper.artifacts import load_artifacts
from deslop_fullmode import __version__  # noqa: F401
from deslop_fullmode.analysis import (analyze_document as _analyze,
                                      load_reference_register, make_analyzer)
from deslop_fullmode import coarse_to_fine
from deslop_fullmode.providers import get_provider


def _kit(text, paper_id="mcp", section=None):
    analyzer, failure = make_analyzer()
    reference, register = load_reference_register()
    artifacts = load_artifacts()
    result = _analyze(text, paper_id=paper_id, analyzer=analyzer,
                      artifacts=artifacts, reference=reference,
                      register=register, section=section)
    if failure:
        result["execution_failures"].insert(0, failure)
    kit = (analyzer, reference, register, artifacts,
           paragraph_loop.paper_vocabulary(text))
    return result, kit


def analyze_document(text, section=None, paper_id="mcp"):
    result, _analyzer_kit = _kit(text, paper_id=paper_id, section=section)
    return result


def deslop_document(text, provider=None, model=None, fake_mode="safe",
                    critic_provider=None, critic_model=None,
                    second_critic_provider=None, second_critic_model=None,
                    reference_corpus=None, section=None, paper_id="mcp",
                    region=None, profile=None, work_dir=None, max_usd=None,
                    max_minutes=None, experimental_closure_loop=False):
    """Revise a complete document through the one public coarse-to-fine workflow."""
    if not provider:
        raise ValueError("options.provider is required")
    reference_corpus = reference_corpus or os.environ.get("DESLOP_REFERENCE_CORPUS")
    if not reference_corpus:
        raise ValueError("options.reference_corpus is required")
    result, _analyzer_kit = _kit(text, paper_id=paper_id, section=section)
    kwargs = ({"mode": fake_mode} if provider == "fake" else
              {"model": model, "region": region, "profile": profile,
               "max_tokens": 5000, "temperature": None})
    model_provider = get_provider(provider, **kwargs)

    def run(destination):
        final, report = coarse_to_fine.rewrite_document(
            text, result, model_provider, destination, reference_corpus,
            max_usd=max_usd, max_minutes=max_minutes)
        return final, report

    if work_dir:
        os.makedirs(work_dir, exist_ok=True)
        final, report = run(work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="deslopper-mcp-") as temporary:
            final, report = run(temporary)
    return {"text": final, "provider": model_provider.describe(),
            "analysis": result, "sections": report["sections"],
            "summary": report["summary"], "call_ledger": report["call_ledger"]}
