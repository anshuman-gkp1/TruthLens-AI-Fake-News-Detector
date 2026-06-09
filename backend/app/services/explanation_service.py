"""backend/app/services/explanation_service.py"""
import os, sys, asyncio, logging
log = logging.getLogger(__name__)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


async def explain(text: str, method: str = "both") -> dict:
    def _run():
        from ml.explainability.explainer import get_explainer
        explainer = get_explainer()
        result = explainer.explain(text, method=method)
        return result
    return await asyncio.to_thread(_run)
