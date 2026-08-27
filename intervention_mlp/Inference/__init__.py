"""Inference package: easy-to-use intervention scoring from policy hidden states.

Relative imports only, so the folder also works when copied out of the repo
and imported under any package name.
"""

from .intervention_scorer import DEFAULT_MODEL, InterventionScorer

__all__ = ["InterventionScorer", "DEFAULT_MODEL"]
