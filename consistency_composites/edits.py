from __future__ import annotations

"""Canonical edit prompts and order generation for the experiment."""

from typing import Dict, List

import numpy as np

_PRESERVE = "preserve face identity and facial structure"
_SKETCH_CONSTRAINTS = (
    "stay true to the original sketch lines, stroke quality, proportions, and shading style; "
    "do NOT convert the sketch into a photorealistic image; respect the drawn medium"
)

_EDIT_GUIDANCE: Dict[str, str] = {
    "eyes": "make the eyes slightly narrower and more slanted while keeping the eyebrow arches and pupil placement unchanged",
    "nose": "narrow the nose and subtly shorten it without shifting the bridge or nostril alignment",
    "mouth": "increase lip thickness and add a mild smile curvature but maintain the original mouth placement",
    "hair": "change hairstyle to medium-length wavy hair while preserving the outline and flow of the sketch strokes",
    "feature": "add a small scar above the left eyebrow without altering the surrounding facial planes",
}


def _build_prompt(detail: str) -> str:
    """Combine region-specific detail with preservation clauses."""
    return f"{detail}; {_PRESERVE}; {_SKETCH_CONSTRAINTS}"


EDIT_PROMPTS: Dict[str, str] = {key: _build_prompt(value) for key, value in _EDIT_GUIDANCE.items()}


def default_edit_orders(n_orders: int = 5) -> List[List[str]]:
    """Generate reproducible random permutations of edit keys."""
    edits = list(EDIT_PROMPTS.keys())
    orders: List[List[str]] = []
    rng = np.random.default_rng(0)
    for _ in range(n_orders):
        rng.shuffle(edits)
        orders.append(edits.copy())
    return orders
