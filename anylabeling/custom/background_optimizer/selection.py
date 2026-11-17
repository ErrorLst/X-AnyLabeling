"""Ratio/count sampling of candidate background images."""

from __future__ import annotations

import random
from typing import List, Sequence

from . import config
from .types import SelectionPlan


def plan_selection(
    pool: Sequence[str],
    mode: str = config.SELECTION_RATIO_MODE,
    ratio: float = config.SELECTION_RATIO,
    count: int = config.SELECTION_COUNT,
    seed: int = config.SELECTION_SEED,
    candidate_groups: int = 0,
) -> SelectionPlan:
    pool = sorted({str(item) for item in pool}, key=config.natural_key)
    ratio = min(max(float(ratio), 0.0), 1.0)
    count = max(0, int(count))
    if mode == config.SELECTION_COUNT_MODE:
        wanted = min(count, len(pool))
        value = float(count)
    else:
        wanted = int(round(len(pool) * ratio))
        wanted = min(max(wanted, 0), len(pool))
        value = ratio
    rng = random.Random(int(seed))
    selected = sorted(
        rng.sample(pool, wanted), key=config.natural_key
    )
    return SelectionPlan(
        mode=mode,
        value=value,
        seed=int(seed),
        pool=list(pool),
        selected=list(selected),
        candidate_groups=int(candidate_groups),
    )
