"""Pick the cheapest model tier that can do the task, priced end to end.

Routing on the model's token price is the obvious thing and it is wrong whenever
the non-model legs differ between candidates, which is most of the time in a
real agent. A task that needs deep retrieval on the small model and none on the
large one can cost *more* on the small model, and a router comparing $/1M tokens
will never see it.

So the comparison is on `Usage.total(tier)`, which prices retrieval, reranking,
tool calls and any audio legs alongside the tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .budget import Budget, BudgetExceeded
from .cost import MODELS, Decision, Usage


@dataclass(frozen=True)
class Task:
    """One unit of work, and what each tier would need to do it.

    `needs` maps tier -> the usage that tier requires. A weaker model often needs
    more retrieval and more tool calls to reach the same answer, which is exactly
    the effect a token-price comparison misses.
    """

    name: str
    needs: dict[str, Usage]
    min_tier: str = "small"
    confidence: dict[str, float] = None  # tier -> expected quality, 0..1

    def tiers_from_min(self) -> list[str]:
        order = list(MODELS)
        return order[order.index(self.min_tier):]


def route(task: Task, *, min_confidence: float = 0.0) -> Decision:
    """Cheapest tier, priced end to end, that clears `min_confidence`."""
    best: Decision | None = None
    for tier in task.tiers_from_min():
        usage = task.needs.get(tier)
        if usage is None:
            continue
        conf = (task.confidence or {}).get(tier, 1.0)
        if conf < min_confidence:
            continue
        cand = Decision(tier, usage, reason=f"cheapest end-to-end at confidence>={min_confidence}")
        if best is None or cand.est_total < best.est_total:
            best = cand
    if best is None:
        raise ValueError(f"no tier for {task.name!r} meets confidence {min_confidence}")
    return best


def route_by_token_price(task: Task) -> Decision:
    """The naive baseline: compare $/1M tokens, ignore everything else.

    Kept so the benchmark can measure how often it disagrees with `route`, and
    what that disagreement costs.
    """
    best: Decision | None = None
    for tier in task.tiers_from_min():
        usage = task.needs.get(tier)
        if usage is None:
            continue
        model_only = usage.model_cost(tier)
        cand = Decision(tier, usage, reason="cheapest model tokens")
        if best is None or model_only < best.estimated.model_cost(best.tier):
            best = cand
    if best is None:
        raise ValueError(f"no tier for {task.name!r}")
    return best


def run(task: Task, budget: Budget, *, min_confidence: float = 0.0,
        actual: Usage | None = None) -> tuple[Decision, float]:
    """Route, reserve the estimate, then settle the real cost.

    The reservation is taken from the *estimate for this request*, never from
    what the last one happened to cost.
    """
    decision = route(task, min_confidence=min_confidence)
    with budget.hold(decision.est_total) as res:
        spent = (actual or decision.estimated).total(decision.tier)
        res.settle(spent)
    return decision, spent


def try_run(task: Task, budget: Budget, **kw) -> tuple[Decision | None, float]:
    """Same, but returns (None, 0.0) instead of raising when the ceiling blocks."""
    try:
        return run(task, budget, **kw)
    except BudgetExceeded:
        return None, 0.0
