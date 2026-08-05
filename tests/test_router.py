"""One test per claim the README makes."""

from __future__ import annotations

import pathlib
import sys
import threading
import time

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from router.budget import Budget, BudgetExceeded  # noqa: E402
from router.cost import Usage  # noqa: E402
from router.router import Task, route, route_by_token_price  # noqa: E402

FLAILING = Task("weak model needs more tools", {
    "small": Usage(prompt_tokens=4_000, completion_tokens=600, tool_calls=24),
    "mid":   Usage(prompt_tokens=5_000, completion_tokens=700, tool_calls=3),
})


# ── cost ─────────────────────────────────────────────────────────────────────

def test_model_is_a_minority_of_a_voice_turn():
    """README: on a voice turn the model is a minority of the spend."""
    u = Usage(prompt_tokens=1_200, completion_tokens=200,
              stt_minutes=0.5, tts_minutes=0.5, telephony_minutes=0.5)
    assert u.model_share("mid") < 0.5


def test_model_share_moves_with_the_task():
    """README: no fixed correction factor works, because the share is not fixed."""
    text_only = Usage(prompt_tokens=1_200, completion_tokens=200)
    voice = Usage(prompt_tokens=1_200, completion_tokens=200,
                  stt_minutes=0.5, tts_minutes=0.5, telephony_minutes=0.5)
    assert text_only.model_share("mid") > 0.9
    assert voice.model_share("mid") < 0.5


# ── routing ──────────────────────────────────────────────────────────────────

def test_token_price_routing_picks_the_pricier_path():
    """README: a $/1M comparison cannot see the non-model legs."""
    naive, full = route_by_token_price(FLAILING), route(FLAILING)
    assert naive.tier == "small"
    assert full.tier == "mid"
    assert naive.estimated.total(naive.tier) > full.est_total


def test_they_agree_when_the_legs_are_identical():
    """The naive route is not always wrong; it is wrong when the legs differ."""
    same = Task("same legs", {
        "small": Usage(prompt_tokens=800, completion_tokens=150),
        "mid":   Usage(prompt_tokens=800, completion_tokens=150),
    })
    assert route_by_token_price(same).tier == route(same).tier


def test_confidence_floor_excludes_a_tier():
    t = Task("needs quality", {
        "small": Usage(prompt_tokens=1_000, completion_tokens=100),
        "mid":   Usage(prompt_tokens=1_000, completion_tokens=100),
    }, confidence={"small": 0.4, "mid": 0.9})
    assert route(t, min_confidence=0.8).tier == "mid"


# ── budget ───────────────────────────────────────────────────────────────────

def test_a_zero_estimate_is_refused():
    """README: accepting 0.0 reintroduces the hole this class closes."""
    with pytest.raises(ValueError, match="estimate must be positive"):
        Budget(limit_usd=1.0).reserve(0.0)


def test_ceiling_holds_on_the_first_concurrent_wave():
    """README: the failure is on the FIRST wave, before any history exists.

    The in-flight sleep is load-bearing. Without it each turn settles before the
    next one checks, and even a broken guard looks correct.
    """
    CEILING, PER_TURN, N = 0.10, 0.0125, 60
    budget = Budget(limit_usd=CEILING)
    gate = threading.Barrier(N)

    def turn():
        gate.wait()
        try:
            with budget.hold(PER_TURN) as res:
                time.sleep(0.05)
                res.settle(PER_TURN)
        except BudgetExceeded:
            pass

    ts = [threading.Thread(target=turn) for _ in range(N)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert budget.spent_usd <= CEILING + 1e-9
    assert budget._peak_reserved <= CEILING + 1e-9


def test_hold_releases_on_exception():
    """A leaked reservation shrinks the ceiling for the life of the process."""
    budget = Budget(limit_usd=1.0)
    with pytest.raises(RuntimeError, match="boom"):
        with budget.hold(0.5):
            raise RuntimeError("boom")
    assert budget.remaining_usd == pytest.approx(1.0)


def test_double_settle_is_refused():
    budget = Budget(limit_usd=1.0)
    res = budget.reserve(0.1)
    res.settle(0.1)
    with pytest.raises(RuntimeError, match="already settled"):
        res.settle(0.1)


def test_settling_less_than_reserved_returns_the_difference():
    budget = Budget(limit_usd=1.0)
    with budget.hold(0.30) as res:
        res.settle(0.10)
    assert budget.spent_usd == pytest.approx(0.10)
    assert budget.remaining_usd == pytest.approx(0.90)
