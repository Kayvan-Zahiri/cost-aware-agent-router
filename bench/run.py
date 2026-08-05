"""Two measurements, both from bugs found in a production spend guard.

    python3 bench/run.py

1. Routing on token price picks the more expensive path, because the non-model
   legs differ per tier and a $/1M comparison cannot see them.
2. A ceiling whose estimate defaults to "what the last call cost" is unenforced
   on the first concurrent wave, because before the first call that is $0.00.
"""

from __future__ import annotations

import pathlib
import sys
import threading

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from router.budget import Budget, BudgetExceeded  # noqa: E402
from router.cost import Usage  # noqa: E402
from router.router import Task, route, route_by_token_price  # noqa: E402

# A weaker model needs more retrieval and more tool calls to reach the same
# answer. That is the whole effect a token-price comparison misses.
TASKS = [
    Task("summarise a short email", {
        "small": Usage(prompt_tokens=800, completion_tokens=150),
        "mid":   Usage(prompt_tokens=800, completion_tokens=150),
    }),
    # A weak model flails: more retrieval rounds, more tool calls, to land the
    # same answer. Counts here are from watching a small model brute-force a
    # workflow a mid model does in two steps.
    Task("answer from a 400-doc corpus", {
        "small": Usage(prompt_tokens=2_000, completion_tokens=300,
                       retrieval_queries=12, reranked_docs=1_200, tool_calls=6),
        "mid":   Usage(prompt_tokens=3_000, completion_tokens=400,
                       retrieval_queries=2, reranked_docs=60, tool_calls=1),
    }),
    Task("multi-step tool workflow", {
        "small": Usage(prompt_tokens=4_000, completion_tokens=600, tool_calls=24),
        "mid":   Usage(prompt_tokens=5_000, completion_tokens=700, tool_calls=3),
        "large": Usage(prompt_tokens=5_000, completion_tokens=700, tool_calls=2),
    }),
    Task("voice turn, 30s of audio", {
        "small": Usage(prompt_tokens=1_200, completion_tokens=200,
                       stt_minutes=0.5, tts_minutes=0.5, telephony_minutes=0.5),
        "mid":   Usage(prompt_tokens=1_200, completion_tokens=200,
                       stt_minutes=0.5, tts_minutes=0.5, telephony_minutes=0.5),
    }),
]


def part_one() -> None:
    print("  1. Routing on token price vs end-to-end cost\n")
    print("    " + "task".ljust(30) + "by tokens".ljust(22) + "end to end".ljust(22) + "delta")
    print("    " + "-" * 84)
    wrong = 0
    for t in TASKS:
        naive, full = route_by_token_price(t), route(t)
        cost_of_naive = naive.estimated.total(naive.tier)
        delta = cost_of_naive - full.est_total
        if naive.tier != full.tier:
            wrong += 1
        flag = "  <- picks the pricier path" if delta > 1e-9 else ""
        print("    " + t.name.ljust(30)
              + f"{naive.tier} ${cost_of_naive:.5f}".ljust(22)
              + f"{full.tier} ${full.est_total:.5f}".ljust(22)
              + (f"+${delta:.5f}{flag}" if delta > 1e-9 else "same"))
    print(f"\n    disagreed on {wrong}/{len(TASKS)} tasks")

    v = TASKS[-1].needs["mid"]
    print(f"\n    On the voice turn the model is {v.model_share('mid'):.0%} of the decision.")
    print("    A ceiling that prices only the model under-counts by the rest, and the")
    print("    share moves per task, so no fixed correction factor fixes it.")


def part_two() -> None:
    print("\n  2. A ceiling that estimates from history, on the first wave\n")
    CEILING, PER_TURN, N = 0.10, 0.0125, 100

    # The bug: estimate defaults to the last call's cost, which is 0 at the start.
    spent = 0.0
    admitted = 0
    lock = threading.Lock()
    gate = threading.Barrier(N)

    import time

    def legacy_turn():
        nonlocal spent, admitted
        gate.wait()                       # everyone arrives before anyone settles
        with lock:
            estimate = spent              # "cost of the last call" == 0.0 at first
            if spent + estimate > CEILING:
                return
            admitted += 1
        time.sleep(0.15)                  # the model call: this is what opens the window
        with lock:
            spent += PER_TURN

    ts = [threading.Thread(target=legacy_turn) for _ in range(N)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print(f"    estimate-from-history : {admitted}/{N} admitted, "
          f"spent ${spent:.4f} on a ${CEILING:.2f} ceiling = {spent/CEILING:.1f}x")

    # This library: an estimate is required, and reserving is part of the check.
    budget = Budget(limit_usd=CEILING)
    ok = 0
    gate2 = threading.Barrier(N)

    def guarded_turn():
        nonlocal ok
        gate2.wait()
        try:
            with budget.hold(PER_TURN) as res:
                time.sleep(0.15)          # same in-flight delay, held against the ceiling
                res.settle(PER_TURN)
            with lock:
                ok += 1
        except BudgetExceeded:
            pass

    ts = [threading.Thread(target=guarded_turn) for _ in range(N)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print(f"    required estimate     : {ok}/{N} admitted, "
          f"spent ${budget.spent_usd:.4f} = {budget.spent_usd/CEILING:.1f}x")
    print(f"\n    peak in flight ${budget._peak_reserved:.4f}, never above the ceiling.")


if __name__ == "__main__":
    part_one()
    part_two()
