# cost-aware-agent-router

Route to the cheapest model that can do the job, priced **end to end**, with a
ceiling that holds on the first call rather than the second.

Both of those are written against bugs I found auditing a production agent spend
guard. Neither is hypothetical.

```
task                          by tokens        end to end       delta
--------------------------------------------------------------------------
summarise a short email       small $0.00039   small $0.00039   same
answer from a 400-doc corpus  small $0.03868   mid   $0.01850   +$0.02017  <-
multi-step tool workflow      small $0.03775   mid   $0.03000   +$0.00775  <-
voice turn, 30s of audio      small $0.01870   small $0.01870   same

disagreed on 2/4 tasks
```

`python3 bench/run.py`, no API key, no spend.

## 1. The model call is not the cost

Routing on `$/1M tokens` is the obvious approach and it is wrong whenever the
non-model legs differ between candidates — which is most of the time in a real
agent. A weak model flails: more retrieval rounds, more reranked documents, more
tool calls to land the same answer. **On two of four tasks the token-price
router picks the more expensive path**, by up to $0.02 a call.

The same hole sinks budgets. I measured a production guard enforcing a $0.10
ceiling correctly on the LLM line while real spend was **$0.21** — the model was
roughly 42% of a voice turn and the rest went to speech-to-text, text-to-speech
and telephony. The guard was not wrong about the number it counted. It was wrong
about which numbers existed.

**On the voice turn here the model is 27% of the decision**, and that share moves
per task: over 90% for plain text, under 50% with audio. So no fixed correction
factor fixes it. A caller cannot multiply their ceiling by a constant when the
constant changes per request — which is the argument for counting the rest
rather than approximating it.

## 2. A ceiling that learns from history is unenforced on the first wave

The guard I audited defaulted its reservation to *what the last call cost*.
Before the first call that is `$0.00`, so the opening wave of concurrent work
reserved nothing, every caller cleared the same empty total, and:

```
estimate-from-history : 100/100 admitted, spent $1.2500 on a $0.10 ceiling = 12.5x
required estimate     :   8/100 admitted, spent $0.1000                    =  1.0x
```

Its docstring called it "the concurrency-safe enforcement path", and it is —
from the second call onward.

So `Budget.reserve()` **requires** a positive estimate and raises on `0.0`.
There is no estimate-from-history default, because history does not exist when
you need it most. The reservation is taken under the same lock as the ceiling
check, so N callers cannot clear a stale total.

**The in-flight delay in that benchmark is load-bearing.** Without it each turn
settles before the next one checks, and a completely broken guard measures as
correct. My first version of this benchmark had no delay and reported 0.6x — the
bug was invisible. That is also how I nearly missed it in the original audit.

## Leaked reservations

A reservation whose settle never runs holds its estimate forever, and the guard
I studied had no way to reclaim it — survivable in a batch job, not in a
long-running service. `Budget.hold()` is a context manager that always gives the
hold back:

```python
with budget.hold(decision.est_total) as res:
    result = call_model(...)          # raises? the hold is still released
    res.settle(actual_cost)
```

## Using it

```python
from router.budget import Budget
from router.cost import Usage
from router.router import Task, run

budget = Budget(limit_usd=5.00)
task = Task("answer from the corpus", needs={
    "small": Usage(prompt_tokens=2_000, completion_tokens=300,
                   retrieval_queries=12, reranked_docs=1_200, tool_calls=6),
    "mid":   Usage(prompt_tokens=3_000, completion_tokens=400,
                   retrieval_queries=2, reranked_docs=60, tool_calls=1),
})
decision, spent = run(task, budget)     # picks 'mid': cheaper once the legs count
```

## Running it

```bash
pip install pytest
python3 bench/run.py          # both measurements, deterministic
python3 -m pytest tests/ -q   # 10 tests, one per claim above
```

## Layout

| path | what |
|---|---|
| `src/router/cost.py` | end-to-end pricing: tokens, retrieval, rerank, tools, audio |
| `src/router/budget.py` | the ceiling; required estimates, atomic reserve, leak-proof holds |
| `src/router/router.py` | `route` (end to end) and `route_by_token_price` (the baseline) |
| `bench/run.py` | the routing table and the first-wave concurrency measurement |
| `tests/` | 10 tests, including one that fails if the in-flight delay is removed |

Prices live in `cost.py` as two dicts and are meant to be replaced with a real
rate card.
