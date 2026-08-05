"""What a decision actually costs, not what the model call costs.

The mistake this library exists to avoid: pricing the LLM and calling it the
budget. I measured this on a production voice-agent spend guard — it enforced a
$0.10 ceiling correctly on the LLM line while the real spend was $0.21, because
the LLM was only ~42% of a voice turn and the rest went to speech-to-text,
text-to-speech and telephony. The ceiling was not wrong about the number it
counted. It was wrong about which numbers there were.

The same hole appears in any router that picks a model by token price. Retrieval,
tool calls, reranking and egress are all real money, they vary per task, and a
router blind to them will confidently choose the more expensive path.

Prices are per 1M tokens for models, per call for everything else, and live in
one place so they can be replaced with a customer's real rate card.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ── model tiers: (input $/1M, output $/1M) ───────────────────────────────────
MODELS: dict[str, tuple[float, float]] = {
    "small": (0.25, 1.25),
    "mid": (3.00, 15.00),
    "large": (15.00, 75.00),
}

# ── everything the model call is not, $ per unit ─────────────────────────────
UNIT_COSTS: dict[str, float] = {
    "retrieval_query": 0.00040,    # vector search, per query
    "rerank_doc": 0.00002,         # cross-encoder, per document
    "tool_call": 0.00150,          # a paid third-party API
    "stt_minute": 0.00430,         # speech to text
    "tts_minute": 0.01800,         # text to speech
    "telephony_minute": 0.01400,   # carrier leg
}


@dataclass(frozen=True)
class Usage:
    """Everything one decision consumed, model and otherwise."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieval_queries: int = 0
    reranked_docs: int = 0
    tool_calls: int = 0
    stt_minutes: float = 0.0
    tts_minutes: float = 0.0
    telephony_minutes: float = 0.0

    def model_cost(self, tier: str) -> float:
        inp, out = MODELS[tier]
        return (self.prompt_tokens / 1e6) * inp + (self.completion_tokens / 1e6) * out

    def other_cost(self) -> float:
        u = UNIT_COSTS
        return (
            self.retrieval_queries * u["retrieval_query"]
            + self.reranked_docs * u["rerank_doc"]
            + self.tool_calls * u["tool_call"]
            + self.stt_minutes * u["stt_minute"]
            + self.tts_minutes * u["tts_minute"]
            + self.telephony_minutes * u["telephony_minute"]
        )

    def total(self, tier: str) -> float:
        return self.model_cost(tier) + self.other_cost()

    def model_share(self, tier: str) -> float:
        """Fraction of the decision that is the model call.

        This is the number that makes an LLM-only budget wrong, and it is not a
        constant: it moves with the task, the tools and the deployment. That
        variance is the argument for counting the rest rather than applying a
        fixed correction factor — a caller cannot correct for a multiplier that
        changes per request.
        """
        t = self.total(tier)
        return self.model_cost(tier) / t if t else 0.0


@dataclass
class Decision:
    """A routing choice and what it was expected to cost."""

    tier: str
    estimated: Usage
    reason: str
    est_total: float = field(init=False)

    def __post_init__(self) -> None:
        self.est_total = self.estimated.total(self.tier)
