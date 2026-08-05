"""A ceiling that holds on the first call, not just after the first call.

The bug this is written against, found in a production spend guard: its
`reserve()` defaulted the estimate to the cost of the *last* call, which is
$0.00 before anything has run. So the first wave of concurrent work reserved
nothing, every caller cleared the same empty total, and a $0.10 ceiling took
$1.25 of spend from 100 parallel turns. The docstring described it as "the
concurrency-safe enforcement path", and it is — from the second call onward.

Two rules follow:

  1. An estimate is required. There is no "estimate from history" default,
     because history does not exist when you need it most. Callers price the
     request they are about to send.
  2. The reservation is taken under the same lock as the ceiling check, so N
     callers cannot all clear a stale total.

Reservations are released explicitly, and a context manager is provided so the
common path cannot leak one. A leaked reservation permanently shrinks the
budget with no way to reclaim it — the guard I studied had no recovery path at
all, which is survivable in a batch job and not in a long-running service.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    def __init__(self, requested: float, spent: float, reserved: float, limit: float):
        self.requested, self.spent, self.reserved, self.limit = requested, spent, reserved, limit
        super().__init__(
            f"reserving ${requested:.6f} would cross the ceiling: "
            f"spent ${spent:.6f} + in flight ${reserved:.6f} of ${limit:.6f}"
        )


@dataclass
class Reservation:
    amount: float
    _budget: "Budget"
    _settled: bool = False

    def settle(self, actual: float) -> None:
        self._budget._settle(self, actual)

    def release(self) -> None:
        self._budget._settle(self, 0.0)


@dataclass
class Budget:
    """A spend ceiling enforced across concurrent callers."""

    limit_usd: float
    spent_usd: float = 0.0
    _reserved: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _peak_reserved: float = 0.0

    def reserve(self, estimate: float) -> Reservation:
        """Hold `estimate` against the ceiling, or raise.

        `estimate` is required and must be positive. Accepting 0.0 would
        reintroduce exactly the hole this class exists to close.
        """
        if estimate <= 0:
            raise ValueError(
                "estimate must be positive; a zero reservation enforces nothing. "
                "Price the request you are about to send."
            )
        with self._lock:
            committed = self.spent_usd + self._reserved
            if committed + estimate > self.limit_usd:
                raise BudgetExceeded(estimate, self.spent_usd, self._reserved, self.limit_usd)
            self._reserved += estimate
            self._peak_reserved = max(self._peak_reserved, self._reserved)
            return Reservation(estimate, self)

    def _settle(self, res: Reservation, actual: float) -> None:
        with self._lock:
            if res._settled:
                raise RuntimeError("reservation already settled")
            res._settled = True
            self._reserved -= res.amount
            if self._reserved < 0:      # float drift only; never a real negative
                self._reserved = 0.0
            self.spent_usd += actual

    @contextmanager
    def hold(self, estimate: float):
        """Reserve, yield, and always give the hold back.

        Without this, an exception between reserve and settle leaks the
        reservation forever and the ceiling shrinks for the life of the process.
        """
        res = self.reserve(estimate)
        try:
            yield res
        finally:
            if not res._settled:
                res.release()

    @property
    def remaining_usd(self) -> float:
        with self._lock:
            return self.limit_usd - self.spent_usd - self._reserved
