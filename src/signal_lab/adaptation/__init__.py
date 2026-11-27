"""SIGNAL.ADAPT: Budget-aware drift-triggered and scheduled model adaptation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AdaptationBudget:
    """Tracks permitted model updates to enforce fair comparisons across strategies."""

    max_updates: int
    used_updates: int = 0

    @property
    def remaining(self) -> int:
        return max(self.max_updates - self.used_updates, 0)

    def can_update(self) -> bool:
        return self.used_updates < self.max_updates

    def consume(self) -> bool:
        if not self.can_update():
            return False
        self.used_updates += 1
        return True


def should_trigger_drift_retrain(
    drift_score: float,
    threshold: float,
    budget: AdaptationBudget,
) -> bool:
    """Return True if drift exceeds threshold and adaptation budget remains."""
    return drift_score >= threshold and budget.can_update()
