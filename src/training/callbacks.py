"""[B] Callback hỗ trợ huấn luyện (Early Stopping)."""

from __future__ import annotations


class EarlyStopping:
    """Dừng sớm khi metric kiểm định không cải thiện sau `patience` epoch."""

    def __init__(self, patience: int = 5, mode: str = "max", min_delta: float = 1e-4):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_score: float | None = None
        self.counter = 0

    def step(self, score: float) -> tuple[bool, bool]:
        """Trả về (is_best, should_stop)."""
        if self.best_score is None:
            self.best_score = score
            return True, False

        improved = (
            score > self.best_score + self.min_delta
            if self.mode == "max"
            else score < self.best_score - self.min_delta
        )
        if improved:
            self.best_score = score
            self.counter = 0
            return True, False

        self.counter += 1
        return False, self.counter >= self.patience
