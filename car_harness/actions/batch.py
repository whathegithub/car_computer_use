"""Stage 3: `car_batch` - execute multi-step action sequences with stop-on-failure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class BatchStepOutcome:
    index: int
    op: str
    ok: bool
    detail: str
    blocked_by_safety: bool = False


@dataclass
class BatchResult:
    completed: int
    total: int
    stopped_reason: str  # "completed" | "error" | "safety_blocked"
    steps: list[BatchStepOutcome] = field(default_factory=list)
    diff_text: str = ""

    def to_summary(self) -> str:
        header = (
            f"[BATCH] {self.completed}/{self.total} steps succeeded "
            f"(status={self.stopped_reason})"
        )
        lines = [header]
        for s in self.steps:
            mark = "OK" if s.ok else ("BLOCKED" if s.blocked_by_safety else "FAIL")
            lines.append(f"  {s.index + 1}. [{mark}] {s.op}: {s.detail}")
        if self.diff_text:
            lines.append(self.diff_text)
        return "\n".join(lines)


def execute_batch(
    steps: list[dict[str, Any]],
    step_executor: Callable[[dict[str, Any]], tuple[bool, str, bool]],
) -> BatchResult:
    """Execute a sequence of action dicts, halting immediately on error or safety block.

    `step_executor(step)` must return `(ok, detail, blocked_by_safety)`.
    """
    outcomes: list[BatchStepOutcome] = []
    completed = 0
    stopped_reason = "completed"

    for idx, step in enumerate(steps):
        op = str(step.get("op") or step.get("action") or "unknown")
        ok, detail, blocked = step_executor(step)
        outcomes.append(
            BatchStepOutcome(
                index=idx,
                op=op,
                ok=ok,
                detail=detail,
                blocked_by_safety=blocked,
            )
        )
        if not ok:
            stopped_reason = "safety_blocked" if blocked else "error"
            break
        completed += 1

    return BatchResult(
        completed=completed,
        total=len(steps),
        stopped_reason=stopped_reason,
        steps=outcomes,
    )
