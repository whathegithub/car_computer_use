"""Stage 4: Prefix Freezing for high KV-Cache hit rate (MiniMax Code §3.4)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token estimator (~4 chars/token for mixed EN/XML/JSON)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@dataclass
class PrefixMetrics:
    turns: int = 0
    total_prompt_tokens: int = 0
    cached_prefix_tokens: int = 0
    prefix_mutations: int = 0
    turn_prefix_hashes: list[str] = field(default_factory=list)

    @property
    def cache_hit_rate(self) -> float:
        if self.total_prompt_tokens <= 0:
            return 0.0
        return self.cached_prefix_tokens / self.total_prompt_tokens


class PrefixFreezer:
    """Guarantees an immutable system + tool-schema prefix across turns.

    When `freeze_enabled=True`:
    - System prompt & tool definitions are canonicalized and frozen once at init.
    - All dynamic context (diffs, step counts, screen updates) is strictly appended
      as new messages so the KV-cache prefix stays byte-identical across turns.

    When `freeze_enabled=False` (ablation baseline):
    - Dynamic state (step index / screen summary) is injected into the system prompt,
      simulating naive agents that invalidate KV cache on every turn.
    """

    def __init__(
        self,
        system_prompt: str,
        tools: list[dict[str, Any]],
        freeze_enabled: bool = True,
    ) -> None:
        self.freeze_enabled = freeze_enabled
        self._base_system_prompt = system_prompt
        self._canonical_tools = json.loads(_canonical_json(tools))
        self._tools_serialized = _canonical_json(self._canonical_tools)
        self._frozen_system_hash = hashlib.sha256(
            (self._base_system_prompt + self._tools_serialized).encode("utf-8")
        ).hexdigest()[:16]
        self._prev_serialized_messages: list[str] = []
        self.metrics = PrefixMetrics()

    @property
    def tools(self) -> list[dict[str, Any]]:
        return self._canonical_tools

    def build_messages(
        self,
        history: list[dict[str, Any]],
        dynamic_state_note: str = "",
    ) -> list[dict[str, Any]]:
        """Assemble the turn's message list and record KV-cache prefix reuse metrics."""
        if self.freeze_enabled:
            sys_content = self._base_system_prompt
        else:
            # Naive non-frozen baseline: mutating system prompt each turn busts KV cache.
            sys_content = (
                f"{self._base_system_prompt}\n"
                f"[DYNAMIC_STATE turn={self.metrics.turns + 1} {dynamic_state_note}]"
            )

        messages = [{"role": "system", "content": sys_content}] + list(history)
        self._record_turn(messages)
        return messages

    def _record_turn(self, messages: list[dict[str, Any]]) -> None:
        serialized = [self._tools_serialized] + [_canonical_json(m) for m in messages]
        turn_tokens = sum(estimate_tokens(s) for s in serialized)

        # Compute exact longest common message-level prefix with previous turn
        cached_tokens = 0
        if self._prev_serialized_messages:
            for prev_s, cur_s in zip(self._prev_serialized_messages, serialized):
                if prev_s == cur_s:
                    cached_tokens += estimate_tokens(cur_s)
                else:
                    break

        sys_hash = hashlib.sha256(
            (serialized[0] + serialized[1]).encode("utf-8")
        ).hexdigest()[:16]
        if self.metrics.turn_prefix_hashes and sys_hash != self.metrics.turn_prefix_hashes[-1]:
            self.metrics.prefix_mutations += 1
        self.metrics.turn_prefix_hashes.append(sys_hash)

        self.metrics.turns += 1
        self.metrics.total_prompt_tokens += turn_tokens
        self.metrics.cached_prefix_tokens += cached_tokens
        self._prev_serialized_messages = serialized
