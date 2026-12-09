"""Stage 2: Semantic Diff between pre-action and post-action accessibility trees."""

from __future__ import annotations

from dataclasses import dataclass, field

from .tree import CompactNode, CompactTree


@dataclass
class NodeChange:
    key: str
    ref: str
    changes: list[str]
    after_line: str


@dataclass
class SemanticDiff:
    added: list[CompactNode] = field(default_factory=list)
    removed: list[CompactNode] = field(default_factory=list)
    changed: list[NodeChange] = field(default_factory=list)
    screen_changed: bool = False
    after_tree: CompactTree | None = None

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)

    def render(self) -> str:
        """Render a concise token-efficient diff string for the LLM."""
        if self.is_empty:
            return "[UI_DIFF] No visible UI changes."

        # If a major screen transition occurred, return the compact tree of the new screen
        # rather than listing dozens of removed + added lines.
        if self.screen_changed and self.after_tree is not None:
            return (
                f"[UI_DIFF: SCREEN_TRANSITION] (+{len(self.added)}/-{len(self.removed)} nodes)\n"
                + self.after_tree.render()
            )

        lines: list[str] = ["[UI_DIFF]"]
        for ch in self.changed:
            lines.append(f"~ {ch.after_line}  ({'; '.join(ch.changes)})")
        for node in self.added:
            lines.append(f"+ {node.to_compact_line()}")
        for node in self.removed:
            label = node.label or node.short_id or node.role
            lines.append(f"- [{node.role}] \"{label}\" id={node.short_id}")
        return "\n".join(lines)


def compute_semantic_diff(
    before: CompactTree,
    after: CompactTree,
    screen_transition_threshold: float = 0.55,
) -> SemanticDiff:
    """Compute semantic diff (added / removed / changed) between two CompactTrees."""
    before_map = {n.semantic_key: n for n in before.nodes}
    after_map = {n.semantic_key: n for n in after.nodes}

    added: list[CompactNode] = []
    removed: list[CompactNode] = []
    changed: list[NodeChange] = []

    for key, a_node in after_map.items():
        b_node = before_map.get(key)
        if b_node is None:
            added.append(a_node)
            continue
        diffs: list[str] = []
        if b_node.text != a_node.text:
            diffs.append(f'text: "{b_node.text}" -> "{a_node.text}"')
        if b_node.content_desc != a_node.content_desc:
            diffs.append(f'desc: "{b_node.content_desc}" -> "{a_node.content_desc}"')
        if b_node.checked != a_node.checked:
            diffs.append(f"checked: {b_node.checked} -> {a_node.checked}")
        if b_node.enabled != a_node.enabled:
            diffs.append(f"enabled: {b_node.enabled} -> {a_node.enabled}")
        if b_node.focused != a_node.focused:
            diffs.append(f"focused: {b_node.focused} -> {a_node.focused}")
        if diffs:
            changed.append(
                NodeChange(
                    key=key,
                    ref=a_node.ref,
                    changes=diffs,
                    after_line=a_node.to_compact_line(),
                )
            )

    for key, b_node in before_map.items():
        if key not in after_map:
            removed.append(b_node)

    total_union = max(1, len(set(before_map) | set(after_map)))
    churn_ratio = (len(added) + len(removed)) / total_union
    screen_changed = churn_ratio >= screen_transition_threshold

    return SemanticDiff(
        added=added,
        removed=removed,
        changed=changed,
        screen_changed=screen_changed,
        after_tree=after,
    )
