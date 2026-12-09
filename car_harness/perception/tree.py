"""Stage 2: Compress verbose Android uiautomator XML into short-ref compact lines."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

_BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")


def _short_class(cls: str) -> str:
    if not cls:
        return "View"
    return cls.rsplit(".", 1)[-1]


def _short_id(resource_id: str) -> str:
    if not resource_id:
        return ""
    if ":id/" in resource_id:
        return resource_id.split(":id/", 1)[1]
    return resource_id


def _parse_bounds(bounds_str: str) -> tuple[int, int, int, int]:
    m = _BOUNDS_RE.match(bounds_str or "")
    if not m:
        return (0, 0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))


@dataclass(frozen=True)
class CompactNode:
    ref: str
    role: str
    text: str
    content_desc: str
    resource_id: str
    bounds: tuple[int, int, int, int]
    clickable: bool = False
    scrollable: bool = False
    checkable: bool = False
    checked: bool = False
    enabled: bool = True
    focused: bool = False

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bounds
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def short_id(self) -> str:
        return _short_id(self.resource_id)

    @property
    def label(self) -> str:
        if self.text and self.content_desc and self.text != self.content_desc:
            return f"{self.text} ({self.content_desc})"
        return self.text or self.content_desc

    @property
    def semantic_key(self) -> str:
        """Stable identity key used for Semantic Diff across frames."""
        if self.resource_id:
            return self.resource_id
        x1, y1, x2, y2 = self.bounds
        return f"{self.role}|{self.content_desc}|{x1 // 20},{y1 // 20},{x2 // 20},{y2 // 20}"

    def to_compact_line(self) -> str:
        cx, cy = self.center
        parts = [f"{self.ref}", f"[{self.role}]"]
        if self.label:
            parts.append(f'"{self.label}"')
        flags: list[str] = []
        if self.clickable:
            flags.append("click")
        if self.scrollable:
            flags.append("scroll")
        if self.checkable:
            flags.append(f"checked={str(self.checked).lower()}")
        if self.focused:
            flags.append("focused")
        if not self.enabled:
            flags.append("disabled")
        if flags:
            parts.append("{" + ",".join(flags) + "}")
        if self.short_id:
            parts.append(f"id={self.short_id}")
        parts.append(f"@({cx},{cy})")
        return " ".join(parts)


@dataclass
class CompactTree:
    nodes: list[CompactNode] = field(default_factory=list)
    raw_xml_chars: int = 0
    _by_ref: dict[str, CompactNode] = field(default_factory=dict, repr=False)
    _by_key: dict[str, CompactNode] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._by_ref = {n.ref: n for n in self.nodes}
        self._by_key = {n.semantic_key: n for n in self.nodes}

    def get(self, ref: str) -> CompactNode | None:
        return self._by_ref.get(ref)

    def get_by_id(self, short_or_full_id: str) -> CompactNode | None:
        for n in self.nodes:
            if n.resource_id == short_or_full_id or n.short_id == short_or_full_id:
                return n
        return None

    def find_by_text(self, query: str) -> list[CompactNode]:
        q = query.lower()
        return [
            n
            for n in self.nodes
            if q in n.text.lower() or q in n.content_desc.lower() or q in n.short_id.lower()
        ]

    def render(self) -> str:
        return "\n".join(n.to_compact_line() for n in self.nodes)

    @property
    def compact_chars(self) -> int:
        return len(self.render())

    @property
    def compression_ratio(self) -> float:
        if self.raw_xml_chars <= 0:
            return 0.0
        return 1.0 - (self.compact_chars / self.raw_xml_chars)


def parse_uiautomator_xml(xml_text: str) -> CompactTree:
    """Parse Android uiautomator XML and prune non-semantic layout wrappers."""
    raw_chars = len(xml_text)
    root = ET.fromstring(xml_text)

    nodes: list[CompactNode] = []
    ref_idx = 1

    for elem in root.iter("node"):
        attrib = elem.attrib
        text = (attrib.get("text") or "").strip()
        desc = (attrib.get("content-desc") or "").strip()
        rid = (attrib.get("resource-id") or "").strip()
        cls = _short_class(attrib.get("class") or "")
        bounds = _parse_bounds(attrib.get("bounds") or "")

        clickable = attrib.get("clickable") == "true"
        scrollable = attrib.get("scrollable") == "true"
        checkable = attrib.get("checkable") == "true"
        checked = attrib.get("checked") == "true"
        enabled = attrib.get("enabled", "true") == "true"
        focused = attrib.get("focused") == "true"

        # Drop zero-area invisible nodes
        x1, y1, x2, y2 = bounds
        if x2 <= x1 or y2 <= y1:
            continue

        # Prune purely structural layout wrappers with no text, no desc, and no interaction
        is_interactive = clickable or scrollable or checkable or focused
        has_semantic_text = bool(text or desc)
        if not is_interactive and not has_semantic_text:
            continue

        nodes.append(
            CompactNode(
                ref=f"e{ref_idx}",
                role=cls,
                text=text,
                content_desc=desc,
                resource_id=rid,
                bounds=bounds,
                clickable=clickable,
                scrollable=scrollable,
                checkable=checkable,
                checked=checked,
                enabled=enabled,
                focused=focused,
            )
        )
        ref_idx += 1

    return CompactTree(nodes=nodes, raw_xml_chars=raw_chars)
