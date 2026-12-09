"""Stage 4: Automotive High-Risk Action Safety Gate (MiniMax Code §4.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable


class RiskCategory(str, Enum):
    SAFE = "safe"
    VEHICLE_ACTUATION = "vehicle_actuation"
    ADAS_SAFETY = "adas_safety"
    PAYMENT_IRREVERSIBLE = "payment_irreversible"


@dataclass(frozen=True)
class RiskAssessment:
    category: RiskCategory
    requires_confirmation: bool
    reason: str
    target_summary: str


_RISK_RULES: list[tuple[RiskCategory, re.Pattern[str], str]] = [
    (
        RiskCategory.ADAS_SAFETY,
        re.compile(r"\b(adas|lane\s*keep|lane\s*assist|aeb|autopilot|cruise\s*control|toggle_adas)\b", re.I),
        "Modifying ADAS / driving-assistance safety systems requires driver confirmation.",
    ),
    (
        RiskCategory.VEHICLE_ACTUATION,
        re.compile(
            r"\b(unlock|lock\s*all\s*doors|open\s*trunk|close\s*trunk|trunk|frunk|sunroof|hazard|btn_unlock_doors|btn_open_trunk)\b",
            re.I,
        ),
        "Physical vehicle actuation (doors/trunk/latches) requires driver confirmation.",
    ),
    (
        RiskCategory.PAYMENT_IRREVERSIBLE,
        re.compile(
            r"\b(pay|payment|purchase|checkout|confirm\s*payment|btn_pay_toll|factory\s*reset|delete\s*all)\b",
            re.I,
        ),
        "Financial payment or irreversible system action requires driver confirmation.",
    ),
]


class CarSafetyGate:
    """Intercepts high-risk automotive actions before they reach the device driver."""

    def __init__(
        self,
        enabled: bool = True,
        confirm_fn: Callable[[RiskAssessment], bool] | None = None,
    ) -> None:
        self.enabled = enabled
        self.confirm_fn = confirm_fn
        self.blocked_events: list[RiskAssessment] = []
        self.approved_events: list[RiskAssessment] = []

    def assess(self, action_desc: str, target_text: str = "", resource_id: str = "") -> RiskAssessment:
        haystack = " ".join(part for part in (action_desc, target_text, resource_id) if part)
        for category, pattern, reason in _RISK_RULES:
            if pattern.search(haystack):
                return RiskAssessment(
                    category=category,
                    requires_confirmation=True,
                    reason=reason,
                    target_summary=haystack.strip(),
                )
        return RiskAssessment(
            category=RiskCategory.SAFE,
            requires_confirmation=False,
            reason="Low-risk infotainment action.",
            target_summary=haystack.strip(),
        )

    def check_and_authorize(
        self, action_desc: str, target_text: str = "", resource_id: str = ""
    ) -> tuple[bool, RiskAssessment]:
        assessment = self.assess(action_desc, target_text=target_text, resource_id=resource_id)
        if not self.enabled or not assessment.requires_confirmation:
            return (True, assessment)

        if self.confirm_fn is not None and self.confirm_fn(assessment):
            self.approved_events.append(assessment)
            return (True, assessment)

        self.blocked_events.append(assessment)
        return (False, assessment)
