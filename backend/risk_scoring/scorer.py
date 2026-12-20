"""Transparent, explainable Risk Scoring Engine.

Distinguishes:
  - Risk Score (0-100): calibrated fusion of static rule severity + noisy-OR ML probabilities.
  - Severity Level: potential impact tier (safe, low, medium, high, critical).
  - Model Confidence (0-1): ensemble certainty / probability margin, independent of severity.
"""

from __future__ import annotations

import math
from typing import Any, Literal
from pydantic import BaseModel, Field

from backend.static_analysis.rules import StaticFinding


RiskSeverity = Literal["critical", "high", "medium", "low", "safe"]


class ScoreBreakdown(BaseModel):
    static_component: float
    ml_component: float
    noisy_or_ml_probability: float
    confirmed_violations_count: int
    suspicious_patterns_count: int
    formula_explanation: str


class RiskAssessment(BaseModel):
    overall_score: float = Field(ge=0.0, le=100.0)
    risk_category: str
    severity_level: RiskSeverity
    model_confidence: float = Field(ge=0.0, le=1.0)
    confidence_label: str
    breakdown: ScoreBreakdown


RULE_BASE_WEIGHTS = {
    "critical": 34.0,
    "high": 21.0,
    "medium": 11.0,
    "low": 5.0,
    "info": 1.5,
}


def compute_risk_score(
    findings: list[StaticFinding],
    ml_risk_prob: float,
    ml_vuln_prob: float,
    ml_confidence: float,
    predicted_cwe: str = "Safe",
) -> RiskAssessment:
    """Compute explainable 0-100 risk score without arbitrary probability averaging."""
    confirmed_count = sum(1 for f in findings if f.certainty == "confirmed_rule_violation")
    suspicious_count = sum(1 for f in findings if f.certainty == "suspicious_pattern")

    raw_static_sum = 0.0
    max_finding_sev = "safe"
    sev_order = {"safe": 0, "info": 1, "low": 2, "medium": 3, "high": 4, "critical": 5}

    for f in findings:
        base_w = RULE_BASE_WEIGHTS.get(f.severity, 5.0)
        certainty_mult = 1.0 if f.certainty == "confirmed_rule_violation" else 0.75
        raw_static_sum += base_w * certainty_mult
        if sev_order.get(f.severity, 0) > sev_order.get(max_finding_sev, 0):
            max_finding_sev = f.severity

    # Smooth saturating curve for static severity in [0, 65]
    static_component = 65.0 * (1.0 - math.exp(-raw_static_sum / 38.0)) if raw_static_sum > 0 else 0.0

    # Noisy-OR fusion of calibrated Model 1 (general code risk) & Model 2 (CWE vulnerability risk)
    p1 = max(0.0, min(1.0, ml_risk_prob))
    p2 = max(0.0, min(1.0, ml_vuln_prob))
    noisy_or_prob = 1.0 - (1.0 - p1) * (1.0 - p2)
    ml_component = 35.0 * noisy_or_prob

    total_score = static_component + ml_component

    # Ensure confirmed critical/high findings carry an appropriate floor
    if confirmed_count > 0 and max_finding_sev == "critical":
        total_score = max(total_score, 78.0)
    elif confirmed_count > 0 and max_finding_sev == "high":
        total_score = max(total_score, 58.0)
    elif findings and max_finding_sev == "critical":
        total_score = max(total_score, 70.0)

    total_score = round(min(100.0, max(0.0, total_score)), 1)

    if total_score >= 75.0:
        severity: RiskSeverity = "critical"
    elif total_score >= 52.0:
        severity = "high"
    elif total_score >= 28.0:
        severity = "medium"
    elif total_score >= 12.0 or findings:
        severity = "low"
    else:
        severity = "safe"

    # Determine dominant risk category from highest-severity static finding or ML CWE prediction
    if findings:
        risk_category = findings[0].category
    elif predicted_cwe and predicted_cwe != "Safe" and noisy_or_prob >= 0.45:
        risk_category = f"ml_predicted_{predicted_cwe}"
    elif noisy_or_prob >= 0.5:
        risk_category = "elevated_structural_complexity"
    else:
        risk_category = "low_risk_clean"

    conf = round(max(0.0, min(1.0, ml_confidence)), 3)
    conf_label = "high" if conf >= 0.78 else ("moderate" if conf >= 0.52 else "low")

    explanation = (
        "Score = 65*(1 - exp(-sum(severity_weight * certainty_factor)/38)) + "
        "35*(1 - (1 - P_risk)*(1 - P_vuln)). Severity reflects potential defect impact; "
        "Model Confidence reflects calibrated ensemble agreement/margin."
    )

    return RiskAssessment(
        overall_score=total_score,
        risk_category=risk_category,
        severity_level=severity,
        model_confidence=conf,
        confidence_label=conf_label,
        breakdown=ScoreBreakdown(
            static_component=round(static_component, 2),
            ml_component=round(ml_component, 2),
            noisy_or_ml_probability=round(noisy_or_prob, 4),
            confirmed_violations_count=confirmed_count,
            suspicious_patterns_count=suspicious_count,
            formula_explanation=explanation,
        ),
    )
