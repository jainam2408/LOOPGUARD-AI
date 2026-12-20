"""Unit tests for explainable risk scoring and isolated sandbox security."""

from __future__ import annotations

import os

from backend.risk_scoring.scorer import compute_risk_score
from backend.sandbox.runner import execute_in_sandbox
from backend.static_analysis.rules import StaticFinding


def test_risk_score_distinguishes_severity_from_confidence():
    finding = StaticFinding(
        rule_id="ARITH-001",
        title="Confirmed Division by Literal Zero",
        category="division_by_zero",
        severity="critical",
        certainty="confirmed_rule_violation",
        cwe_id="CWE-369",
        line=5,
        end_line=5,
        description="Divides by literal 0.",
        evidence="x / 0",
        recommendation="Guard divisor.",
    )
    assessment = compute_risk_score(
        findings=[finding],
        ml_risk_prob=0.20,
        ml_vuln_prob=0.15,
        ml_confidence=0.42,
    )
    # Critical confirmed violation drives high score & critical severity even when ML confidence is low
    assert assessment.overall_score >= 75.0
    assert assessment.severity_level == "critical"
    assert assessment.model_confidence == 0.42
    assert assessment.confidence_label == "low"


def test_sandbox_scrubs_environment_secrets_and_enforces_timeout():
    os.environ["LOOPGUARD_TEST_SECRET"] = "top_secret_value_123"
    code = '''import os
print("SECRET=" + os.environ.get("LOOPGUARD_TEST_SECRET", "NONE"))
'''
    res = execute_in_sandbox(code, "python", timeout_seconds=2.0, memory_mb=128)
    assert res.status == "completed"
    assert "SECRET=NONE" in res.stdout
    assert "top_secret_value_123" not in res.stdout

    # Verify infinite loop times out cleanly
    inf_code = "while True:\n    pass\n"
    res_to = execute_in_sandbox(inf_code, "python", timeout_seconds=1.0, memory_mb=128)
    assert res_to.status == "timeout"
    assert res_to.timed_out is True
