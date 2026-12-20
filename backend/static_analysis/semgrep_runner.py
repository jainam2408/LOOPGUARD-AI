"""Optional complementary Semgrep runner (executes only if semgrep binary is installed)."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from backend.parser.ir import SupportedLanguage
from backend.static_analysis.rules import StaticFinding


EXT_MAP: dict[SupportedLanguage, str] = {
    "python": ".py",
    "java": ".java",
    "cpp": ".cpp",
}


def run_semgrep_if_available(source_code: str, language: SupportedLanguage) -> dict[str, Any]:
    """Run Semgrep offline with default/auto rules if installed; otherwise report unavailable."""
    semgrep_bin = shutil.which("semgrep")
    if not semgrep_bin:
        return {"available": False, "findings": [], "note": "semgrep CLI not installed on PATH; using custom AST/CFG static rules."}

    ext = EXT_MAP[language]
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = Path(tmpdir) / f"target{ext}"
            fpath.write_text(source_code, encoding="utf-8")
            proc = subprocess.run(
                [semgrep_bin, "--json", "--quiet", "--no-git-ignore", "--config", "p/default", str(fpath)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode not in (0, 1):
                return {"available": True, "findings": [], "note": f"semgrep exited with code {proc.returncode}"}
            payload = json.loads(proc.stdout or "{}")
            converted: list[StaticFinding] = []
            for r in payload.get("results", []):
                sev_raw = (r.get("extra", {}).get("severity") or "WARNING").upper()
                sev = "high" if sev_raw == "ERROR" else ("medium" if sev_raw == "WARNING" else "low")
                cwe_list = r.get("extra", {}).get("metadata", {}).get("cwe", [])
                cwe_id = cwe_list[0].split(":")[0] if cwe_list else None
                converted.append(
                    StaticFinding(
                        rule_id=f"SEMGREP-{r.get('check_id', 'RULE')}",
                        title=r.get("check_id", "Semgrep Finding"),
                        category="semgrep_security",
                        severity=sev,  # type: ignore[arg-type]
                        certainty="suspicious_pattern",
                        cwe_id=cwe_id,
                        line=r.get("start", {}).get("line", 1),
                        end_line=r.get("end", {}).get("line", 1),
                        function_name="<semgrep>",
                        description=r.get("extra", {}).get("message", "Semgrep static pattern match"),
                        evidence=r.get("extra", {}).get("lines", "")[:120],
                        recommendation="Review Semgrep rule documentation and apply parameterized/safe alternative.",
                    )
                )
            return {"available": True, "findings": converted, "note": f"Semgrep returned {len(converted)} finding(s)."}
    except Exception as exc:
        return {"available": True, "findings": [], "note": f"Semgrep invocation skipped: {exc}"}
