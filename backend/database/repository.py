"""Repository helper functions for storing and querying analyses and chat turns."""

from __future__ import annotations

from typing import Any
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from backend.database.models import AnalysisRecord, ChatMessageRecord


def save_analysis(db: Session, data: dict[str, Any]) -> AnalysisRecord:
    findings = data.get("findings", [])
    high_risk_count = sum(1 for f in findings if f.get("severity") in ("critical", "high"))
    record = AnalysisRecord(
        id=data["analysis_id"],
        filename=data["filename"],
        language=data["language"],
        source_code=data["source_code"],
        loc=data.get("metrics", {}).get("loc", 0),
        overall_score=data["risk_assessment"]["overall_score"],
        severity_level=data["risk_assessment"]["severity_level"],
        risk_category=data["risk_assessment"]["risk_category"],
        model_confidence=data["risk_assessment"]["model_confidence"],
        issues_count=len(findings),
        high_risk_count=high_risk_count,
        predicted_cwe=data.get("ml_predictions", {}).get("vulnerability", {}).get("predicted_cwe", "Safe"),
        payload_json=data,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_analysis(db: Session, analysis_id: str) -> AnalysisRecord | None:
    return db.query(AnalysisRecord).filter(AnalysisRecord.id == analysis_id).first()


def list_recent_analyses(db: Session, limit: int = 20) -> list[dict[str, Any]]:
    rows = db.query(AnalysisRecord).order_by(desc(AnalysisRecord.created_at)).limit(limit).all()
    return [
        {
            "analysis_id": r.id,
            "filename": r.filename,
            "language": r.language,
            "loc": r.loc,
            "overall_score": r.overall_score,
            "severity_level": r.severity_level,
            "risk_category": r.risk_category,
            "model_confidence": r.model_confidence,
            "issues_count": r.issues_count,
            "high_risk_count": r.high_risk_count,
            "predicted_cwe": r.predicted_cwe,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


def get_dashboard_stats(db: Session) -> dict[str, Any]:
    total_files = db.query(func.count(AnalysisRecord.id)).scalar() or 0
    total_issues = db.query(func.coalesce(func.sum(AnalysisRecord.issues_count), 0)).scalar() or 0
    high_risk_total = db.query(func.coalesce(func.sum(AnalysisRecord.high_risk_count), 0)).scalar() or 0
    avg_score = db.query(func.coalesce(func.avg(AnalysisRecord.overall_score), 0.0)).scalar() or 0.0

    lang_rows = db.query(AnalysisRecord.language, func.count(AnalysisRecord.id)).group_by(AnalysisRecord.language).all()
    lang_dist = {lang: cnt for lang, cnt in lang_rows}

    sev_rows = db.query(AnalysisRecord.severity_level, func.count(AnalysisRecord.id)).group_by(AnalysisRecord.severity_level).all()
    sev_dist = {sev: cnt for sev, cnt in sev_rows}

    return {
        "total_files_analyzed": int(total_files),
        "detected_issues": int(total_issues),
        "high_risk_findings": int(high_risk_total),
        "average_risk_score": round(float(avg_score), 1),
        "language_distribution": lang_dist,
        "severity_distribution": sev_dist,
        "recent_analyses": list_recent_analyses(db, limit=15),
    }


def save_chat_turn(
    db: Session,
    analysis_id: str,
    user_message: str,
    assistant_message: str,
    references: list[dict[str, Any]],
) -> None:
    db.add(ChatMessageRecord(analysis_id=analysis_id, role="user", content=user_message, references_json=[]))
    db.add(ChatMessageRecord(analysis_id=analysis_id, role="assistant", content=assistant_message, references_json=references))
    db.commit()


def get_chat_history(db: Session, analysis_id: str) -> list[dict[str, Any]]:
    rows = (
        db.query(ChatMessageRecord)
        .filter(ChatMessageRecord.analysis_id == analysis_id)
        .order_by(ChatMessageRecord.id.asc())
        .all()
    )
    return [
        {
            "role": r.role,
            "content": r.content,
            "references": r.references_json or [],
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]
