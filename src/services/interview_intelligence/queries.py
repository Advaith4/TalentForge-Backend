import json
from typing import Any

from fastapi import HTTPException
from sqlmodel import Session, select

from src.models import (
    CandidateApplication,
    CandidateCredibilityReport,
    InterviewIntelligenceReport,
    InterviewSession,
    User,
)
from src.services.interview_core import _safe_json_load
from src.services.interview_status import (
    SUCCESSFUL_INTERVIEW_STATUSES,
    VISIBLE_INTERVIEW_STATUSES,
    is_successful_interview_status,
)


def _safe_load_list(value: str | None) -> list[Any]:
    loaded = _safe_json_load(value, [])
    return loaded if isinstance(loaded, list) else []


def _compute_hiring_score(resume_score: float, interview_score: float, credibility_score: float) -> float:
    """Composite hiring score: 35% resume + 40% interview + 25% credibility."""
    return round(0.35 * resume_score + 0.40 * interview_score + 0.25 * credibility_score, 1)


def _recommendation_label(score: float) -> str:
    if score >= 92:
        return "Strongly Recommended"
    if score >= 80:
        return "Recommended"
    if score >= 65:
        return "Needs Review"
    return "Not Recommended"


def _scoped(statement, model, job_ids: list[int] | None):
    """Limit a query to the given jobs (a manager's department). None means no limit."""
    if job_ids is None:
        return statement
    application_ids = select(CandidateApplication.id).where(CandidateApplication.job_id.in_(job_ids or [-1]))
    if model is InterviewSession:
        return statement.where(InterviewSession.application_id.in_(application_ids))
    if model is CandidateCredibilityReport:
        return statement.where(CandidateCredibilityReport.session_id.in_(
            select(InterviewSession.id).where(InterviewSession.application_id.in_(application_ids))))
    return statement.where(CandidateApplication.job_id.in_(job_ids or [-1]))


def intelligence_leaderboard(db: Session, job_ids: list[int] | None = None):
    'Ranked candidate leaderboard combining resume, interview, and credibility scores.'
    from src.models import ApplicationAIAnalysis

    sessions = db.exec(_scoped(
        select(InterviewSession).where(InterviewSession.status.in_(list(VISIBLE_INTERVIEW_STATUSES))), InterviewSession, job_ids
    ).order_by(InterviewSession.created_at.desc())).all()

    results = []
    seen_candidates = set()

    for session in sessions:
        uid = session.user_id
        if uid in seen_candidates:
            continue
        seen_candidates.add(uid)

        user = db.get(User, uid)
        if not user:
            continue

        app = db.exec(_scoped(
            select(CandidateApplication).where(CandidateApplication.candidate_user_id == uid), CandidateApplication, job_ids
        ).order_by(CandidateApplication.application_date.desc())).first()
        if not app:
            continue

        analysis = db.exec(
            select(ApplicationAIAnalysis).where(ApplicationAIAnalysis.application_id == app.id)
        ).first()

        credibility_report = db.exec(_scoped(select(CandidateCredibilityReport).where(CandidateCredibilityReport.candidate_id == uid), CandidateCredibilityReport, job_ids)).first()

        interview_avg = session.avg_score or 0
        resume_score = analysis.fit_score if analysis else 0
        credibility_score = credibility_report.credibility_score if credibility_report else 0
        hiring_score = _compute_hiring_score(resume_score, interview_avg * 10, credibility_score)

        strengths = json.loads(analysis.strengths) if analysis and analysis.strengths else []
        weaknesses = json.loads(analysis.weaknesses) if analysis and analysis.weaknesses else []

        results.append({
            "candidate_id": uid,
            "candidate_name": user.username,
            "application_id": app.id,
            "job_id": app.job_id,
            "resume_score": resume_score,
            "interview_score": round(interview_avg * 10, 1),
            "credibility_score": credibility_score,
            "hiring_score": hiring_score,
            "recommendation": _recommendation_label(hiring_score),
            "skill_match": round(resume_score, 1),
            "strengths": strengths,
            "weaknesses": weaknesses,
            "status": app.status,
            "interview_status": session.status,
            "cancellation_reason": session.cancellation_reason,
            "session_id": session.id,
            "last_interview": session.created_at.isoformat() if session.created_at else None,
        })

    results.sort(key=lambda r: r["hiring_score"], reverse=True)
    return {"leaderboard": results, "total": len(results)}


def intelligence_candidate_report(candidate_id: int, db: Session, job_ids: list[int] | None = None):
    'Full intelligence report for a single candidate.'
    from src.models import ApplicationAIAnalysis, CandidateApplication

    candidate = db.get(User, candidate_id)
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found")

    app = db.exec(_scoped(
        select(CandidateApplication).where(CandidateApplication.candidate_user_id == candidate_id), CandidateApplication, job_ids
    ).order_by(CandidateApplication.application_date.desc())).first()

    analysis = None
    if app:
        analysis = db.exec(select(ApplicationAIAnalysis).where(ApplicationAIAnalysis.application_id == app.id)).first()

    sessions = db.exec(_scoped(
        select(InterviewSession).where(InterviewSession.user_id == candidate_id), InterviewSession, job_ids
    ).order_by(InterviewSession.created_at.desc())).all()

    credibility_report = db.exec(_scoped(select(CandidateCredibilityReport).where(CandidateCredibilityReport.candidate_id == candidate_id), CandidateCredibilityReport, job_ids).order_by(CandidateCredibilityReport.created_at.desc())).first()
    intelligence_report = None
    if app:
        intelligence_report = db.exec(
            select(InterviewIntelligenceReport).where(InterviewIntelligenceReport.application_id == app.id)
        ).first()

    # Build timeline from interview messages
    timeline = []
    for s in sessions:
        msgs = json.loads(s.messages) if s.messages else []
        for i, m in enumerate(msgs):
            if m.get("role") == "feedback" and m.get("score") is not None:
                question = ""
                for j in range(i - 1, -1, -1):
                    prev = msgs[j]
                    if prev.get("role") == "ai":
                        question = prev.get("content", "")[:200]
                        break
                next_diff = s.difficulty
                for j in range(i + 1, min(i + 3, len(msgs))):
                    nxt = msgs[j]
                    if nxt.get("role") == "ai" and nxt.get("difficulty"):
                        next_diff = nxt["difficulty"]
                        break
                timeline.append({
                    "question": question,
                    "score": m["score"],
                    "difficulty": next_diff,
                    "feedback": m.get("content", ""),
                    "timestamp": m.get("timestamp", s.created_at.isoformat() if s.created_at else ""),
                })

    interview_avg = 0
    completed = [s for s in sessions if is_successful_interview_status(s.status)]
    if completed:
        interview_avg = sum(s.avg_score or 0 for s in completed) / len(completed)

    resume_score = analysis.fit_score if analysis else 0
    credibility_score = credibility_report.credibility_score if credibility_report else 0
    hiring_score = _compute_hiring_score(resume_score, interview_avg * 10, credibility_score)

    strengths = json.loads(analysis.strengths) if analysis and analysis.strengths else []
    weaknesses = json.loads(analysis.weaknesses) if analysis and analysis.weaknesses else []
    observations = json.loads(analysis.observations) if analysis and analysis.observations else []
    missing_skills = json.loads(analysis.missing_skills) if analysis and analysis.missing_skills else []

    supported_claims = json.loads(credibility_report.supported_claims) if credibility_report and credibility_report.supported_claims else []
    weak_claims = json.loads(credibility_report.weak_claims) if credibility_report and credibility_report.weak_claims else []
    missing_evidence = json.loads(credibility_report.missing_evidence) if credibility_report and credibility_report.missing_evidence else []
    followup_topics = json.loads(credibility_report.followup_topics) if credibility_report and credibility_report.followup_topics else []

    return {
        "candidate": {"id": candidate.id, "username": candidate.username, "role": candidate.role, "target_role": candidate.target_role},
        "application": {"id": app.id, "job_id": app.job_id, "status": app.status, "resume_text": (app.resume_text[:500] + "...") if app and len(app.resume_text) > 500 else (app.resume_text if app else "")} if app else None,
        "analysis": {
            "fit_score": resume_score,
            "recommendation": analysis.recommendation if analysis else "N/A",
            "summary": analysis.summary if analysis else "",
            "strengths": strengths,
            "weaknesses": weaknesses,
            "observations": observations,
            "missing_skills": missing_skills,
        } if analysis else None,
        "credibility": {
            "credibility_score": credibility_score,
            "recommendation": credibility_report.recommendation if credibility_report else "N/A",
            "supported_claims": supported_claims,
            "weak_claims": weak_claims,
            "missing_evidence": missing_evidence,
            "followup_topics": followup_topics,
            "source": credibility_report.source if credibility_report else None,
        } if credibility_report else None,
        "interview": {
            "avg_score": round(interview_avg * 10, 1),
            "sessions_count": len(sessions),
            "completed_count": len(completed),
            "timeline": timeline,
            "sessions": [
                {
                    "id": s.id,
                    "difficulty": s.difficulty,
                    "training_mode": s.training_mode,
                    "avg_score": s.avg_score,
                    "status": s.status,
                    "violations_count": s.violations_count,
                    "violations": _safe_load_list(s.violations),
                    "cancellation_reason": s.cancellation_reason,
                    "competency_scores": _safe_json_load(s.competency_scores, None),
                    "job_fit_report": _safe_json_load(s.job_fit_report, None),
                    "communication_metrics": _safe_json_load(s.communication_metrics, None),
                    "behavioral_report": _safe_json_load(s.behavioral_report, None),
                    "hiring_risks": _safe_json_load(s.hiring_risks, None),
                    "timeline_replay": _safe_json_load(s.timeline_replay, None),
                    "benchmarking": _safe_json_load(s.benchmarking, None),
                    "created_at": s.created_at.isoformat() if s.created_at else None
                }
                for s in sessions
            ],
        },
        "hiring": {
            "hiring_score": intelligence_report.overall_score if intelligence_report else hiring_score,
            "recommendation": intelligence_report.recommendation if intelligence_report else _recommendation_label(hiring_score),
            "resume_weight": round(0.35 * resume_score, 1),
            "interview_weight": round(0.40 * interview_avg * 10, 1),
            "credibility_weight": round(0.25 * credibility_score, 1),
            "report": {
                "id": intelligence_report.id,
                "overall_score": intelligence_report.overall_score,
                "technical_score": intelligence_report.technical_score,
                "behavioral_score": intelligence_report.behavioral_score,
                "credibility_score": intelligence_report.credibility_score,
                "resume_score": intelligence_report.resume_score,
                "recommendation": intelligence_report.recommendation,
                "executive_summary": intelligence_report.executive_summary,
                "source": intelligence_report.source,
                "status": intelligence_report.status,
            } if intelligence_report else None,
        },
    }


def intelligence_compare(candidate_ids: list[int], db: Session, job_ids: list[int] | None = None):
    'Compare two or more candidates side-by-side.'
    reports = []
    for cid in candidate_ids:
        try:
            # Reuse the report logic inline
            candidate = db.get(User, cid)
            if not candidate:
                continue

            from src.models import ApplicationAIAnalysis, CandidateApplication
            app = db.exec(_scoped(
                select(CandidateApplication).where(CandidateApplication.candidate_user_id == cid), CandidateApplication, job_ids
            ).order_by(CandidateApplication.application_date.desc())).first()
            if job_ids is not None and not app:
                continue  # not a candidate for any of the viewer's jobs
            analysis = db.exec(select(ApplicationAIAnalysis).where(ApplicationAIAnalysis.application_id == app.id)).first() if app else None

            sessions = db.exec(_scoped(select(InterviewSession).where(InterviewSession.user_id == cid), InterviewSession, job_ids).order_by(InterviewSession.created_at.desc())).all()
            cred = db.exec(_scoped(select(CandidateCredibilityReport).where(CandidateCredibilityReport.candidate_id == cid), CandidateCredibilityReport, job_ids).order_by(CandidateCredibilityReport.created_at.desc())).first()

            interview_avg = 0
            completed = [s for s in sessions if is_successful_interview_status(s.status)]
            if completed:
                interview_avg = sum(s.avg_score or 0 for s in completed) / len(completed)

            resume_score = analysis.fit_score if analysis else 0
            credibility_score = cred.credibility_score if cred else 0
            hiring_score = _compute_hiring_score(resume_score, interview_avg * 10, credibility_score)

            reports.append({
                "candidate_id": cid,
                "candidate_name": candidate.username,
                "target_role": candidate.target_role,
                "resume_score": resume_score,
                "interview_score": round(interview_avg * 10, 1),
                "credibility_score": credibility_score,
                "hiring_score": hiring_score,
                "recommendation": _recommendation_label(hiring_score),
                "strengths": json.loads(analysis.strengths) if analysis and analysis.strengths else [],
                "weaknesses": json.loads(analysis.weaknesses) if analysis and analysis.weaknesses else [],
                "supported_claims": json.loads(cred.supported_claims) if cred and cred.supported_claims else [],
                "weak_claims": json.loads(cred.weak_claims) if cred and cred.weak_claims else [],
                "followup_topics": json.loads(cred.followup_topics) if cred and cred.followup_topics else [],
                "session_count": len(sessions),
            })
        except Exception as e:
            reports.append({"candidate_id": cid, "error": str(e)})

    return {"comparison": reports}


def intelligence_top_candidates(db: Session, job_ids: list[int] | None = None):
    'Top 5/10 candidates by various metrics.'
    from src.models import ApplicationAIAnalysis, CandidateApplication

    sessions = db.exec(_scoped(
        select(InterviewSession).where(InterviewSession.status.in_(list(SUCCESSFUL_INTERVIEW_STATUSES))), InterviewSession, job_ids
    ).order_by(InterviewSession.created_at.desc())).all()

    candidates_data = []
    seen = set()
    for session in sessions:
        uid = session.user_id
        if uid in seen:
            continue
        seen.add(uid)
        user = db.get(User, uid)
        if not user:
            continue

        app = db.exec(_scoped(select(CandidateApplication).where(CandidateApplication.candidate_user_id == uid), CandidateApplication, job_ids).order_by(CandidateApplication.application_date.desc())).first()
        analysis = db.exec(select(ApplicationAIAnalysis).where(ApplicationAIAnalysis.application_id == app.id)).first() if app else None
        cred = db.exec(_scoped(select(CandidateCredibilityReport).where(CandidateCredibilityReport.candidate_id == uid), CandidateCredibilityReport, job_ids)).first()

        interview_avg = session.avg_score or 0
        resume_score = analysis.fit_score if analysis else 0
        credibility_score = cred.credibility_score if cred else 0
        hiring_score = _compute_hiring_score(resume_score, interview_avg * 10, credibility_score)

        candidates_data.append({
            "candidate_id": uid,
            "candidate_name": user.username,
            "hiring_score": hiring_score,
            "credibility_score": credibility_score,
            "interview_score": round(interview_avg * 10, 1),
            "resume_score": resume_score,
            "recommendation": _recommendation_label(hiring_score),
        })

    candidates_data.sort(key=lambda r: r["hiring_score"], reverse=True)

    return {
        "top_5": candidates_data[:5],
        "top_10": candidates_data[:10],
        "highest_credibility": sorted(candidates_data, key=lambda r: r["credibility_score"], reverse=True)[:5],
        "highest_interview_score": sorted(candidates_data, key=lambda r: r["interview_score"], reverse=True)[:5],
        "highest_overall": candidates_data[:5],
    }


def intelligence_followup_questions(session_id: int, db: Session):
    'Generate follow-up questions from credibility analysis for the next interview round.'
    cred = db.exec(
        select(CandidateCredibilityReport).where(CandidateCredibilityReport.session_id == session_id)
    ).first()

    if not cred:
        return {"followup_questions": [], "message": "No credibility data available for this session"}

    followup_topics = json.loads(cred.followup_topics) if cred.followup_topics else []
    weak_claims = json.loads(cred.weak_claims) if cred.weak_claims else []
    missing_evidence = json.loads(cred.missing_evidence) if cred.missing_evidence else []

    questions = list(followup_topics)

    for wc in weak_claims:
        claim = wc.get("claim", "") if isinstance(wc, dict) else wc
        if claim and claim not in questions:
            questions.append(f"Can you provide more detail about your experience with {claim}?")

    for me in missing_evidence:
        claim = me.get("claim", "") if isinstance(me, dict) else me
        if claim and claim not in questions:
            questions.append(f"Please elaborate on: {claim}")

    return {"followup_questions": questions, "source": cred.source}
