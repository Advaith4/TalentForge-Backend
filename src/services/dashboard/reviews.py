from datetime import date

from sqlmodel import Session, select

from src.database.parallel import read_in_parallel

from src.models import (
    CandidateDocument,
    CandidateProfile,
    Employee,
    EmployeeDocument,
    EmployeeOnboarding,
    EmployeeProfile,
    TrainingAssignment,
    TrainingProgram,
    User,
)


def review_projection(session: Session):
    """
    Returns pending/overdue review queues for HR home widgets.
    """
    # All reads are independent, so they run at the same time (see read_in_parallel).
    rows = read_in_parallel(
        session,
        candidate_profiles=lambda s: s.exec(select(CandidateProfile)).all(),
        employee_profiles=lambda s: s.exec(select(EmployeeProfile)).all(),
        users=lambda s: s.exec(select(User)).all(),
        employees=lambda s: s.exec(select(Employee)).all(),
        employee_documents=lambda s: s.exec(
            select(EmployeeDocument).where(EmployeeDocument.verification_status == "Pending Review")
        ).all(),
        candidate_documents=lambda s: s.exec(
            select(CandidateDocument).where(CandidateDocument.verification_status == "Pending Review")
        ).all(),
        onboarded_employee_ids=lambda s: set(s.exec(select(EmployeeOnboarding.employee_id).distinct()).all()),
        overdue_trainings=lambda s: s.exec(
            select(TrainingAssignment, TrainingProgram)
            .join(TrainingProgram, TrainingProgram.id == TrainingAssignment.program_id, isouter=True)
            .where(TrainingAssignment.status != "Completed")
            .where(TrainingAssignment.due_date < date.today())  # noqa: DTZ011 - due dates use the server's calendar day
        ).all(),
    )
    users = {u.id: u for u in rows["users"]}
    employees = {e.id: e for e in rows["employees"]}

    # 1. Pending Profile Reviews (completed but unverified profiles)
    cand_profiles = [cp for cp in rows["candidate_profiles"] if cp.is_complete is True]
    emp_profiles = [
        ep for ep in rows["employee_profiles"]
        if ep.is_complete is True and ep.verification_status == "Pending Review"
    ]

    pending_profiles = []
    for cp in cand_profiles:
        user = users.get(cp.user_id)
        pending_profiles.append({
            "type": "Candidate",
            "id": cp.id,
            "user_id": cp.user_id,
            "name": cp.full_name or (user.username if user else "Candidate"),
            "completion_percent": cp.completion_percent,
            "updated_at": cp.updated_at.isoformat() if cp.updated_at else None,
        })
    for ep in emp_profiles:
        user = users.get(ep.user_id)
        emp = employees.get(ep.employee_id) if ep.employee_id else None
        pending_profiles.append({
            "type": "Employee",
            "id": ep.id,
            "user_id": ep.user_id,
            "name": emp.full_name if emp else (user.username if user else "Employee"),
            "completion_percent": ep.completion_percent,
            "updated_at": ep.updated_at.isoformat() if ep.updated_at else None,
        })

    # 2. Pending Document Verifications
    emp_docs = rows["employee_documents"]
    cand_docs = rows["candidate_documents"]

    pending_docs = []
    for d in cand_docs:
        user = users.get(d.user_id)
        pending_docs.append({
            "kind": "candidate",
            "id": d.id,
            "user_id": d.user_id,
            "username": user.username if user else "",
            "document_type": d.document_type,
            "original_filename": d.original_filename,
            "uploaded_at": d.uploaded_at.isoformat() + "Z" if d.uploaded_at else None,
        })
    for d in emp_docs:
        user = users.get(d.user_id)
        pending_docs.append({
            "kind": "employee",
            "id": d.id,
            "user_id": d.user_id,
            "username": user.username if user else "",
            "document_type": d.document_type,
            "original_filename": d.original_filename,
            "uploaded_at": d.uploaded_at.isoformat() + "Z" if d.uploaded_at else None,
        })

    # 3. Pending Onboarding Assignments
    has_any_plan_ids = rows["onboarded_employee_ids"]

    pending_onboarding = []
    for emp in employees.values():
        if emp.id not in has_any_plan_ids:
            user = users.get(emp.user_id)
            pending_onboarding.append({
                "employee_id": emp.id,
                "user_id": emp.user_id,
                "name": emp.full_name or (user.username if user else "Employee"),
                "employee_code": emp.employee_code,
                "department": emp.department,
                "joining_date": emp.joining_date.isoformat() if emp.joining_date else None,
            })

    # 4. Overdue Training Assignments
    overdue_training_list = []
    for ta, prog in rows["overdue_trainings"]:
        emp = employees.get(ta.employee_id)
        user = users.get(emp.user_id) if emp else None
        overdue_training_list.append({
            "id": ta.id,
            "employee_id": ta.employee_id,
            "name": emp.full_name if emp else (user.username if user else "Employee"),
            "program_title": prog.title if prog else f"Program {ta.program_id}",
            "due_date": ta.due_date.isoformat() if ta.due_date else None,
            "status": ta.status,
            "progress_percent": ta.progress_percent,
        })

    # 5. Incomplete Candidate Profiles
    incomplete_cands = [cp for cp in rows["candidate_profiles"] if cp.is_complete is False]
    incomplete_candidate_list = []
    for cp in incomplete_cands:
        user = users.get(cp.user_id)
        incomplete_candidate_list.append({
            "id": cp.id,
            "user_id": cp.user_id,
            "name": cp.full_name or (user.username if user else "Candidate"),
            "completion_percent": cp.completion_percent,
            "updated_at": cp.updated_at.isoformat() if cp.updated_at else None,
        })

    # 6. Incomplete Employee Profiles
    incomplete_emps = [ep for ep in rows["employee_profiles"] if ep.is_complete is False]
    incomplete_employee_list = []
    for ep in incomplete_emps:
        user = users.get(ep.user_id)
        emp = employees.get(ep.employee_id) if ep.employee_id else None
        incomplete_employee_list.append({
            "id": ep.id,
            "user_id": ep.user_id,
            "name": emp.full_name if emp else (user.username if user else "Employee"),
            "completion_percent": ep.completion_percent,
            "updated_at": ep.updated_at.isoformat() if ep.updated_at else None,
        })

    return {
        "pending_profiles": pending_profiles,
        "pending_documents": pending_docs,
        "pending_onboarding_assignments": pending_onboarding,
        "overdue_trainings": overdue_training_list,
        "incomplete_candidates": incomplete_candidate_list,
        "incomplete_employees": incomplete_employee_list,
    }
