import logging
import uuid
from datetime import date
from typing import Any

from fastapi import HTTPException
from sqlmodel import Session, select

from src.config import settings
from src.models import (
    CandidateApplication,
    CandidateDocument,
    CandidateProfile,
    Department,
    Employee,
    EmployeeDocument,
    EmployeeLifecycleEvent,
    EmployeeOnboarding,
    EmployeeOnboardingTask,
    EmployeeProfile,
    HRNotification,
    JobPosting,
    OnboardingTask,
    OnboardingTemplate,
    TenantMembership,
    User,
)
from src.resume_lab import parse_resume
from src.services.document_storage import document_bytes
from src.services.recruitment_ai import application_payload
from src.services.workforce import departments as dept_service
from src.shared.time import utc_now_naive

from .pipeline import HIRED, move_stage

logger = logging.getLogger(__name__)
from .schemas import HireApplicationReq


def hire_candidate(application_id: int, req: HireApplicationReq, session: Session, hired_by: int):
    application = session.get(CandidateApplication, application_id)
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")

    candidate = session.get(User, application.candidate_user_id)
    job = session.get(JobPosting, application.job_id)
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate user not found")
    if not job:
        raise HTTPException(status_code=404, detail="Job posting not found")

    employee = session.exec(select(Employee).where(Employee.user_id == candidate.id)).first()
    parsed = parse_resume(application.resume_text)
    skills = ", ".join(parsed.get("skills", [])) or job.required_skills or ""
    now = utc_now_naive()

    # Read shared records while the application still grants consent.
    candidate_profile = session.exec(select(CandidateProfile).where(CandidateProfile.user_id == candidate.id)).first()
    cand_docs = session.exec(select(CandidateDocument).where(CandidateDocument.user_id == candidate.id)).all()
    if settings.TENANT_ISOLATION_MODE == "enforced":
        membership = session.exec(select(TenantMembership).where(
            TenantMembership.tenant_id == application.tenant_id, TenantMembership.user_id == candidate.id,
        )).one_or_none()
        if membership is None:
            membership = TenantMembership(tenant_id=application.tenant_id, user_id=candidate.id, role="employee")
        elif membership.status != "active":
            raise HTTPException(status_code=409, detail="The candidate's tenant membership is inactive.")
        elif membership.role not in ("candidate", "employee"):
            # Hiring must never demote existing staff; change staff roles in organization settings.
            raise HTTPException(status_code=409, detail="The candidate is already a staff member of this organization.")
        else:
            membership.role = "employee"
        session.add(membership)
    else:
        candidate.role = "employee"
        candidate.target_role = req.designation.strip() or job.title
    move_stage(session, application, HIRED, actor_user_id=hired_by, source="hire", job_title=job.title)

    if req.department_id is not None or req.department.strip():
        dept = dept_service.resolve(session, req.department_id, req.department)
    else:
        dept = session.get(Department, job.department_id) if job.department_id else None

    if employee is None:
        employee = Employee(
            user_id=candidate.id,
            employee_code=(req.employee_code or _next_employee_code(session)).strip(),
            department=job.department,  # replaced below when the department is known
            designation=req.designation.strip() or job.title,
            salary=req.salary,
            joining_date=req.joining_date or date.today(),
            skills=skills,
        )
    else:
        if dept is None and not employee.department_id:
            employee.department = employee.department or job.department
        employee.designation = req.designation.strip() or employee.designation or job.title
        employee.salary = req.salary if req.salary is not None else employee.salary
        employee.joining_date = req.joining_date or employee.joining_date or date.today()
        employee.skills = employee.skills or skills
        if req.employee_code:
            employee.employee_code = req.employee_code.strip()
    if dept is not None:
        dept_service.assign(employee, dept)

    # Pre-populate Employee fields if candidate profile exists
    if candidate_profile:
        employee.full_name = candidate_profile.full_name or employee.full_name or candidate.username
        employee.phone = candidate_profile.phone or employee.phone
        employee.address = candidate_profile.address or employee.address
        employee.date_of_birth = candidate_profile.date_of_birth or employee.date_of_birth
        employee.years_of_experience = candidate_profile.years_of_experience or employee.years_of_experience
        employee.certifications = candidate_profile.certifications or employee.certifications

    session.add(candidate)
    session.add(application)
    session.add(employee)
    session.flush()

    # Create/update employee profile with pre_populated=True
    employee_profile = session.exec(select(EmployeeProfile).where(EmployeeProfile.user_id == candidate.id)).first()
    if employee_profile is None:
        employee_profile = EmployeeProfile(
            user_id=candidate.id,
            employee_id=employee.id,
            pre_populated=True,
        )
    else:
        employee_profile.pre_populated = True
        employee_profile.employee_id = employee.id

    if candidate_profile:
        employee_profile.phone = candidate_profile.phone or employee_profile.phone
        employee_profile.address = candidate_profile.address or employee_profile.address
        employee_profile.skills = candidate_profile.technical_skills or employee_profile.skills
        employee_profile.certifications = candidate_profile.certifications or employee_profile.certifications
        # Pre-populate previous experience combining previous work details and education
        exp_parts = []
        if candidate_profile.current_role or candidate_profile.current_company:
            exp_parts.append(f"Previous Role: {candidate_profile.current_role} at {candidate_profile.current_company} ({candidate_profile.years_of_experience or 0} years experience)")
        if candidate_profile.degree or candidate_profile.institution:
            exp_parts.append(f"Education: {candidate_profile.degree} from {candidate_profile.institution} (Graduated: {candidate_profile.graduation_year or 'N/A'}, CGPA: {candidate_profile.cgpa_percentage or 'N/A'})")
        if exp_parts:
            employee_profile.previous_experience = "\n".join(exp_parts)

    session.add(employee_profile)

    # Record Joined lifecycle event
    joined_event = EmployeeLifecycleEvent(
        employee_id=employee.id,
        event_type="Joined",
        event_date=date.today(),
        description=f"Joined the company as {employee.designation} in {employee.department}.",
        created_by=hired_by
    )
    session.add(joined_event)

    # Migrate candidate documents to employee documents without duplicating file
    for c_doc in cand_docs:
        existing_emp_doc = session.exec(
            select(EmployeeDocument)
            .where(EmployeeDocument.user_id == candidate.id)
            .where(EmployeeDocument.document_type == c_doc.document_type)
        ).first()
        if not existing_emp_doc:
            emp_doc = EmployeeDocument(
                user_id=candidate.id,
                employee_id=employee.id,
                document_type=c_doc.document_type,
                original_filename=c_doc.original_filename,
                file_data=document_bytes(c_doc),
                mime_type=c_doc.mime_type,
                verification_status=c_doc.verification_status,
                rejection_comment=c_doc.rejection_comment,
                uploaded_at=c_doc.uploaded_at,
                reviewed_at=c_doc.reviewed_at,
                reviewed_by=c_doc.reviewed_by,
            )
            session.add(emp_doc)

    # Smart Onboarding Template Assignment (by department if not manually provided)
    onboard_tmpl_id = req.onboarding_template_id
    if not onboard_tmpl_id:
        dept = employee.department or ""
        templates = session.exec(select(OnboardingTemplate).where(OnboardingTemplate.is_active == True)).all()
        for t in templates:
            if dept.lower() in t.name.lower() or t.name.lower() in dept.lower():
                onboard_tmpl_id = t.id
                break

    # Automatically trigger onboarding assignment if template ID is provided or determined
    if onboard_tmpl_id:
        template = session.get(OnboardingTemplate, onboard_tmpl_id)
        if template and template.is_active:
            tasks = session.exec(
                select(OnboardingTask)
                .where(OnboardingTask.template_id == template.id)
                .order_by(OnboardingTask.order_index, OnboardingTask.id)
            ).all()
            if tasks:
                # Check for active duplicate onboarding plans
                duplicate = session.exec(
                    select(EmployeeOnboarding)
                    .where(EmployeeOnboarding.employee_id == employee.id)
                    .where(EmployeeOnboarding.template_id == template.id)
                    .where(EmployeeOnboarding.status != "Completed")
                ).first()
                if not duplicate:
                    plan = EmployeeOnboarding(
                        employee_id=employee.id,
                        template_id=template.id,
                        assigned_by=hired_by,
                        status="Active",
                        due_date=None,
                        started_at=now,
                        created_at=now,
                        updated_at=now,
                    )
                    session.add(plan)
                    session.flush()

                    for task in tasks:
                        session.add(
                            EmployeeOnboardingTask(
                                employee_onboarding_id=plan.id,
                                task_title=task.title,
                                task_description=task.description,
                                order_index=task.order_index,
                                is_required=task.is_required,
                            )
                        )
                    # Notify employee
                    session.add(
                        HRNotification(
                            user_id=employee.user_id,
                            title="Onboarding Assigned",
                            message=f"You have been assigned the {template.name} onboarding plan.",
                            event_type="onboarding_assigned",
                            related_id=plan.id,
                            is_read=False,
                        )
                    )
                    # Record Onboarding Started event
                    onboarding_event = EmployeeLifecycleEvent(
                        employee_id=employee.id,
                        event_type="Onboarding Started",
                        event_date=date.today(),
                        description=f"Onboarding started with plan: '{template.name}'.",
                        created_by=hired_by
                    )
                    session.add(onboarding_event)

    try:
        session.commit()
    except Exception as exc:
        session.rollback()
        # The database message can name tables, columns and values; log it, don't send it to the browser.
        logger.exception("hire_failed application_id=%s", application_id)
        raise HTTPException(
            status_code=409,
            detail="Could not create the employee record. Check that the employee code isn't already in use, then try again.",
        ) from exc

    session.refresh(employee)
    session.refresh(application)

    return {
        "success": True,
        "message": "Candidate hired and employee profile created.",
        "application": application_payload(session, application),
        "employee": _employee_payload(session, employee),
        "hired_at": now.isoformat(),
    }



def _next_employee_code(session: Session) -> str:
    existing_count = len(session.exec(select(Employee)).all())
    for offset in range(existing_count + 1, existing_count + 1000):
        code = f"TF-{offset:05d}"
        if not session.exec(select(Employee).where(Employee.employee_code == code)).first():
            return code
    return f"TF-{uuid.uuid4().hex[:8].upper()}"


def _employee_payload(session: Session, employee: Employee) -> dict[str, Any]:
    user = session.get(User, employee.user_id)
    return {
        "id": employee.id,
        "user_id": employee.user_id,
        "username": user.username if user else "",
        "employee_code": employee.employee_code,
        "department": employee.department,
        "designation": employee.designation,
        "salary": employee.salary,
        "joining_date": employee.joining_date.isoformat() if employee.joining_date else None,
        "skills": employee.skills,
    }
