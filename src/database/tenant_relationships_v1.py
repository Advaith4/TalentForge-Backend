"""Versioned cross-tenant relationship constraints for revision 0007."""

TENANT_LINKS = {
    "application_ai_analyses": {"application_id": "candidate_applications"},
    "application_stage_events": {"application_id": "candidate_applications"},
    "attendance_records": {"employee_id": "employees"},
    "candidate_applications": {"job_id": "job_postings"},
    "candidate_credibility_reports": {"session_id": "interview_sessions"},
    "designations": {"department_id": "departments"},
    "employee_documents": {"employee_id": "employees"},
    "employee_lifecycle_events": {"employee_id": "employees"},
    "employee_onboarding": {"employee_id": "employees", "template_id": "onboarding_templates"},
    "employee_onboarding_tasks": {"employee_onboarding_id": "employee_onboarding"},
    "employee_profiles": {"employee_id": "employees"},
    "employee_tickets": {"employee_id": "employees"},
    "employees": {"department_id": "departments", "designation_id": "designations"},
    "human_evaluations": {"application_id": "candidate_applications"},
    "increment_history": {"employee_id": "employees"},
    "interview_intelligence_reports": {
        "application_id": "candidate_applications", "session_id": "interview_sessions",
    },
    "interview_sessions": {"application_id": "candidate_applications"},
    "job_postings": {"department_id": "departments"},
    "leave_requests": {"employee_id": "employees"},
    "onboarding_required_documents": {"template_id": "onboarding_templates"},
    "onboarding_tasks": {"template_id": "onboarding_templates"},
    "promotion_history": {"employee_id": "employees"},
    "salary_history": {"employee_id": "employees"},
    "skill_gap_analyses": {"employee_id": "employees"},
    "training_assignments": {"employee_id": "employees", "program_id": "training_programs"},
}

PARENT_TABLES = tuple(sorted({parent for links in TENANT_LINKS.values() for parent in links.values()}))


def relationship_constraints():
    for parent in PARENT_TABLES:
        yield (parent, f"uq_{parent}_tenant_id_id", "UNIQUE (tenant_id, id)")
    for child, links in TENANT_LINKS.items():
        for column, parent in links.items():
            yield (
                child,
                f"fk_{child}_tenant_{column}",
                f"FOREIGN KEY (tenant_id, {column}) REFERENCES public.{parent} (tenant_id, id)",
            )
