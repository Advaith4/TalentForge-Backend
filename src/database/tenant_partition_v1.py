"""Stable schema inputs for revision 0007 and legacy schema initialization."""

TENANT_TABLES = (
    "application_ai_analyses", "application_stage_events", "attendance_records", "audit_logs",
    "candidate_applications", "candidate_credibility_reports", "company_documents",
    "departments", "designations", "employee_documents", "employee_lifecycle_events",
    "employee_onboarding", "employee_onboarding_tasks", "employee_profiles", "employee_tickets",
    "employees", "hr_notifications", "human_evaluations", "increment_history",
    "interview_intelligence_reports", "interview_sessions", "job_applications", "job_postings",
    "leave_requests", "llmops_traces", "onboarding_required_documents", "onboarding_tasks",
    "onboarding_templates", "promotion_history", "rag_chunks", "salary_history",
    "skill_gap_analyses", "training_assignments", "training_programs",
)

WRITE_TENANT_FUNCTION = """
CREATE OR REPLACE FUNCTION public.tf_write_tenant_id() RETURNS bigint
LANGUAGE plpgsql STABLE SET search_path = pg_catalog AS $$
DECLARE
    active_id bigint := NULLIF(current_setting('app.tenant_id', true), '')::bigint;
BEGIN
    IF active_id IS NOT NULL THEN
        RETURN active_id;
    END IF;

    -- Compatibility for existing default-organization writers during the staged rollout.
    RETURN (SELECT id FROM public.tenants WHERE slug = 'default');
END;
$$
"""


def partition_statements(table: str) -> tuple[str, ...]:
    if table not in TENANT_TABLES:
        raise ValueError(f"Unclassified tenant table: {table}")
    return (
        f"ALTER TABLE public.{table} ADD COLUMN IF NOT EXISTS tenant_id bigint REFERENCES public.tenants(id)",
        f"UPDATE public.{table} SET tenant_id = (SELECT id FROM public.tenants WHERE slug = 'default') "
        "WHERE tenant_id IS NULL",
        f"ALTER TABLE public.{table} ALTER COLUMN tenant_id SET DEFAULT public.tf_write_tenant_id(), "
        "ALTER COLUMN tenant_id SET NOT NULL",
        f"CREATE INDEX IF NOT EXISTS ix_{table}_tenant_id ON public.{table} (tenant_id)",
    )
