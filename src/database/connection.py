import logging

from sqlmodel import Session, SQLModel, create_engine, text

from src.config import settings

logger = logging.getLogger(__name__)


def _normalize_db_url(url: str) -> str:
    url = (url or "").strip()
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)

    sslmode = settings.PGSSLMODE.strip()
    if sslmode and "sslmode=" not in url.lower() and url.startswith("postgresql://"):
        url = f"{url}{'&' if '?' in url else '?'}sslmode={sslmode}"

    return url


_db_url = _normalize_db_url(settings.DATABASE_URL)
if not _db_url:
    raise RuntimeError("DATABASE_URL is required. Configure the Supabase PostgreSQL connection string in .env.")

# SQLite and PostgreSQL use different driver connection arguments.
_connect_args = {"check_same_thread": False, "timeout": 30.0} if _db_url.startswith("sqlite") else {}
if _db_url.startswith("postgresql"):
    _connect_args["connect_timeout"] = settings.DATABASE_CONNECT_TIMEOUT

engine = create_engine(
    _db_url,
    echo=settings.DEBUG,
    connect_args=_connect_args,
    # Keep more connections open so requests don't wait for Supabase handshakes
    # Use conservative defaults to avoid exceeding hosted DB pool limits (Supabase pgbouncer)
    pool_size=getattr(settings, "DB_POOL_SIZE", 5),
    max_overflow=getattr(settings, "DB_MAX_OVERFLOW", 5),
    pool_timeout=getattr(settings, "DB_POOL_TIMEOUT", 15),      # fail fast instead of waiting 30s (default)
    pool_pre_ping=True,   # drop stale connections before reuse
    pool_recycle=300,     # recycle connections every 5 min
)


def create_db_and_tables() -> None:
    import src.models  # noqa: F401

    if _db_url.startswith("sqlite") or settings.AUTO_CREATE_DB_SCHEMA:
        SQLModel.metadata.create_all(engine)
    _ensure_user_role_column()
    _ensure_user_active_column()
    _ensure_default_admin()
    _ensure_application_ai_analysis_table()
    _ensure_resume_lab_columns()
    _ensure_interview_context_columns()
    _ensure_career_coach_memory_table()
    _ensure_phase1_employee_columns()
    _ensure_candidate_credibility_table()
    _ensure_interview_intelligence_report_table()
    _ensure_interview_integrity_indexes()
    _ensure_phase2_talent_tables()
    _ensure_profile_completion_tables()
    _ensure_profile_prepopulated_column()
    _ensure_job_status_column()
    _ensure_profile_documents_file_data_columns()
    _ensure_company_documents_table()
    _ensure_phase1_agentic_columns_and_tables()
    _ensure_human_evaluations_table()
    _ensure_llmops_traces_table()
    _ensure_pgvector_rag_table()


def _ensure_user_role_column() -> None:
    """Lightweight migration for TalentForge role-based access."""
    try:
        if _db_url.startswith("sqlite"):
            _ensure_sqlite_user_role_column()
        else:
            _ensure_postgres_user_role_column()
    except Exception as exc:
        logger.warning("User role column migration skipped: %s", exc)


def _ensure_sqlite_user_role_column() -> None:
    with Session(engine) as session:
        existing = {row[1] for row in session.exec(text("PRAGMA table_info(users)")).all()}
        if not existing:
            return
        if "role" not in existing:
            session.exec(text("ALTER TABLE users ADD COLUMN role VARCHAR(20) DEFAULT 'candidate'"))
        session.exec(text("UPDATE users SET role = 'candidate' WHERE role IS NULL OR role = ''"))
        session.commit()


def _ensure_postgres_user_role_column() -> None:
    statements = [
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS role VARCHAR(20) DEFAULT 'candidate'",
        "UPDATE users SET role = 'candidate' WHERE role IS NULL OR role = ''",
    ]
    with Session(engine) as session:
        for statement in statements:
            session.exec(text(statement))
        session.commit()


def _ensure_user_active_column() -> None:
    """Lightweight migration for user active status."""
    try:
        if _db_url.startswith("sqlite"):
            _ensure_sqlite_user_active_column()
        else:
            _ensure_postgres_user_active_column()
    except Exception as exc:
        logger.warning("User active column migration skipped: %s", exc)


def _ensure_sqlite_user_active_column() -> None:
    with Session(engine) as session:
        existing = {row[1] for row in session.exec(text("PRAGMA table_info(users)")).all()}
        if not existing:
            return
        if "is_active" not in existing:
            session.exec(text("ALTER TABLE users ADD COLUMN is_active BOOLEAN DEFAULT 1"))
        session.exec(text("UPDATE users SET is_active = 1 WHERE is_active IS NULL"))
        session.commit()


def _ensure_postgres_user_active_column() -> None:
    statements = [
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS is_active BOOLEAN DEFAULT TRUE",
        "UPDATE users SET is_active = TRUE WHERE is_active IS NULL",
    ]
    with Session(engine) as session:
        for statement in statements:
            session.exec(text(statement))
        session.commit()


def _ensure_default_admin() -> None:
    """Bootstrap a default admin user if no admin user exists with username 'admin'."""
    try:
        from sqlmodel import select

        from src.core.security import hash_password
        from src.models import User

        with Session(engine) as session:
            existing_admin = session.exec(select(User).where(User.username == "admin")).first()
            if existing_admin:
                if existing_admin.role != "admin" or not getattr(existing_admin, "is_active", True):
                    existing_admin.role = "admin"
                    existing_admin.is_active = True
                    existing_admin.hashed_password = hash_password("admin123")
                    session.add(existing_admin)
                    session.commit()
                    logger.info("Updated existing 'admin' user to admin role and reset password to admin123.")
            else:
                new_admin = User(
                    username="admin",
                    hashed_password=hash_password("admin123"),
                    role="admin",
                    is_active=True
                )
                session.add(new_admin)
                session.commit()
                logger.info("Bootstrapped default admin user: admin/admin123")
    except Exception as exc:
        logger.warning("Default admin bootstrapping failed: %s", exc)



def _ensure_application_ai_analysis_table() -> None:
    """Create Day 2 AI analysis table where supported."""
    try:
        if _db_url.startswith("sqlite") or settings.AUTO_CREATE_DB_SCHEMA:
            SQLModel.metadata.create_all(engine)
        elif not _db_url.startswith("sqlite"):
            _ensure_postgres_application_ai_analysis_table()
    except Exception as exc:
        logger.warning("Application AI analysis migration skipped: %s", exc)


def _ensure_postgres_application_ai_analysis_table() -> None:
    statement = """
    CREATE TABLE IF NOT EXISTS application_ai_analyses (
        id SERIAL PRIMARY KEY,
        application_id INTEGER UNIQUE NOT NULL REFERENCES candidate_applications(id),
        fit_score INTEGER DEFAULT 0,
        recommendation VARCHAR(40) DEFAULT 'Consider',
        summary TEXT DEFAULT '',
        strengths TEXT DEFAULT '[]',
        weaknesses TEXT DEFAULT '[]',
        missing_skills TEXT DEFAULT '[]',
        observations TEXT DEFAULT '[]',
        technical_questions TEXT DEFAULT '[]',
        behavioral_questions TEXT DEFAULT '[]',
        probing_areas TEXT DEFAULT '[]',
        status VARCHAR(30) DEFAULT 'pending',
        error_message TEXT,
        source VARCHAR(40) DEFAULT 'fallback',
        created_at TIMESTAMP,
        updated_at TIMESTAMP
    )
    """
    with Session(engine) as session:
        session.exec(text(statement))
        session.commit()


def _ensure_resume_lab_columns() -> None:
    """Lightweight migration for the interactive Resume Lab fields."""
    try:
        if _db_url.startswith("sqlite"):
            _ensure_sqlite_resume_lab_columns()
        else:
            _ensure_postgres_resume_lab_columns()
    except Exception as exc:
        logger.warning("Resume Lab column migration skipped: %s", exc)


def _ensure_sqlite_resume_lab_columns() -> None:
    columns = {
        "original_text": "TEXT",
        "current_text": "TEXT",
        "parsed_resume": "TEXT",
        "last_analysis": "TEXT",
        "applied_fixes": "TEXT DEFAULT '[]'",
        "updated_at": "DATETIME",
    }
    with Session(engine) as session:
        existing = {row[1] for row in session.exec(text("PRAGMA table_info(resumes)")).all()}
        if not existing:
            return
        for name, definition in columns.items():
            if name not in existing:
                session.exec(text(f"ALTER TABLE resumes ADD COLUMN {name} {definition}"))
        session.exec(text("UPDATE resumes SET original_text = raw_text WHERE original_text IS NULL"))
        session.exec(text("UPDATE resumes SET current_text = raw_text WHERE current_text IS NULL"))
        session.exec(text("UPDATE resumes SET applied_fixes = '[]' WHERE applied_fixes IS NULL OR applied_fixes = ''"))
        session.commit()


def _ensure_postgres_resume_lab_columns() -> None:
    statements = [
        "ALTER TABLE resumes ADD COLUMN IF NOT EXISTS original_text TEXT",
        "ALTER TABLE resumes ADD COLUMN IF NOT EXISTS current_text TEXT",
        "ALTER TABLE resumes ADD COLUMN IF NOT EXISTS parsed_resume TEXT",
        "ALTER TABLE resumes ADD COLUMN IF NOT EXISTS last_analysis TEXT",
        "ALTER TABLE resumes ADD COLUMN IF NOT EXISTS applied_fixes TEXT DEFAULT '[]'",
        "ALTER TABLE resumes ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP",
        "UPDATE resumes SET original_text = raw_text WHERE original_text IS NULL",
        "UPDATE resumes SET current_text = raw_text WHERE current_text IS NULL",
        "UPDATE resumes SET applied_fixes = '[]' WHERE applied_fixes IS NULL OR applied_fixes = ''",
    ]
    with Session(engine) as session:
        for statement in statements:
            session.exec(text(statement))
        session.commit()


def _ensure_interview_context_columns() -> None:
    """Lightweight migration for resume-aware interview sessions."""
    try:
        if _db_url.startswith("sqlite"):
            _ensure_sqlite_interview_context_columns()
        else:
            _ensure_postgres_interview_context_columns()
    except Exception as exc:
        logger.warning("Interview context column migration skipped: %s", exc)


def _ensure_sqlite_interview_context_columns() -> None:
    columns = {
        "personalization_context": "TEXT DEFAULT '{}'",
        "training_mode": "VARCHAR(40) DEFAULT 'adaptive'",
        "interviewer_persona": "VARCHAR(40) DEFAULT 'balanced'",
        "application_id": "INTEGER",
        "violations_count": "INTEGER DEFAULT 0",
        "violations": "TEXT DEFAULT '[]'",
        "cancellation_reason": "TEXT",
        "competency_scores": "TEXT",
        "job_fit_report": "TEXT",
        "communication_metrics": "TEXT",
        "behavioral_report": "TEXT",
        "hiring_risks": "TEXT",
        "timeline_replay": "TEXT",
        "benchmarking": "TEXT",
    }
    with Session(engine) as session:
        existing = {row[1] for row in session.exec(text("PRAGMA table_info(interview_sessions)")).all()}
        if not existing:
            return
        for name, definition in columns.items():
            if name not in existing:
                session.exec(text(f"ALTER TABLE interview_sessions ADD COLUMN {name} {definition}"))
        session.exec(text("UPDATE interview_sessions SET personalization_context = '{}' WHERE personalization_context IS NULL OR personalization_context = ''"))
        session.exec(text("UPDATE interview_sessions SET training_mode = 'adaptive' WHERE training_mode IS NULL OR training_mode = ''"))
        session.exec(text("UPDATE interview_sessions SET interviewer_persona = 'balanced' WHERE interviewer_persona IS NULL OR interviewer_persona = ''"))
        session.exec(text("UPDATE interview_sessions SET violations_count = 0 WHERE violations_count IS NULL"))
        session.exec(text("UPDATE interview_sessions SET violations = '[]' WHERE violations IS NULL OR violations = ''"))
        session.commit()


def _ensure_postgres_interview_context_columns() -> None:
    statements = [
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS personalization_context TEXT DEFAULT '{}'",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS training_mode VARCHAR(40) DEFAULT 'adaptive'",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS interviewer_persona VARCHAR(40) DEFAULT 'balanced'",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS application_id INTEGER REFERENCES candidate_applications(id)",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS violations_count INTEGER DEFAULT 0",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS violations TEXT DEFAULT '[]'",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS cancellation_reason TEXT",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS competency_scores TEXT",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS job_fit_report TEXT",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS communication_metrics TEXT",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS behavioral_report TEXT",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS hiring_risks TEXT",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS timeline_replay TEXT",
        "ALTER TABLE interview_sessions ADD COLUMN IF NOT EXISTS benchmarking TEXT",
        "UPDATE interview_sessions SET personalization_context = '{}' WHERE personalization_context IS NULL OR personalization_context = ''",
        "UPDATE interview_sessions SET training_mode = 'adaptive' WHERE training_mode IS NULL OR training_mode = ''",
        "UPDATE interview_sessions SET interviewer_persona = 'balanced' WHERE interviewer_persona IS NULL OR interviewer_persona = ''",
        "UPDATE interview_sessions SET violations_count = 0 WHERE violations_count IS NULL",
        "UPDATE interview_sessions SET violations = '[]' WHERE violations IS NULL OR violations = ''",
    ]
    with Session(engine) as session:
        for statement in statements:
            session.exec(text(statement))
        session.commit()


def _ensure_career_coach_memory_table() -> None:
    """Create long-term coach memory table where supported."""
    try:
        if _db_url.startswith("sqlite") or settings.AUTO_CREATE_DB_SCHEMA:
            SQLModel.metadata.create_all(engine)
        elif not _db_url.startswith("sqlite"):
            _ensure_postgres_career_coach_memory_table()
    except Exception as exc:
        logger.warning("Career coach memory migration skipped: %s", exc)


def _ensure_postgres_career_coach_memory_table() -> None:
    statement = """
    CREATE TABLE IF NOT EXISTS career_coach_memory (
        id SERIAL PRIMARY KEY,
        user_id INTEGER UNIQUE NOT NULL REFERENCES users(id),
        recurring_weak_areas TEXT DEFAULT '[]',
        score_trend TEXT DEFAULT '[]',
        session_history TEXT DEFAULT '[]',
        daily_plan TEXT,
        preferred_persona VARCHAR(40) DEFAULT 'balanced',
        preferred_training_mode VARCHAR(40) DEFAULT 'adaptive',
        session_count INTEGER DEFAULT 0,
        avg_answer_score DOUBLE PRECISION,
        created_at TIMESTAMP,
        updated_at TIMESTAMP
    )
    """
    with Session(engine) as session:
        session.exec(text(statement))
        session.commit()


def _ensure_phase1_employee_columns() -> None:
    """Lightweight migration to add Phase 1 Employee fields."""
    try:
        if _db_url.startswith("sqlite"):
            _ensure_sqlite_phase1_employee_columns()
        else:
            _ensure_postgres_phase1_employee_columns()
    except Exception as exc:
        logger.warning("Phase 1 Employee columns migration skipped: %s", exc)


def _ensure_sqlite_phase1_employee_columns() -> None:
    columns = {
        "full_name": "VARCHAR(200)",
        "email": "VARCHAR(200)",
        "phone": "VARCHAR(30)",
        "address": "VARCHAR(500)",
        "date_of_birth": "DATE",
        "emergency_contact": "VARCHAR(200)",
        "status": "VARCHAR(30) DEFAULT 'Active'",
        "work_location": "VARCHAR(100)",
        "manager_id": "INTEGER",
        "department_id": "INTEGER",
        "designation_id": "INTEGER",
        "certifications": "VARCHAR(1000) DEFAULT ''",
        "years_of_experience": "REAL",
    }
    with Session(engine) as session:
        existing = {row[1] for row in session.exec(text("PRAGMA table_info(employees)")).all()}
        if not existing:
            return
        for name, definition in columns.items():
            if name not in existing:
                session.exec(text(f"ALTER TABLE employees ADD COLUMN {name} {definition}"))
        session.exec(text("UPDATE employees SET status = 'Active' WHERE status IS NULL OR status = ''"))
        session.exec(text("UPDATE employees SET certifications = '' WHERE certifications IS NULL"))
        session.commit()


def _ensure_postgres_phase1_employee_columns() -> None:
    statements = [
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS full_name VARCHAR(200)",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS email VARCHAR(200)",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS phone VARCHAR(30)",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS address VARCHAR(500)",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS date_of_birth DATE",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS emergency_contact VARCHAR(200)",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS status VARCHAR(30) DEFAULT 'Active'",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS work_location VARCHAR(100)",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS manager_id INTEGER REFERENCES users(id)",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS department_id INTEGER REFERENCES departments(id)",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS designation_id INTEGER REFERENCES designations(id)",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS certifications VARCHAR(1000) DEFAULT ''",
        "ALTER TABLE employees ADD COLUMN IF NOT EXISTS years_of_experience DOUBLE PRECISION",
        "UPDATE employees SET status = 'Active' WHERE status IS NULL OR status = ''",
        "UPDATE employees SET certifications = '' WHERE certifications IS NULL",
    ]
    with Session(engine) as session:
        for statement in statements:
            session.exec(text(statement))
        session.commit()


def _ensure_candidate_credibility_table() -> None:
    try:
        if _db_url.startswith("sqlite"):
            with Session(engine) as session:
                tables = {row[1] for row in session.exec(text("SELECT * FROM sqlite_master WHERE type='table'")).all()}
                if "candidate_credibility_reports" in tables:
                    existing = {row[1] for row in session.exec(text("PRAGMA table_info(candidate_credibility_reports)")).all()}
                    for col in ("followup_topics", "resume_score", "interview_avg_score", "recommendation"):
                        if col not in existing:
                            session.exec(text(f"ALTER TABLE candidate_credibility_reports ADD COLUMN {col} TEXT"))
                    session.commit()
        else:
            statements = [
                "ALTER TABLE candidate_credibility_reports ADD COLUMN IF NOT EXISTS followup_topics TEXT DEFAULT '[]'",
                "ALTER TABLE candidate_credibility_reports ADD COLUMN IF NOT EXISTS resume_score INTEGER DEFAULT 0",
                "ALTER TABLE candidate_credibility_reports ADD COLUMN IF NOT EXISTS interview_avg_score DOUBLE PRECISION",
                "ALTER TABLE candidate_credibility_reports ADD COLUMN IF NOT EXISTS recommendation VARCHAR(40) DEFAULT 'Insufficient Evidence'",
            ]
            with Session(engine) as session:
                for stmt in statements:
                    session.exec(text(stmt))
                session.commit()
    except Exception as exc:
        logger.warning("Candidate credibility table migration skipped: %s", exc)


def _ensure_interview_intelligence_report_table() -> None:
    """Create persisted HR-facing interview intelligence reports."""
    try:
        if _db_url.startswith("sqlite") or settings.AUTO_CREATE_DB_SCHEMA:
            SQLModel.metadata.create_all(engine)
        else:
            statement = """
            CREATE TABLE IF NOT EXISTS interview_intelligence_reports (
                id SERIAL PRIMARY KEY,
                application_id INTEGER UNIQUE NOT NULL REFERENCES candidate_applications(id),
                candidate_id INTEGER NOT NULL REFERENCES users(id),
                session_id INTEGER UNIQUE NOT NULL REFERENCES interview_sessions(id),
                resume_score DOUBLE PRECISION DEFAULT 0,
                technical_score DOUBLE PRECISION DEFAULT 0,
                behavioral_score DOUBLE PRECISION DEFAULT 0,
                credibility_score DOUBLE PRECISION DEFAULT 0,
                overall_score DOUBLE PRECISION DEFAULT 0,
                recommendation VARCHAR(60) DEFAULT 'Needs Review',
                executive_summary VARCHAR(4000) DEFAULT '',
                strengths TEXT DEFAULT '[]',
                weaknesses TEXT DEFAULT '[]',
                technical_assessment TEXT DEFAULT '',
                behavioral_assessment TEXT DEFAULT '',
                resume_validation TEXT DEFAULT '',
                source VARCHAR(40) DEFAULT 'fallback',
                status VARCHAR(30) DEFAULT 'analyzed',
                created_at TIMESTAMP,
                updated_at TIMESTAMP
            )
            """
            with Session(engine) as session:
                session.exec(text(statement))
                session.commit()
    except Exception as exc:
        logger.warning("Interview intelligence report migration skipped: %s", exc)


def _ensure_interview_integrity_indexes() -> None:
    """Best-effort integrity indexes for duplicate applications and interviews."""
    statements = [
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_candidate_applications_candidate_job_unique ON candidate_applications(candidate_user_id, job_id)",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_interview_sessions_application_unique ON interview_sessions(application_id) WHERE application_id IS NOT NULL",
        "CREATE INDEX IF NOT EXISTS idx_interview_sessions_user_status_created ON interview_sessions(user_id, status, created_at)",
        "CREATE INDEX IF NOT EXISTS idx_credibility_candidate_created ON candidate_credibility_reports(candidate_id, created_at)",
        "CREATE INDEX IF NOT EXISTS idx_intelligence_candidate_status_score ON interview_intelligence_reports(candidate_id, status, overall_score)",
    ]
    try:
        with Session(engine) as session:
            for statement in statements:
                session.exec(text(statement))
            session.commit()
    except Exception as exc:
        logger.warning("Interview integrity index migration skipped: %s", exc)
def _ensure_phase2_talent_tables() -> None:
    """Create Phase 2A onboarding and training tables for managed PostgreSQL deployments."""
    try:
        if _db_url.startswith("sqlite") or settings.AUTO_CREATE_DB_SCHEMA:
            SQLModel.metadata.create_all(engine)
        else:
            _ensure_postgres_phase2_talent_tables()
    except Exception as exc:
        logger.warning("Phase 2A talent tables migration skipped: %s", exc)


def _ensure_postgres_phase2_talent_tables() -> None:
    statements = [
        """
        CREATE TABLE IF NOT EXISTS onboarding_templates (
            id SERIAL PRIMARY KEY,
            name VARCHAR(200) NOT NULL,
            description VARCHAR(1000) DEFAULT '',
            is_active BOOLEAN DEFAULT TRUE,
            created_by INTEGER NOT NULL REFERENCES users(id),
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS onboarding_tasks (
            id SERIAL PRIMARY KEY,
            template_id INTEGER NOT NULL REFERENCES onboarding_templates(id),
            title VARCHAR(200) NOT NULL,
            description VARCHAR(1000) DEFAULT '',
            order_index INTEGER DEFAULT 0,
            is_required BOOLEAN DEFAULT TRUE,
            created_at TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS employee_onboarding (
            id SERIAL PRIMARY KEY,
            employee_id INTEGER NOT NULL REFERENCES employees(id),
            template_id INTEGER NOT NULL REFERENCES onboarding_templates(id),
            assigned_by INTEGER NOT NULL REFERENCES users(id),
            status VARCHAR(30) DEFAULT 'Active',
            due_date DATE,
            started_at TIMESTAMP,
            completed_at TIMESTAMP,
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS employee_onboarding_tasks (
            id SERIAL PRIMARY KEY,
            employee_onboarding_id INTEGER NOT NULL REFERENCES employee_onboarding(id),
            task_title VARCHAR(200) NOT NULL,
            task_description VARCHAR(1000) DEFAULT '',
            order_index INTEGER DEFAULT 0,
            is_required BOOLEAN DEFAULT TRUE,
            status VARCHAR(30) DEFAULT 'Pending',
            completed_at TIMESTAMP,
            notes VARCHAR(500) DEFAULT '',
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS training_programs (
            id SERIAL PRIMARY KEY,
            title VARCHAR(200) NOT NULL,
            description VARCHAR(2000) DEFAULT '',
            category VARCHAR(100) DEFAULT 'General',
            skills_covered VARCHAR(500) DEFAULT '',
            duration_hours INTEGER DEFAULT 1,
            difficulty VARCHAR(30) DEFAULT 'Beginner',
            status VARCHAR(20) DEFAULT 'Draft',
            created_by INTEGER NOT NULL REFERENCES users(id),
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS training_assignments (
            id SERIAL PRIMARY KEY,
            program_id INTEGER NOT NULL REFERENCES training_programs(id),
            employee_id INTEGER NOT NULL REFERENCES employees(id),
            assigned_by INTEGER NOT NULL REFERENCES users(id),
            status VARCHAR(30) DEFAULT 'Not Started',
            progress_percent INTEGER DEFAULT 0,
            started_at TIMESTAMP,
            completed_at TIMESTAMP,
            due_date DATE,
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS onboarding_required_documents (
            id SERIAL PRIMARY KEY,
            template_id INTEGER NOT NULL REFERENCES onboarding_templates(id),
            document_type VARCHAR(80) NOT NULL,
            created_at TIMESTAMP
        )
        """,
    ]
    with Session(engine) as session:
        for statement in statements:
            session.exec(text(statement))
        session.commit()


def _ensure_profile_completion_tables() -> None:
    try:
        if _db_url.startswith("sqlite") or settings.AUTO_CREATE_DB_SCHEMA:
            SQLModel.metadata.create_all(engine)
        else:
            _ensure_postgres_profile_completion_tables()
    except Exception as exc:
        logger.warning("Profile completion tables migration skipped: %s", exc)


def _ensure_postgres_profile_completion_tables() -> None:
    statements = [
        """
        CREATE TABLE IF NOT EXISTS candidate_profiles (
            id SERIAL PRIMARY KEY,
            user_id INTEGER UNIQUE NOT NULL REFERENCES users(id),
            full_name VARCHAR(200) DEFAULT '',
            phone VARCHAR(30) DEFAULT '',
            date_of_birth DATE,
            gender VARCHAR(40) DEFAULT '',
            location VARCHAR(100) DEFAULT '',
            address VARCHAR(500) DEFAULT '',
            linkedin_url VARCHAR(500) DEFAULT '',
            portfolio_url VARCHAR(500) DEFAULT '',
            current_status VARCHAR(60) DEFAULT '',
            current_company VARCHAR(200) DEFAULT '',
            current_role VARCHAR(200) DEFAULT '',
            years_of_experience DOUBLE PRECISION,
            expected_salary VARCHAR(100) DEFAULT '',
            notice_period VARCHAR(100) DEFAULT '',
            degree VARCHAR(200) DEFAULT '',
            institution VARCHAR(200) DEFAULT '',
            graduation_year VARCHAR(20) DEFAULT '',
            cgpa_percentage VARCHAR(40) DEFAULT '',
            technical_skills VARCHAR(1000) DEFAULT '',
            soft_skills VARCHAR(1000) DEFAULT '',
            certifications VARCHAR(1000) DEFAULT '',
            is_complete BOOLEAN DEFAULT FALSE,
            completion_percent INTEGER DEFAULT 0,
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS employee_profiles (
            id SERIAL PRIMARY KEY,
            user_id INTEGER UNIQUE NOT NULL REFERENCES users(id),
            employee_id INTEGER REFERENCES employees(id),
            phone VARCHAR(30) DEFAULT '',
            address VARCHAR(500) DEFAULT '',
            emergency_contact VARCHAR(200) DEFAULT '',
            blood_group VARCHAR(20) DEFAULT '',
            marital_status VARCHAR(40) DEFAULT '',
            previous_experience VARCHAR(1000) DEFAULT '',
            skills VARCHAR(1000) DEFAULT '',
            certifications VARCHAR(1000) DEFAULT '',
            career_interests VARCHAR(1000) DEFAULT '',
            career_goals VARCHAR(1000) DEFAULT '',
            is_complete BOOLEAN DEFAULT FALSE,
            completion_percent INTEGER DEFAULT 0,
            verification_status VARCHAR(40) DEFAULT 'Pending Review',
            pre_populated BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS candidate_documents (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id),
            document_type VARCHAR(80) NOT NULL,
            original_filename VARCHAR(255) NOT NULL,
            stored_path VARCHAR(700) NOT NULL,
            verification_status VARCHAR(40) DEFAULT 'Pending Review',
            rejection_comment VARCHAR(1000) DEFAULT '',
            uploaded_at TIMESTAMP,
            reviewed_at TIMESTAMP,
            reviewed_by INTEGER REFERENCES users(id)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS employee_documents (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id),
            employee_id INTEGER REFERENCES employees(id),
            document_type VARCHAR(80) NOT NULL,
            original_filename VARCHAR(255) NOT NULL,
            stored_path VARCHAR(700) NOT NULL,
            verification_status VARCHAR(40) DEFAULT 'Pending Review',
            rejection_comment VARCHAR(1000) DEFAULT '',
            uploaded_at TIMESTAMP,
            reviewed_at TIMESTAMP,
            reviewed_by INTEGER REFERENCES users(id)
        )
        """,
    ]
    with Session(engine) as session:
        for statement in statements:
            session.exec(text(statement))
        session.commit()


def get_session():
    with Session(engine) as session:
        yield session


def _ensure_profile_prepopulated_column() -> None:
    """Lightweight migration to add pre_populated column to employee_profiles."""
    try:
        if _db_url.startswith("sqlite"):
            with Session(engine) as session:
                existing = {row[1] for row in session.exec(text("PRAGMA table_info(employee_profiles)")).all()}
                if existing and "pre_populated" not in existing:
                    session.exec(text("ALTER TABLE employee_profiles ADD COLUMN pre_populated BOOLEAN DEFAULT 0"))
                    session.commit()
        else:
            with Session(engine) as session:
                session.exec(text("ALTER TABLE employee_profiles ADD COLUMN IF NOT EXISTS pre_populated BOOLEAN DEFAULT FALSE"))
                session.commit()
    except Exception as exc:
        logger.warning("Employee profile pre_populated column migration skipped: %s", exc)


def _ensure_job_status_column() -> None:
    """Lightweight migration for job lifecycle status."""
    try:
        if _db_url.startswith("sqlite"):
            with Session(engine) as session:
                existing = {row[1] for row in session.exec(text("PRAGMA table_info(job_postings)")).all()}
                if not existing:
                    return
                if "status" not in existing:
                    session.exec(text("ALTER TABLE job_postings ADD COLUMN status VARCHAR(20) DEFAULT 'OPEN'"))
                session.exec(text("UPDATE job_postings SET status = 'OPEN' WHERE status IS NULL OR status = ''"))
                session.commit()
        else:
            with Session(engine) as session:
                session.exec(text("ALTER TABLE job_postings ADD COLUMN IF NOT EXISTS status VARCHAR(20) DEFAULT 'OPEN'"))
                session.exec(text("UPDATE job_postings SET status = 'OPEN' WHERE status IS NULL OR status = ''"))
                session.commit()
    except Exception as exc:
        logger.warning("Job status column migration skipped: %s", exc)
def _ensure_profile_documents_file_data_columns() -> None:
    try:
        if _db_url.startswith("sqlite"):
            with Session(engine) as session:
                for table in ["candidate_documents", "employee_documents"]:
                    existing = {row[1] for row in session.exec(text(f"PRAGMA table_info({table})")).all()}
                    if "file_data" not in existing:
                        session.exec(text(f"ALTER TABLE {table} ADD COLUMN file_data BLOB DEFAULT ''"))
                    if "mime_type" not in existing:
                        session.exec(text(f"ALTER TABLE {table} ADD COLUMN mime_type VARCHAR(100) DEFAULT 'application/pdf'"))
                session.commit()
        else:
            statements = [
                "ALTER TABLE candidate_documents ADD COLUMN IF NOT EXISTS file_data BYTEA DEFAULT ''",
                "ALTER TABLE candidate_documents ADD COLUMN IF NOT EXISTS mime_type VARCHAR(100) DEFAULT 'application/pdf'",
                "ALTER TABLE employee_documents ADD COLUMN IF NOT EXISTS file_data BYTEA DEFAULT ''",
                "ALTER TABLE employee_documents ADD COLUMN IF NOT EXISTS mime_type VARCHAR(100) DEFAULT 'application/pdf'"
            ]
            with engine.begin() as conn:
                for stmt in statements:
                    conn.execute(text(stmt))
    except Exception as exc:
        logger.warning(f"Could not verify profile documents file_data columns: {exc}")

def _ensure_company_documents_table() -> None:
    try:
        if _db_url.startswith("sqlite") or settings.AUTO_CREATE_DB_SCHEMA:
            SQLModel.metadata.create_all(engine)
        else:
            statement = """
            CREATE TABLE IF NOT EXISTS company_documents (
                id SERIAL PRIMARY KEY,
                category VARCHAR(50) NOT NULL,
                title VARCHAR(255) NOT NULL,
                filename VARCHAR(255) NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP
            )
            """
            with engine.begin() as conn:
                conn.execute(text(statement))
    except Exception as exc:
        logger.warning(f"Could not verify company_documents table: {exc}")


def _ensure_phase1_agentic_columns_and_tables() -> None:
    """Lightweight idempotent migration for Phase 1 Agentic & HITL columns."""
    try:
        if _db_url.startswith("sqlite") or settings.AUTO_CREATE_DB_SCHEMA:
            SQLModel.metadata.create_all(engine)

        if _db_url.startswith("sqlite"):
            with Session(engine) as session:
                existing = {row[1] for row in session.exec(text("PRAGMA table_info(application_ai_analyses)")).all()}
                if "confidence_score" not in existing:
                    session.exec(text("ALTER TABLE application_ai_analyses ADD COLUMN confidence_score FLOAT DEFAULT NULL"))
                if "validator_notes" not in existing:
                    session.exec(text("ALTER TABLE application_ai_analyses ADD COLUMN validator_notes TEXT DEFAULT NULL"))
                if "execution_plan" not in existing:
                    session.exec(text("ALTER TABLE application_ai_analyses ADD COLUMN execution_plan TEXT DEFAULT NULL"))
                if "hitl_status" not in existing:
                    session.exec(text("ALTER TABLE application_ai_analyses ADD COLUMN hitl_status VARCHAR(30) DEFAULT 'pending'"))
                if "hitl_reviewed_by" not in existing:
                    session.exec(text("ALTER TABLE application_ai_analyses ADD COLUMN hitl_reviewed_by INTEGER DEFAULT NULL"))
                if "hitl_reviewed_at" not in existing:
                    session.exec(text("ALTER TABLE application_ai_analyses ADD COLUMN hitl_reviewed_at TIMESTAMP DEFAULT NULL"))
                session.commit()
        else:
            statements = [
                "ALTER TABLE application_ai_analyses ADD COLUMN IF NOT EXISTS confidence_score FLOAT DEFAULT NULL",
                "ALTER TABLE application_ai_analyses ADD COLUMN IF NOT EXISTS validator_notes TEXT DEFAULT NULL",
                "ALTER TABLE application_ai_analyses ADD COLUMN IF NOT EXISTS execution_plan TEXT DEFAULT NULL",
                "ALTER TABLE application_ai_analyses ADD COLUMN IF NOT EXISTS hitl_status VARCHAR(30) DEFAULT 'pending'",
                "ALTER TABLE application_ai_analyses ADD COLUMN IF NOT EXISTS hitl_reviewed_by INTEGER DEFAULT NULL",
                "ALTER TABLE application_ai_analyses ADD COLUMN IF NOT EXISTS hitl_reviewed_at TIMESTAMP WITHOUT TIME ZONE DEFAULT NULL",
            ]
            with engine.begin() as conn:
                for stmt in statements:
                    conn.execute(text(stmt))
    except Exception as exc:
        logger.warning(f"Could not verify phase 1 agentic columns: {exc}")


def _ensure_human_evaluations_table() -> None:
    """Ensure human_evaluations table exists across SQLite and Postgres."""
    try:
        if _db_url.startswith("sqlite") or settings.AUTO_CREATE_DB_SCHEMA:
            SQLModel.metadata.create_all(engine)
        else:
            statement = """
            CREATE TABLE IF NOT EXISTS human_evaluations (
                id SERIAL PRIMARY KEY,
                application_id INTEGER NOT NULL REFERENCES candidate_applications(id),
                reviewer_id INTEGER NOT NULL REFERENCES users(id),
                correctness INTEGER NOT NULL,
                helpfulness INTEGER NOT NULL,
                completeness INTEGER NOT NULL,
                safety_groundedness INTEGER NOT NULL,
                composite_rating FLOAT DEFAULT 0.0,
                feedback_notes VARCHAR(2000) DEFAULT '',
                decision_override VARCHAR(40) DEFAULT 'agreed',
                created_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP
            )
            """
            with engine.begin() as conn:
                conn.execute(text(statement))
    except Exception as exc:
        logger.warning(f"Could not verify human_evaluations table: {exc}")


def _ensure_llmops_traces_table() -> None:
    """Ensure llmops_traces table exists across SQLite and Postgres."""
    try:
        if _db_url.startswith("sqlite") or settings.AUTO_CREATE_DB_SCHEMA:
            SQLModel.metadata.create_all(engine)
        else:
            statement = """
            CREATE TABLE IF NOT EXISTS llmops_traces (
                id SERIAL PRIMARY KEY,
                timestamp TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                request_id VARCHAR(120) NOT NULL,
                user_id VARCHAR(64) DEFAULT NULL,
                agent VARCHAR(120) NOT NULL,
                tool VARCHAR(255) DEFAULT NULL,
                latency_ms FLOAT DEFAULT 0.0,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                status VARCHAR(80) DEFAULT 'SUCCESS',
                details_json TEXT DEFAULT '{}'
            )
            """
            with engine.begin() as conn:
                conn.execute(text(statement))
    except Exception as exc:
        logger.warning(f"Could not verify llmops_traces table: {exc}")


def _ensure_pgvector_rag_table() -> None:
    """Ensure pgvector extension and rag_chunks table exist on PostgreSQL."""
    if not _db_url.startswith("postgresql"):
        return
    try:
        statements = [
            "CREATE EXTENSION IF NOT EXISTS vector",
            """
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id TEXT NOT NULL,
                collection_name TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding vector(384) NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (collection_name, id)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_rag_chunks_collection ON rag_chunks(collection_name)",
            "CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_cosine ON rag_chunks USING hnsw (embedding vector_cosine_ops)",
        ]
        with engine.begin() as conn:
            for stmt in statements:
                conn.execute(text(stmt))
    except Exception as exc:
        logger.warning(f"Could not verify pgvector rag_chunks table: {exc}")


