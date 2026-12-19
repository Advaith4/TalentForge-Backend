TENANT_KEYS = (
    ("departments", "name"), ("designations", "name"),
    ("employees", "user_id"), ("employees", "employee_code"), ("employee_profiles", "user_id"),
)


def install_tenant_keys():
    # Unique indexes build before legacy constraints are dropped. A duplicate in
    # one organization aborts the transaction and must be resolved by its owner.
    for table, column in TENANT_KEYS:
        yield f"CREATE UNIQUE INDEX IF NOT EXISTS ux_{table}_tenant_{column} ON public.{table} (tenant_id, {column})"
    yield "ALTER TABLE public.departments DROP CONSTRAINT IF EXISTS departments_name_key"
    for table, column in TENANT_KEYS:
        if table in {"employees", "employee_profiles"}:
            yield f"ALTER TABLE public.{table} DROP CONSTRAINT IF EXISTS {table}_{column}_key"
            yield f"DROP INDEX IF EXISTS public.ix_{table}_{column}"
            yield f"CREATE INDEX ix_{table}_{column} ON public.{table} ({column})"
    yield "ALTER TABLE public.rag_chunks DROP CONSTRAINT rag_chunks_pkey"
    yield "ALTER TABLE public.rag_chunks ADD CONSTRAINT rag_chunks_pkey PRIMARY KEY (tenant_id, collection_name, id)"
