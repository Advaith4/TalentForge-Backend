from sqlalchemy import BigInteger, text
from sqlmodel import Field, SQLModel


class TenantScoped(SQLModel):
    tenant_id: int | None = Field(
        default=None,
        nullable=False,
        foreign_key="tenants.id",
        index=True,
        exclude=True,
        sa_type=BigInteger,
        sa_column_kwargs={"server_default": text("public.tf_write_tenant_id()")},
    )
