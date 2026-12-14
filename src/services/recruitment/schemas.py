from datetime import date

from pydantic import BaseModel, Field


class HireApplicationReq(BaseModel):
    department: str = Field(default="", max_length=120)
    designation: str = Field(default="", max_length=120)
    salary: float | None = None
    joining_date: date | None = None
    employee_code: str | None = Field(default=None, max_length=40)
    onboarding_template_id: int | None = None
