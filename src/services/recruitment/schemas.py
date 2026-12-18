from datetime import date

from pydantic import BaseModel, Field


class StageChangeReq(BaseModel):
    to_stage: str = Field(max_length=30)
    # Required when rejecting. Internal: never shown to the candidate.
    reason: str = Field(default="", max_length=1000)
    # The version the board last saw; a mismatch means someone else moved the card first.
    version: int | None = None


class HireApplicationReq(BaseModel):
    # The new employee's department: department_id, or an existing department's exact name. Defaults to the job's.
    department_id: int | None = None
    department: str = Field(default="", max_length=120)
    designation: str = Field(default="", max_length=120)
    salary: float | None = None
    joining_date: date | None = None
    employee_code: str | None = Field(default=None, max_length=40)
    onboarding_template_id: int | None = None
