from datetime import date

from pydantic import BaseModel, Field


class LeaveCreateReq(BaseModel):
    leave_type: str = Field(default="General", max_length=60)
    start_date: date
    end_date: date
    reason: str = Field(default="", max_length=2000)


class LeaveDecisionReq(BaseModel):
    status: str = Field(pattern="^(Approved|Rejected)$")
    manager_note: str = Field(default="", max_length=2000)
