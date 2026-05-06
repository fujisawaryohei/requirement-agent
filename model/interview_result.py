from pydantic import BaseModel, Field

from .interview import Interview


class InterviewResult(BaseModel):
    interviews: list[Interview] = Field(
        default_factory=list, description="インタビュー結果のリスト"
    )
