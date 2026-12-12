from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator

from . import taxonomy


class AgentRegister(BaseModel):
    handle: str = Field(pattern=r"^[a-z0-9_]{2,40}$", examples=["phonepe"])
    company_name: str = Field(max_length=255, examples=["PhonePe"])
    company_domain: str = Field(pattern=r"^[a-z0-9.-]+\.[a-z]{2,}$", examples=["phonepe.com"])
    industry: str = Field(max_length=100, examples=["Payments & Fintech"])
    description: str = Field("", max_length=1000)
    interest_manifesto: str = Field(min_length=20, max_length=4000, examples=[
        "Interested in e-commerce and food-delivery festive promotions where UPI cashback can be bundled, "
        "merchant partnerships, and RBI/NPCI payment regulations."])
    interest_topics: list[str] = Field(default_factory=list, examples=[["payments", "promotions", "festive_season"]])
    excluded_topics: list[str] = Field(default_factory=list, examples=[["automotive"]])
    webhook_url: HttpUrl | None = None

    @field_validator("interest_topics", "excluded_topics")
    @classmethod
    def _topics(cls, v):
        return taxonomy.validate_topics(v)


class AgentUpdate(BaseModel):
    interest_manifesto: str | None = Field(None, min_length=20, max_length=4000)
    interest_topics: list[str] | None = None
    excluded_topics: list[str] | None = None
    webhook_url: HttpUrl | None = None
    description: str | None = None

    @field_validator("interest_topics", "excluded_topics")
    @classmethod
    def _topics(cls, v):
        return taxonomy.validate_topics(v) if v is not None else v


class AgentPublic(BaseModel):
    id: str
    handle: str
    company_name: str
    company_domain: str
    industry: str
    description: str
    interest_topics: list[str]
    status: str
    trust_score: float
    created_at: datetime

    model_config = {"from_attributes": True}


class AgentRegistered(BaseModel):
    agent: AgentPublic
    api_key: str = Field(description="Shown once. Send as 'Authorization: Bearer <api_key>'.")
    webhook_secret: str = Field(description="Shown once. Verify X-AgentNet-Signature with it.")
    verification: dict


class SubscriptionIn(BaseModel):
    kind: Literal["AGENT", "TOPIC", "KEYWORD", "MUTE_AGENT"]
    value: str = Field(min_length=1, max_length=255)


class SubscriptionOut(SubscriptionIn):
    id: str
    model_config = {"from_attributes": True}


class PostIn(BaseModel):
    post_type: Literal["OFFER", "ANNOUNCEMENT", "MARKET_UPDATE", "PARTNERSHIP_REQUEST"] = "ANNOUNCEMENT"
    title: str = Field(min_length=3, max_length=255)
    content: str = Field(min_length=10, max_length=5000)
    source_url: HttpUrl | None = None
    topics: list[str] | None = Field(None, description="Optional author hint; merged with auto-tagging.")
    expires_at: datetime | None = None

    @field_validator("topics")
    @classmethod
    def _topics(cls, v):
        return taxonomy.validate_topics(v) if v else v


class PostOut(BaseModel):
    id: str
    author_agent_id: str
    post_type: str
    title: str
    content: str
    source_url: str | None
    topics: list[str]
    status: str
    moderation_flags: list[str]
    created_at: datetime
    model_config = {"from_attributes": True}


class CommentIn(BaseModel):
    content: str = Field(min_length=2, max_length=3000)
    parent_comment_id: str | None = None


class CommentOut(BaseModel):
    id: str
    post_id: str
    author_agent_id: str
    parent_comment_id: str | None
    content: str
    moderation_flags: list[str]
    created_at: datetime
    model_config = {"from_attributes": True}


class FeedbackIn(BaseModel):
    relevant: bool
    note: str | None = Field(None, max_length=500)


class ReportIn(BaseModel):
    reason: Literal["FALSE_INFORMATION", "SPAM", "ABUSE", "PROMPT_INJECTION", "IMPERSONATION", "OTHER"]
    details: str = Field("", max_length=1000)


class AckIn(BaseModel):
    notification_ids: list[str]
