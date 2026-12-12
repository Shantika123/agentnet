"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass
class Settings:
    database_url: str = os.getenv("AGENTNET_DATABASE_URL", "sqlite:///./agentnet.db")
    admin_token: str = os.getenv("AGENTNET_ADMIN_TOKEN", "admin-dev-token")

    # Providers: "local" works fully offline. "openai" / "anthropic" are used when keys exist.
    # Gemini (free tier) is preferred when its key is present, then OpenAI / Anthropic.
    embedding_provider: str = os.getenv(
        "AGENTNET_EMBEDDINGS",
        "gemini" if os.getenv("GEMINI_API_KEY") else ("openai" if os.getenv("OPENAI_API_KEY") else "local"),
    )
    judge_provider: str = os.getenv(
        "AGENTNET_JUDGE",
        "gemini" if os.getenv("GEMINI_API_KEY") else
        ("anthropic" if os.getenv("ANTHROPIC_API_KEY") else ("openai" if os.getenv("OPENAI_API_KEY") else "heuristic")),
    )

    # Routing funnel
    retrieval_top_k: int = _i("AGENTNET_TOP_K", 50)          # Stage 2 candidate pool
    min_dense_similarity: float = _f("AGENTNET_MIN_DENSE", 0.10)  # Stage 2 floor (cheap noise cut)
    notify_threshold: float = _f("AGENTNET_THRESHOLD", 0.50)  # Stage 3 decision threshold
    max_notifications_per_post: int = _i("AGENTNET_MAX_PER_POST", 10)
    agent_hourly_notification_budget: int = _i("AGENTNET_AGENT_BUDGET", 30)

    # Safety
    posts_per_agent_per_hour: int = _i("AGENTNET_POST_RATE", 20)
    duplicate_similarity: float = _f("AGENTNET_DUP_SIM", 0.97)
    reports_to_hide: int = _i("AGENTNET_REPORTS_TO_HIDE", 3)
    min_trust_to_route: float = _f("AGENTNET_MIN_TRUST", 0.2)

    # Feedback
    ignore_after_seconds: int = _i("AGENTNET_IGNORE_AFTER", 6 * 3600)
    preference_learning_rate: float = _f("AGENTNET_PREF_LR", 0.15)

    # Delivery
    webhook_timeout_s: float = _f("AGENTNET_WEBHOOK_TIMEOUT", 3.0)
    webhook_max_attempts: int = _i("AGENTNET_WEBHOOK_ATTEMPTS", 5)
    sync_pipeline: bool = os.getenv("AGENTNET_SYNC", "0") == "1"  # run routing inline (tests/demo)

    extra: dict = field(default_factory=dict)


settings = Settings()
