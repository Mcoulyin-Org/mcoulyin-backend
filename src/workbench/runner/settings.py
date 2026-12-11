"""Runner configuration via environment variables (PRD FR-8)."""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RunnerSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RUN_",
        extra="ignore",
        populate_by_name=True,
    )

    # Concurrent tasks, sized to the LLM provider's RPM budget.
    workers: int = Field(default=4, ge=1)
    # Watchdog cutoff in minutes inside the 45-minute submission window.
    deadline_min: float = Field(default=38.0, gt=0)
    # Qdrant collection holding gazette Passage points (PRD §4.1).
    passages_collection: str = "jo_passages"
    # Optional local on-disk Qdrant directory for Docker-free runs (PRD §2.1).
    qdrant_path: Path | None = None
    # Per-request Qdrant timeout. The first searches on a cold on-disk index, or 8 workers
    # searching at once, took over 5 s and refused the question (7 of 49 dev questions, 2026-12-11;
    # 4 of 120 with 6 workers on local Ollama). 20 s: a slow search still answers, and a hung one
    # costs a task 20 s of the 38-minute window.
    qdrant_timeout_s: float = Field(default=20.0, gt=0)
    # Run the claim verifier on every cited answer (disable for A/B evals).
    verify: bool = True
    # Retry tasks that ended in outcome="fallback" once after the main pass if deadline permits.
    retry_fallbacks: bool = True
    # Display name for the run report; shared with the API and UI.
    app_name: str = Field(default="Qanun", validation_alias="APP_NAME")

    @field_validator("qdrant_path", mode="before")
    @classmethod
    def _blank_path_is_none(cls, value: object) -> object:
        return None if value == "" else value
