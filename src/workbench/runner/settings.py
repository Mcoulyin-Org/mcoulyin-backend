"""Runner configuration via environment variables (PRD FR-8)."""

from pydantic import Field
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
    # Display name for the run report; shared with the API and UI.
    app_name: str = Field(default="Legal Workbench", validation_alias="APP_NAME")
