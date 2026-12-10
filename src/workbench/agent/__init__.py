"""The agents: one entry point, ``solve``, shared by the runner and the UI (PRD §5)."""

from workbench.agent.deps import AgentDeps, configure
from workbench.agent.router import solve, task_language
from workbench.agent.wiring import configure_default

__all__ = ["AgentDeps", "configure", "configure_default", "solve", "task_language"]
