"""The agents: one entry point, ``solve``, shared by the runner and the UI (PRD §5)."""

from workbench.agent.deps import AgentDeps, configure
from workbench.agent.router import solve, task_language

__all__ = ["AgentDeps", "configure", "solve", "task_language"]
