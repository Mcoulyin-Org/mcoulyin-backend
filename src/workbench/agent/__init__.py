"""The agents: one entry point, ``solve``, shared by the runner and the UI (PRD §5)."""

from workbench.agent.router import solve, task_language

__all__ = ["solve", "task_language"]
