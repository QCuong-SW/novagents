"""Đội hình Multi-Agent của NOVA v2: ManagerAgent (Cha) + 4 Specialist SubAgents (Con)."""

from agents.manager import MultiAgentSystem, SpecialistSpec, create_multi_agent_system
from agents.specialists import (
    create_coder_agent,
    create_qa_agent,
    create_research_agent,
    create_utility_agent,
)

__all__ = [
    "MultiAgentSystem",
    "SpecialistSpec",
    "create_coder_agent",
    "create_multi_agent_system",
    "create_qa_agent",
    "create_research_agent",
    "create_utility_agent",
]
