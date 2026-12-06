# -*- coding: utf-8 -*-
"""通用 Agent 引擎（ToolRegistry + ConversationMemory + Grounding 核验 + 手写原生 Function Calling 多步规划循环）。"""
from .grounding import GroundingReport, extract_salient_numbers, verify_answer_grounding
from .loop import AgentEngine, AgentResult, ToolStep
from .memory import ConversationMemory, MemoryContext
from .tools import ToolRegistry, ToolSpec, build_core_tools

__all__ = [
    "AgentEngine",
    "AgentResult",
    "ConversationMemory",
    "GroundingReport",
    "MemoryContext",
    "ToolRegistry",
    "ToolSpec",
    "ToolStep",
    "build_core_tools",
    "extract_salient_numbers",
    "verify_answer_grounding",
]
