"""
Dual-Agent Defense AI — Qwen Scanner + Qwen Commander trained with TRL GRPO.
"""
from dual_agent.agents import DualAgentPipeline, ScannerAgent, CommanderAgent
from dual_agent.prompts import build_scanner_prompt, build_commander_prompt

__all__ = [
    "DualAgentPipeline",
    "ScannerAgent",
    "CommanderAgent",
    "build_scanner_prompt",
    "build_commander_prompt",
]
