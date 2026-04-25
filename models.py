"""
models.py — Shared Pydantic models for Defense-AI

Used by:
  - defense_env/environment.py  (env produces these)
  - dual_agent/train_online.py  (imports DefenseAction, DefenseObservation)
  - dual_agent/dataset_builder.py (imports DefenseObservation)
  - inference.py                (imports DefenseObservation)
  - agent.py                    (imports DefenseObservation, DefenseAction)
"""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


# ─── Radar contact ─────────────────────────────────────────────────────────────

class RadarContact(BaseModel):
    target_id: str
    scanned: bool = False

    # Revealed only after scan_airspace
    affiliation: Optional[Literal["HOSTILE", "ENEMY", "FRIENDLY", "UNKNOWN"]] = None
    type: Optional[Literal["missile", "jet", "transport", "unknown"]] = None

    # Always visible (raw sensor data)
    speed: Optional[Literal["subsonic", "transonic", "supersonic", "hypersonic"]] = None
    altitude: Optional[Literal["low", "medium", "high"]] = None
    bearing: Optional[Literal["hostile", "neutral", "friendly"]] = None
    iff_code: Optional[str] = None  # None = no IFF signal

    model_config = {"extra": "allow"}


# ─── Observation returned by env.reset() and env.step() ──────────────────────

class DefenseObservation(BaseModel):
    # Task metadata
    task_id: str = ""
    difficulty: Literal["easy", "medium", "hard"] = "easy"
    task_description: str = ""

    # Radar picture
    radar_contacts: List[RadarContact] = Field(default_factory=list)
    threats_in_scope: List[str] = Field(default_factory=list)

    # Progress tracking
    engaged_targets: List[str] = Field(default_factory=list)
    held_targets: List[str] = Field(default_factory=list)
    steps_taken: int = 0
    max_steps: int = 15

    # Step feedback
    reward: float = 0.0
    partial_score: float = 0.0
    done: bool = False
    feedback: str = ""
    action_error: Optional[str] = None

    model_config = {"extra": "allow"}


# ─── Action submitted by agent to env.step() ─────────────────────────────────

class DefenseAction(BaseModel):
    action_type: Literal[
        "scan_airspace",
        "engage_machine_gun",
        "launch_abm",
        "hold_fire",
        "submit_report",
    ]
    target_id: Optional[str] = None

    # Only used with submit_report
    engagements: Optional[List[dict]] = None
    decisions_summary: Optional[str] = None

    model_config = {"extra": "ignore"}
