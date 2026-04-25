"""
agent.py — Rule-based Defense Agent
=====================================
Deterministic baseline agent used for:
  1. Generating training data (dataset_builder.py)
  2. Fallback during inference when models fail (inference.py)

Decision logic (priority order):
  1. Scan any unscanned contact
  2. Launch ABM at confirmed missiles (CRITICAL)
  3. Engage machine gun on confirmed enemy jets (HIGH)
  4. Hold fire on confirmed friendlies
  5. Submit report when all contacts handled
"""

from __future__ import annotations

from typing import List, Optional

from models import DefenseAction, DefenseObservation


class DefenseAgent:
    """
    Rule-based air-defense agent.

    Usage:
        agent = DefenseAgent()
        obs = env.reset()
        action = agent.act(DefenseObservation(**obs))
        obs = env.step(action)
    """

    def __init__(self):
        self._engaged: List[str] = []
        self._held: List[str] = []

    def reset(self):
        self._engaged = []
        self._held = []

    def act(self, obs: DefenseObservation) -> DefenseAction:
        contacts = obs.radar_contacts
        engaged  = set(obs.engaged_targets)
        held     = set(obs.held_targets)
        handled  = engaged | held

        # Priority 1: scan any unscanned contact
        for c in contacts:
            if not c.scanned:
                return DefenseAction(action_type="scan_airspace", target_id=c.target_id)

        # Priority 2: intercept missiles
        for c in contacts:
            if (c.scanned
                    and c.affiliation == "HOSTILE"
                    and c.type == "missile"
                    and c.target_id not in handled):
                return DefenseAction(action_type="launch_abm", target_id=c.target_id)

        # Priority 3: engage enemy jets
        for c in contacts:
            if (c.scanned
                    and c.affiliation == "ENEMY"
                    and c.type == "jet"
                    and c.target_id not in handled):
                return DefenseAction(action_type="engage_machine_gun", target_id=c.target_id)

        # Priority 4: hold fire on friendlies
        for c in contacts:
            if (c.scanned
                    and c.affiliation == "FRIENDLY"
                    and c.target_id not in handled):
                return DefenseAction(action_type="hold_fire", target_id=c.target_id)

        # Priority 5: all contacts handled — submit report
        engagements = [
            {"target_id": tid, "action": "launch_abm" if self._is_missile(contacts, tid)
             else "engage_machine_gun"}
            for tid in engaged
        ] + [
            {"target_id": tid, "action": "hold_fire"}
            for tid in held
        ]

        summary = (
            "Radar scan completed IFF discrimination on all contacts. "
            "Engaged all hostile missiles via ABM intercept and enemy jets "
            "via machine gun. Friendly aircraft confirmed and held. "
            "All threats neutralised."
        )

        return DefenseAction(
            action_type="submit_report",
            engagements=engagements,
            decisions_summary=summary,
        )

    @staticmethod
    def _is_missile(contacts, target_id: str) -> bool:
        for c in contacts:
            if c.target_id == target_id:
                return c.type == "missile"
        return False
