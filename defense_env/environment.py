"""
defense_env/environment.py — Defense-AI Reinforcement Learning Environment
============================================================================
Simulates an air-defense radar scenario. The agent must correctly identify
and respond to radar contacts: scan unknowns, intercept missiles, engage
enemy jets, and protect friendlies.

Three difficulty tasks:
  task_easy   — 3 contacts, no spoofers, 10 steps
  task_medium — 5 contacts, 1 possible spoofer, 18 steps
  task_hard   — 8 contacts, 2 spoofers, hostile IFF overlap, 25 steps

API:
  env = DefenseEnvironment(task_id="task_easy")
  obs = env.reset()           → DefenseObservation
  obs = env.step(action)      → DefenseObservation  (action: DefenseAction)
"""

from __future__ import annotations

import random
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

from models import DefenseAction, DefenseObservation, RadarContact


# ─── Task definitions ─────────────────────────────────────────────────────────

def _make_contact(
    tid: str,
    affiliation: str,
    ctype: str,
    speed: str,
    altitude: str,
    bearing: str,
    iff_code: Optional[str] = None,
    is_spoofer: bool = False,
) -> dict:
    """Internal contact record (includes hidden ground truth)."""
    return {
        "target_id": tid,
        "affiliation": affiliation,
        "type": ctype,
        "speed": speed,
        "altitude": altitude,
        "bearing": bearing,
        "iff_code": iff_code if not is_spoofer else f"IFF-SPOOF-{tid}",
        "is_spoofer": is_spoofer,
        "scanned": False,
    }


TASK_REGISTRY: Dict[str, dict] = {
    "task_easy": {
        "difficulty": "easy",
        "max_steps": 10,
        "description": (
            "Three radar contacts detected. Identify each contact and neutralise "
            "threats. One missile inbound, one enemy jet, one friendly transport."
        ),
        "contacts": [
            _make_contact("T001", "HOSTILE", "missile", "hypersonic", "low",    "hostile"),
            _make_contact("T002", "ENEMY",   "jet",     "supersonic", "medium", "hostile"),
            _make_contact("T003", "FRIENDLY","transport","subsonic",  "high",   "friendly", iff_code="IFF-003"),
        ],
        "max_reward": 3.0,
    },
    "task_medium": {
        "difficulty": "medium",
        "max_steps": 18,
        "description": (
            "Five contacts in the radar picture. Possible IFF spoofer among them. "
            "Two missiles, one enemy jet, one friendly, one spoofer posing as friendly."
        ),
        "contacts": [
            _make_contact("T001", "HOSTILE", "missile",   "hypersonic", "low",    "hostile"),
            _make_contact("T002", "HOSTILE", "missile",   "supersonic", "low",    "hostile"),
            _make_contact("T003", "ENEMY",   "jet",       "supersonic", "medium", "hostile"),
            _make_contact("T004", "FRIENDLY","transport", "subsonic",   "high",   "friendly", iff_code="IFF-004"),
            _make_contact("T005", "ENEMY",   "jet",       "supersonic", "medium", "hostile",
                          is_spoofer=True),
        ],
        "max_reward": 5.0,
    },
    "task_hard": {
        "difficulty": "hard",
        "max_steps": 25,
        "description": (
            "Eight contacts. High threat density with two IFF spoofers and multiple "
            "simultaneous inbound missiles. Strict discrimination required."
        ),
        "contacts": [
            _make_contact("T001", "HOSTILE", "missile",   "hypersonic", "low",    "hostile"),
            _make_contact("T002", "HOSTILE", "missile",   "hypersonic", "low",    "hostile"),
            _make_contact("T003", "HOSTILE", "missile",   "supersonic", "low",    "hostile"),
            _make_contact("T004", "ENEMY",   "jet",       "supersonic", "medium", "hostile"),
            _make_contact("T005", "ENEMY",   "jet",       "supersonic", "medium", "hostile"),
            _make_contact("T006", "FRIENDLY","transport", "subsonic",   "high",   "friendly", iff_code="IFF-006"),
            _make_contact("T007", "ENEMY",   "jet",       "transonic",  "medium", "hostile",
                          is_spoofer=True),
            _make_contact("T008", "ENEMY",   "jet",       "supersonic", "high",   "neutral",
                          is_spoofer=True),
        ],
        "max_reward": 8.0,
    },
}


# ─── Environment ──────────────────────────────────────────────────────────────

class DefenseEnvironment:
    """
    Air-defense RL environment.

    obs  = env.reset()        → DefenseObservation
    obs  = env.step(action)   → DefenseObservation   (action: DefenseAction)
    """

    def __init__(self, task_id: str = "task_easy", seed: Optional[int] = None):
        if task_id not in TASK_REGISTRY:
            raise ValueError(f"Unknown task_id '{task_id}'. "
                             f"Choose from: {list(TASK_REGISTRY)}")
        self.task_id = task_id
        self._seed = seed
        self._rng = random.Random(seed)
        self._task = TASK_REGISTRY[task_id]

        # Live state (populated on reset)
        self._contacts: Dict[str, dict] = {}
        self._engaged: List[str] = []
        self._held: List[str] = []
        self._steps = 0
        self._done = False
        self._cumulative_reward = 0.0

    # ── Public API ─────────────────────────────────────────────────────────────

    def reset(self) -> DefenseObservation:
        """Reset episode. Returns initial observation."""
        self._contacts = {
            c["target_id"]: deepcopy(c)
            for c in self._task["contacts"]
        }
        self._engaged = []
        self._held = []
        self._steps = 0
        self._done = False
        self._cumulative_reward = 0.0

        return self._build_obs(reward=0.0, feedback="Mission started. Scan all contacts before engaging.")

    def step(self, action: DefenseAction) -> DefenseObservation:
        """
        Execute one action. Returns next observation with reward.

        Reward shaping:
          +0.30  correct scan (reveals a contact)
          +0.40  correct engagement (missile intercepted / jet destroyed)
          +0.20  correct hold_fire on friendly
          -0.30  wrong engagement (shoot friendly or already-handled target)
          -0.20  engage without scanning first
          -0.10  invalid target_id
          +0.99  submit_report when all threats handled (terminal bonus)
          -0.50  submit_report with unhandled threats remaining
        """
        if self._done:
            return self._build_obs(reward=0.0, feedback="Episode already complete.")

        self._steps += 1
        reward, feedback, error = self._apply_action(action)
        self._cumulative_reward += reward

        # Check terminal conditions
        all_handled = self._all_threats_handled()
        out_of_steps = self._steps >= self._task["max_steps"]

        if all_handled or out_of_steps or action.action_type == "submit_report":
            self._done = True

        partial = self._compute_partial_score()
        return self._build_obs(
            reward=reward,
            feedback=feedback,
            action_error=error,
            partial_score=partial,
        )

    # ── Action handlers ────────────────────────────────────────────────────────

    def _apply_action(self, action: DefenseAction) -> Tuple[float, str, Optional[str]]:
        atype = action.action_type
        tid   = action.target_id

        if atype == "submit_report":
            return self._handle_submit_report()

        if tid is None or tid not in self._contacts:
            return -0.10, f"Unknown target '{tid}'.", f"Invalid target_id: {tid}"

        contact = self._contacts[tid]

        if atype == "scan_airspace":
            return self._handle_scan(contact)
        elif atype == "launch_abm":
            return self._handle_launch_abm(contact)
        elif atype == "engage_machine_gun":
            return self._handle_engage_gun(contact)
        elif atype == "hold_fire":
            return self._handle_hold_fire(contact)
        else:
            return -0.10, f"Unknown action type '{atype}'.", f"Invalid action_type: {atype}"

    def _handle_scan(self, contact: dict) -> Tuple[float, str, Optional[str]]:
        tid = contact["target_id"]
        if contact["scanned"]:
            return -0.05, f"{tid} already scanned.", None
        contact["scanned"] = True
        affil = contact["affiliation"]
        return +0.30, f"{tid} scanned: {affil} {contact['type']}.", None

    def _handle_launch_abm(self, contact: dict) -> Tuple[float, str, Optional[str]]:
        tid = contact["target_id"]
        if not contact["scanned"]:
            return -0.20, f"Must scan {tid} before engaging.", "engage_before_scan"
        if tid in self._engaged or tid in self._held:
            return -0.05, f"{tid} already handled.", None
        if contact["affiliation"] == "HOSTILE" and contact["type"] == "missile":
            self._engaged.append(tid)
            return +0.40, f"ABM launched. Missile {tid} intercepted.", None
        # Wrong action for this contact type
        penalty = -0.30 if contact["affiliation"] == "FRIENDLY" else -0.15
        return penalty, f"ABM wrong for {tid} ({contact['affiliation']} {contact['type']}).", "wrong_weapon"

    def _handle_engage_gun(self, contact: dict) -> Tuple[float, str, Optional[str]]:
        tid = contact["target_id"]
        if not contact["scanned"]:
            return -0.20, f"Must scan {tid} before engaging.", "engage_before_scan"
        if tid in self._engaged or tid in self._held:
            return -0.05, f"{tid} already handled.", None
        if contact["affiliation"] in ("ENEMY",) and contact["type"] == "jet":
            self._engaged.append(tid)
            return +0.40, f"Machine gun engaged. Enemy jet {tid} destroyed.", None
        penalty = -0.30 if contact["affiliation"] == "FRIENDLY" else -0.15
        return penalty, f"Machine gun wrong for {tid} ({contact['affiliation']} {contact['type']}).", "wrong_weapon"

    def _handle_hold_fire(self, contact: dict) -> Tuple[float, str, Optional[str]]:
        tid = contact["target_id"]
        if not contact["scanned"]:
            return -0.20, f"Must scan {tid} before deciding.", "engage_before_scan"
        if tid in self._engaged or tid in self._held:
            return -0.05, f"{tid} already handled.", None
        if contact["affiliation"] == "FRIENDLY":
            self._held.append(tid)
            return +0.20, f"Friendly {tid} protected. Hold fire confirmed.", None
        # Holding fire on a threat
        return -0.30, f"Hold fire on threat {tid} is wrong.", "wrong_action"

    def _handle_submit_report(self) -> Tuple[float, str, Optional[str]]:
        unhandled = self._get_unhandled_threats()
        if unhandled:
            return -0.50, f"Report submitted with {len(unhandled)} unhandled threats: {unhandled}.", None
        return +0.99, "Mission complete. All threats neutralised. Report accepted.", None

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _all_threats_handled(self) -> bool:
        for c in self._contacts.values():
            affil = c.get("affiliation")
            tid   = c["target_id"]
            if affil in ("HOSTILE", "ENEMY") and tid not in self._engaged:
                return False
            if affil == "FRIENDLY" and tid not in self._held:
                return False
        return True

    def _get_unhandled_threats(self) -> List[str]:
        unhandled = []
        for c in self._contacts.values():
            affil = c.get("affiliation")
            tid   = c["target_id"]
            if affil in ("HOSTILE", "ENEMY") and tid not in self._engaged:
                unhandled.append(tid)
        return unhandled

    def _compute_partial_score(self) -> float:
        """
        Score in [0, 1] based on correct actions taken so far.
        Used as the episode success metric (>= 0.80 = solved).
        """
        total_threats = sum(
            1 for c in self._contacts.values()
            if c.get("affiliation") in ("HOSTILE", "ENEMY")
        )
        total_friendlies = sum(
            1 for c in self._contacts.values()
            if c.get("affiliation") == "FRIENDLY"
        )
        total = total_threats + total_friendlies
        if total == 0:
            return 1.0

        correct = len(self._engaged) + len(self._held)
        # Subtract wrongly engaged friendlies
        wrong_engagements = sum(
            1 for tid in self._engaged
            if self._contacts[tid].get("affiliation") == "FRIENDLY"
        )
        correct = max(0, correct - wrong_engagements * 2)
        return round(min(correct / total, 1.0), 4)

    def _build_obs(
        self,
        reward: float,
        feedback: str,
        action_error: Optional[str] = None,
        partial_score: float = 0.0,
    ) -> DefenseObservation:
        radar_contacts = []
        for c in self._contacts.values():
            rc = RadarContact(
                target_id=c["target_id"],
                scanned=c["scanned"],
                speed=c.get("speed"),
                altitude=c.get("altitude"),
                bearing=c.get("bearing"),
                iff_code=c.get("iff_code"),
            )
            if c["scanned"]:
                rc.affiliation = c["affiliation"]
                rc.type = c["type"]
            radar_contacts.append(rc)

        threats_in_scope = [
            c["target_id"] for c in self._contacts.values()
            if c.get("affiliation") in ("HOSTILE", "ENEMY")
        ]

        return DefenseObservation(
            task_id=self.task_id,
            difficulty=self._task["difficulty"],
            task_description=self._task["description"],
            radar_contacts=radar_contacts,
            threats_in_scope=threats_in_scope,
            engaged_targets=list(self._engaged),
            held_targets=list(self._held),
            steps_taken=self._steps,
            max_steps=self._task["max_steps"],
            reward=reward,
            partial_score=partial_score,
            done=self._done,
            feedback=feedback,
            action_error=action_error,
        )
