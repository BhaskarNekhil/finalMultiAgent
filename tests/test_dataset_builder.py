"""
Tests for dual_agent/dataset_builder.py

Covers:
  - build_scanner_dataset: correct prompt/completion/reward structure
  - build_commander_dataset: filters low-reward steps (bug fix verification)
  - _rule_based_intel: correct routing of contacts to target lists
  - Dataset field presence and types
"""

import json
import pytest

from dual_agent.dataset_builder import (
    build_scanner_dataset,
    build_commander_dataset,
    _rule_based_intel,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

def _make_step(reward=0.5, affiliation="HOSTILE", ctype="missile",
               scanned=True, task_id="task_easy", step=1):
    obs = {
        "task_id": task_id,
        "difficulty": "easy",
        "task_description": "Test",
        "radar_contacts": [
            {
                "target_id": "T001",
                "scanned": scanned,
                "affiliation": affiliation,
                "type": ctype,
                "iff_code": None,
                "speed": "hypersonic",
            }
        ],
        "threats_in_scope": ["T001"],
        "engaged_targets": [],
        "held_targets": [],
        "steps_taken": step,
        "max_steps": 15,
        "feedback": "",
    }
    intel = {
        "intel_summary": "Test intel",
        "classified_contacts": [],
        "scan_targets": [],
        "missile_targets": ["T001"] if affiliation == "HOSTILE" else [],
        "jet_targets": ["T001"] if affiliation == "ENEMY" else [],
        "friendly_targets": ["T001"] if affiliation == "FRIENDLY" else [],
        "spoofer_suspects": [],
    }
    from dual_agent.prompts import build_scanner_prompt, build_commander_prompt
    return {
        "step": step,
        "task_id": task_id,
        "obs": obs,
        "scanner_messages": build_scanner_prompt(obs),
        "commander_messages": build_commander_prompt(intel, obs, [], 0.0),
        "intel_brief": intel,
        "action": {"action_type": "launch_abm", "target_id": "T001",
                   "decisions_summary": None, "engagements": None},
        "reward": reward,
        "done": False,
        "partial_score": 0.5,
    }


# ─── build_scanner_dataset ────────────────────────────────────────────────────

class TestBuildScannerDataset:
    def test_one_step_produces_one_sample(self):
        steps = [_make_step()]
        samples = build_scanner_dataset(steps)
        assert len(samples) == 1

    def test_sample_has_required_keys(self):
        samples = build_scanner_dataset([_make_step()])
        s = samples[0]
        assert "prompt" in s
        assert "completion" in s
        assert "reward" in s
        assert "task_id" in s
        assert "step" in s

    def test_completion_is_valid_json_string(self):
        samples = build_scanner_dataset([_make_step()])
        completion = samples[0]["completion"]
        parsed = json.loads(completion)
        assert isinstance(parsed, dict)

    def test_completion_contains_intel_brief(self):
        samples = build_scanner_dataset([_make_step()])
        parsed = json.loads(samples[0]["completion"])
        assert "intel_summary" in parsed

    def test_reward_matches_step_reward(self):
        samples = build_scanner_dataset([_make_step(reward=0.75)])
        assert samples[0]["reward"] == 0.75

    def test_prompt_is_list_of_messages(self):
        samples = build_scanner_dataset([_make_step()])
        prompt = samples[0]["prompt"]
        assert isinstance(prompt, list)
        assert all("role" in m for m in prompt)

    def test_multiple_steps_all_included(self):
        steps = [_make_step(step=i) for i in range(1, 6)]
        samples = build_scanner_dataset(steps)
        assert len(samples) == 5


# ─── build_commander_dataset ─────────────────────────────────────────────────

class TestBuildCommanderDataset:
    def test_positive_reward_steps_included(self):
        steps = [_make_step(reward=0.5), _make_step(reward=0.3)]
        samples = build_commander_dataset(steps)
        assert len(samples) == 2

    def test_zero_reward_steps_excluded(self):
        """Bug fix: low/zero reward steps should not be in commander training data."""
        steps = [
            _make_step(reward=0.5),
            _make_step(reward=0.0),   # should be filtered
            _make_step(reward=-0.3),  # should be filtered
            _make_step(reward=0.8),
        ]
        samples = build_commander_dataset(steps)
        assert len(samples) == 2
        for s in samples:
            assert s["reward"] > 0.0

    def test_sample_has_required_keys(self):
        samples = build_commander_dataset([_make_step(reward=0.5)])
        s = samples[0]
        assert "prompt" in s
        assert "completion" in s
        assert "reward" in s

    def test_completion_is_valid_json_string(self):
        samples = build_commander_dataset([_make_step(reward=0.5)])
        parsed = json.loads(samples[0]["completion"])
        assert "action_type" in parsed

    def test_completion_excludes_none_values(self):
        """None fields (decisions_summary, engagements) should be stripped."""
        samples = build_commander_dataset([_make_step(reward=0.5)])
        parsed = json.loads(samples[0]["completion"])
        assert "decisions_summary" not in parsed or parsed.get("decisions_summary") is not None
        # No None values should remain
        for v in parsed.values():
            assert v is not None

    def test_all_negative_reward_returns_empty(self):
        steps = [_make_step(reward=-1.0), _make_step(reward=-0.5)]
        samples = build_commander_dataset(steps)
        assert len(samples) == 0


# ─── _rule_based_intel ────────────────────────────────────────────────────────

class TestRuleBasedIntel:
    def _obs(self, contacts):
        return {"radar_contacts": contacts}

    def _contact(self, tid, scanned, affiliation=None, ctype=None, iff=None, speed="subsonic"):
        return {
            "target_id": tid,
            "scanned": scanned,
            "affiliation": affiliation,
            "type": ctype,
            "iff_code": iff,
            "speed": speed,
        }

    def test_unscanned_contact_goes_to_scan_targets(self):
        obs = self._obs([self._contact("T001", scanned=False)])
        intel = _rule_based_intel(obs, None)
        assert "T001" in intel["scan_targets"]
        assert "T001" not in intel["missile_targets"]

    def test_hostile_missile_goes_to_missile_targets(self):
        obs = self._obs([self._contact("T001", scanned=True, affiliation="HOSTILE", ctype="missile")])
        intel = _rule_based_intel(obs, None)
        assert "T001" in intel["missile_targets"]
        assert "T001" not in intel["jet_targets"]

    def test_enemy_jet_goes_to_jet_targets(self):
        obs = self._obs([self._contact("T001", scanned=True, affiliation="ENEMY", ctype="jet")])
        intel = _rule_based_intel(obs, None)
        assert "T001" in intel["jet_targets"]

    def test_friendly_goes_to_friendly_targets(self):
        obs = self._obs([self._contact("T001", scanned=True, affiliation="FRIENDLY", iff="IFF-001")])
        intel = _rule_based_intel(obs, None)
        assert "T001" in intel["friendly_targets"]

    def test_intel_summary_mentions_counts(self):
        obs = self._obs([
            self._contact("T001", scanned=True, affiliation="HOSTILE", ctype="missile"),
            self._contact("T002", scanned=True, affiliation="FRIENDLY"),
        ])
        intel = _rule_based_intel(obs, None)
        summary = intel["intel_summary"]
        assert "missile" in summary.lower() or "1" in summary

    def test_has_all_required_keys(self):
        intel = _rule_based_intel(self._obs([]), None)
        for key in ["intel_summary", "classified_contacts", "scan_targets",
                    "missile_targets", "jet_targets", "friendly_targets", "spoofer_suspects"]:
            assert key in intel

    def test_classified_contacts_length_matches_contacts(self):
        contacts = [
            self._contact("T001", scanned=True, affiliation="HOSTILE", ctype="missile"),
            self._contact("T002", scanned=True, affiliation="FRIENDLY"),
            self._contact("T003", scanned=False),
        ]
        intel = _rule_based_intel(self._obs(contacts), None)
        assert len(intel["classified_contacts"]) == 3

    def test_missile_classified_as_missile(self):
        obs = self._obs([self._contact("T001", scanned=True, affiliation="HOSTILE", ctype="missile")])
        intel = _rule_based_intel(obs, None)
        c = intel["classified_contacts"][0]
        assert c["classification"] == "MISSILE"
        assert c["threat_priority"] == "CRITICAL"
        assert c["recommended_action"] == "launch_abm"

    def test_friendly_classified_correctly(self):
        obs = self._obs([self._contact("T001", scanned=True, affiliation="FRIENDLY", iff="IFF-X")])
        intel = _rule_based_intel(obs, None)
        c = intel["classified_contacts"][0]
        assert c["classification"] == "FRIENDLY"
        assert c["threat_priority"] == "NONE"
        assert c["recommended_action"] == "hold_fire"
