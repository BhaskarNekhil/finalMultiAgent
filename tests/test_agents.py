"""
Tests for dual_agent/agents.py

Covers:
  - DualAgentPipeline action history and reward tracking
  - _parse_json_response helper: markdown fences, preamble, malformed input
  - _fallback_intel: unscanned contacts routed to scan_targets correctly
  - Pipeline reset clears state
  - update_reward appends reward annotation to last action
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from dual_agent.agents import (
    DualAgentPipeline,
    _parse_json_response,
    _fallback_intel,
)


# ─── _parse_json_response ─────────────────────────────────────────────────────

class TestParseJsonResponse:
    FALLBACK = {"action_type": "scan_airspace", "target_id": None}

    def test_plain_json(self):
        text = '{"action_type": "launch_abm", "target_id": "T001"}'
        result = _parse_json_response(text, self.FALLBACK)
        assert result["action_type"] == "launch_abm"
        assert result["target_id"] == "T001"

    def test_markdown_json_fence(self):
        text = '```json\n{"action_type": "hold_fire", "target_id": "T002"}\n```'
        result = _parse_json_response(text, self.FALLBACK)
        assert result["action_type"] == "hold_fire"

    def test_plain_code_fence(self):
        text = '```\n{"action_type": "engage_machine_gun"}\n```'
        result = _parse_json_response(text, self.FALLBACK)
        assert result["action_type"] == "engage_machine_gun"

    def test_json_with_preamble_text(self):
        text = 'Based on the intel brief, I recommend:\n{"action_type": "scan_airspace", "target_id": "T003"}'
        result = _parse_json_response(text, self.FALLBACK)
        assert result["action_type"] == "scan_airspace"

    def test_invalid_json_returns_fallback(self):
        result = _parse_json_response("this is not json", self.FALLBACK)
        assert result == self.FALLBACK

    def test_empty_string_returns_fallback(self):
        result = _parse_json_response("", self.FALLBACK)
        assert result == self.FALLBACK

    def test_nested_json_returns_first_block(self):
        # Should find the first {...} block
        text = 'Outer text {"action_type": "hold_fire"} trailing text'
        result = _parse_json_response(text, self.FALLBACK)
        assert result["action_type"] == "hold_fire"


# ─── _fallback_intel ──────────────────────────────────────────────────────────

class TestFallbackIntel:
    def _obs(self, contacts):
        return {"radar_contacts": contacts}

    def test_unscanned_contacts_go_to_scan_targets(self):
        obs = self._obs([
            {"target_id": "T001", "scanned": False},
            {"target_id": "T002", "scanned": False},
        ])
        intel = _fallback_intel(obs)
        assert "T001" in intel["scan_targets"]
        assert "T002" in intel["scan_targets"]
        assert intel["missile_targets"] == []
        assert intel["jet_targets"] == []

    def test_empty_contacts_returns_empty_lists(self):
        intel = _fallback_intel({"radar_contacts": []})
        assert intel["scan_targets"] == []
        assert intel["classified_contacts"] == []

    def test_fallback_has_all_required_keys(self):
        intel = _fallback_intel({"radar_contacts": []})
        for key in ["intel_summary", "classified_contacts", "scan_targets",
                    "missile_targets", "jet_targets", "friendly_targets", "spoofer_suspects"]:
            assert key in intel

    def test_no_contacts_key_returns_empty(self):
        intel = _fallback_intel({})
        assert intel["scan_targets"] == []


# ─── DualAgentPipeline ────────────────────────────────────────────────────────

def _make_mock_pipeline(scanner_output: dict, commander_output: dict):
    """Return a DualAgentPipeline with both models mocked out."""
    pipeline = DualAgentPipeline.__new__(DualAgentPipeline)
    pipeline._action_history = []
    pipeline._last_reward = 0.0
    pipeline._last_intel = {}

    mock_scanner = MagicMock()
    mock_scanner.analyse.return_value = scanner_output

    mock_commander = MagicMock()
    mock_commander.decide.return_value = commander_output

    pipeline.scanner = mock_scanner
    pipeline.commander = mock_commander
    return pipeline


SAMPLE_OBS = {
    "task_id": "task_easy",
    "difficulty": "easy",
    "task_description": "Test task",
    "radar_contacts": [{"target_id": "T001", "scanned": False}],
    "threats_in_scope": ["T001"],
    "engaged_targets": [],
    "held_targets": [],
    "steps_taken": 1,
    "max_steps": 15,
    "feedback": "",
}

SAMPLE_INTEL = {
    "intel_summary": "One unscanned contact",
    "classified_contacts": [],
    "scan_targets": ["T001"],
    "missile_targets": [],
    "jet_targets": [],
    "friendly_targets": [],
    "spoofer_suspects": [],
}

SAMPLE_ACTION = {"action_type": "scan_airspace", "target_id": "T001"}


class TestDualAgentPipeline:
    def test_act_returns_action_dict(self):
        pipeline = _make_mock_pipeline(SAMPLE_INTEL, SAMPLE_ACTION)
        action = pipeline.act(SAMPLE_OBS)
        assert "action_type" in action
        assert action["action_type"] == "scan_airspace"

    def test_act_stores_last_intel(self):
        pipeline = _make_mock_pipeline(SAMPLE_INTEL, SAMPLE_ACTION)
        pipeline.act(SAMPLE_OBS)
        assert pipeline.last_intel == SAMPLE_INTEL

    def test_act_appends_to_action_history(self):
        pipeline = _make_mock_pipeline(SAMPLE_INTEL, SAMPLE_ACTION)
        assert len(pipeline._action_history) == 0
        pipeline.act(SAMPLE_OBS)
        assert len(pipeline._action_history) == 1
        assert "scan_airspace" in pipeline._action_history[0]

    def test_action_history_includes_target(self):
        pipeline = _make_mock_pipeline(SAMPLE_INTEL, SAMPLE_ACTION)
        pipeline.act(SAMPLE_OBS)
        assert "T001" in pipeline._action_history[0]

    def test_update_reward_annotates_last_action(self):
        pipeline = _make_mock_pipeline(SAMPLE_INTEL, SAMPLE_ACTION)
        pipeline.act(SAMPLE_OBS)
        pipeline.update_reward(0.75)
        assert "r=+0.750" in pipeline._action_history[-1]
        assert pipeline._last_reward == 0.75

    def test_update_reward_negative(self):
        pipeline = _make_mock_pipeline(SAMPLE_INTEL, SAMPLE_ACTION)
        pipeline.act(SAMPLE_OBS)
        pipeline.update_reward(-0.5)
        assert "r=-0.500" in pipeline._action_history[-1]

    def test_reset_clears_state(self):
        pipeline = _make_mock_pipeline(SAMPLE_INTEL, SAMPLE_ACTION)
        pipeline.act(SAMPLE_OBS)
        pipeline.update_reward(0.5)
        pipeline.reset()
        assert pipeline._action_history == []
        assert pipeline._last_reward == 0.0
        assert pipeline._last_intel == {}

    def test_multiple_steps_accumulate_history(self):
        pipeline = _make_mock_pipeline(SAMPLE_INTEL, SAMPLE_ACTION)
        obs1 = {**SAMPLE_OBS, "steps_taken": 1}
        obs2 = {**SAMPLE_OBS, "steps_taken": 2}
        pipeline.act(obs1)
        pipeline.update_reward(0.3)
        pipeline.act(obs2)
        pipeline.update_reward(0.6)
        assert len(pipeline._action_history) == 2

    def test_action_without_target_no_colon(self):
        action_no_target = {"action_type": "submit_report", "target_id": None}
        pipeline = _make_mock_pipeline(SAMPLE_INTEL, action_no_target)
        pipeline.act(SAMPLE_OBS)
        # Should not have a colon in the history entry for targetless actions
        assert ":" not in pipeline._action_history[0] or "Step" in pipeline._action_history[0]
