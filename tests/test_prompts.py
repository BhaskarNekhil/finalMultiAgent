"""
Tests for dual_agent/prompts.py

Covers:
  - build_scanner_prompt: message structure, required obs fields in user content
  - build_commander_prompt: message structure, intel brief embedded, history trimming
  - System prompt content: correct role descriptions and JSON schemas present
"""

import json

import pytest

from dual_agent.prompts import (
    build_scanner_prompt,
    build_commander_prompt,
    SCANNER_SYSTEM_PROMPT,
    COMMANDER_SYSTEM_PROMPT,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

BASE_OBS = {
    "task_id": "task_medium",
    "difficulty": "medium",
    "task_description": "Identify and engage hostile contacts.",
    "radar_contacts": [
        {"target_id": "T001", "scanned": False, "speed": "supersonic"},
        {"target_id": "T002", "scanned": True, "affiliation": "FRIENDLY"},
    ],
    "threats_in_scope": ["T001"],
    "engaged_targets": [],
    "held_targets": [],
    "steps_taken": 2,
    "max_steps": 18,
    "feedback": "Scan required.",
}

SAMPLE_INTEL = {
    "intel_summary": "One unscanned, one friendly",
    "classified_contacts": [],
    "scan_targets": ["T001"],
    "missile_targets": [],
    "jet_targets": [],
    "friendly_targets": ["T002"],
    "spoofer_suspects": [],
}


# ─── build_scanner_prompt ─────────────────────────────────────────────────────

class TestBuildScannerPrompt:
    def test_returns_two_messages(self):
        messages = build_scanner_prompt(BASE_OBS)
        assert len(messages) == 2

    def test_first_message_is_system(self):
        messages = build_scanner_prompt(BASE_OBS)
        assert messages[0]["role"] == "system"

    def test_second_message_is_user(self):
        messages = build_scanner_prompt(BASE_OBS)
        assert messages[1]["role"] == "user"

    def test_system_prompt_matches_constant(self):
        messages = build_scanner_prompt(BASE_OBS)
        assert messages[0]["content"] == SCANNER_SYSTEM_PROMPT

    def test_user_content_contains_task_id(self):
        messages = build_scanner_prompt(BASE_OBS)
        assert "task_medium" in messages[1]["content"]

    def test_user_content_contains_radar_contacts(self):
        messages = build_scanner_prompt(BASE_OBS)
        # contacts are JSON-serialised in the template
        assert "T001" in messages[1]["content"]
        assert "T002" in messages[1]["content"]

    def test_user_content_contains_step_info(self):
        messages = build_scanner_prompt(BASE_OBS)
        content = messages[1]["content"]
        assert "2" in content   # steps_taken
        assert "18" in content  # max_steps

    def test_user_content_contains_feedback(self):
        messages = build_scanner_prompt(BASE_OBS)
        assert "Scan required." in messages[1]["content"]

    def test_handles_missing_optional_fields(self):
        minimal_obs = {"task_id": "task_easy", "difficulty": "easy"}
        messages = build_scanner_prompt(minimal_obs)
        assert len(messages) == 2  # Should not raise

    def test_threats_in_scope_serialised(self):
        messages = build_scanner_prompt(BASE_OBS)
        assert "T001" in messages[1]["content"]


# ─── build_commander_prompt ───────────────────────────────────────────────────

class TestBuildCommanderPrompt:
    def test_returns_two_messages(self):
        messages = build_commander_prompt(SAMPLE_INTEL, BASE_OBS, [], 0.0)
        assert len(messages) == 2

    def test_first_message_is_system(self):
        messages = build_commander_prompt(SAMPLE_INTEL, BASE_OBS, [], 0.0)
        assert messages[0]["role"] == "system"

    def test_second_message_is_user(self):
        messages = build_commander_prompt(SAMPLE_INTEL, BASE_OBS, [], 0.0)
        assert messages[1]["role"] == "user"

    def test_system_prompt_matches_constant(self):
        messages = build_commander_prompt(SAMPLE_INTEL, BASE_OBS, [], 0.0)
        assert messages[0]["content"] == COMMANDER_SYSTEM_PROMPT

    def test_intel_brief_embedded_in_user(self):
        messages = build_commander_prompt(SAMPLE_INTEL, BASE_OBS, [], 0.0)
        content = messages[1]["content"]
        assert "One unscanned, one friendly" in content

    def test_last_reward_formatted(self):
        messages = build_commander_prompt(SAMPLE_INTEL, BASE_OBS, [], -0.5)
        assert "-0.500" in messages[1]["content"]

    def test_action_history_last_six_only(self):
        """Prompt should include only the last 6 history entries."""
        history = [f"Step {i}: scan_airspace:T00{i} → r=+0.100" for i in range(10)]
        messages = build_commander_prompt(SAMPLE_INTEL, BASE_OBS, history, 0.0)
        content = messages[1]["content"]
        # Entry 3 (index 3) is beyond the last-6 window — should be absent
        assert "Step 3:" not in content
        # Entry 9 (last) should be present
        assert "Step 9:" in content

    def test_empty_history_shows_none(self):
        messages = build_commander_prompt(SAMPLE_INTEL, BASE_OBS, [], 0.0)
        assert "None" in messages[1]["content"]

    def test_engaged_targets_in_user(self):
        obs_with_engaged = {**BASE_OBS, "engaged_targets": ["T001"]}
        messages = build_commander_prompt(SAMPLE_INTEL, obs_with_engaged, [], 0.0)
        assert "T001" in messages[1]["content"]


# ─── System prompt content checks ────────────────────────────────────────────

class TestSystemPrompts:
    def test_scanner_prompt_has_classification_labels(self):
        for label in ["ENEMY_JET", "MISSILE", "FRIENDLY", "UNKNOWN"]:
            assert label in SCANNER_SYSTEM_PROMPT

    def test_scanner_prompt_has_threat_priorities(self):
        for priority in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
            assert priority in SCANNER_SYSTEM_PROMPT

    def test_scanner_prompt_has_json_schema(self):
        assert "intel_summary" in SCANNER_SYSTEM_PROMPT
        assert "classified_contacts" in SCANNER_SYSTEM_PROMPT
        assert "spoofer_suspects" in SCANNER_SYSTEM_PROMPT

    def test_commander_prompt_has_all_action_types(self):
        for action in ["scan_airspace", "engage_machine_gun", "launch_abm",
                       "hold_fire", "submit_report"]:
            assert action in COMMANDER_SYSTEM_PROMPT

    def test_commander_prompt_has_decision_rules(self):
        assert "UNKNOWN" in COMMANDER_SYSTEM_PROMPT
        assert "scan_airspace" in COMMANDER_SYSTEM_PROMPT

    def test_commander_prompt_has_report_keywords(self):
        # Keywords that the report quality scorer checks for
        for kw in ["iff", "scan", "radar", "missile"]:
            assert kw in COMMANDER_SYSTEM_PROMPT.lower()
