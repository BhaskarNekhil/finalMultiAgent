"""
Tests for dual_agent/rewards.py

Covers:
  - scanner_reward_fn: JSON validity, field presence, classification accuracy,
    target list overlap, spoofer detection
  - commander_reward_fn_simple: action type match, target match, report quality
  - _score_commander_completion: env reward normalisation clip (bug fix check)
  - _report_quality_score: keyword coverage
"""

import json
import pytest

from dual_agent.rewards import (
    scanner_reward_fn,
    commander_reward_fn_simple,
    _score_commander_completion,
    _score_scanner_completion,
    _report_quality_score,
    _try_parse_json,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

VALID_INTEL = {
    "intel_summary": "2 missiles CRITICAL, 1 friendly",
    "classified_contacts": [
        {
            "target_id": "T001",
            "classification": "MISSILE",
            "threat_priority": "CRITICAL",
            "recommended_action": "launch_abm",
            "confidence": 1.0,
            "reasoning": "No IFF, supersonic.",
        },
        {
            "target_id": "T002",
            "classification": "FRIENDLY",
            "threat_priority": "NONE",
            "recommended_action": "hold_fire",
            "confidence": 1.0,
            "reasoning": "Valid IFF code.",
        },
    ],
    "scan_targets": [],
    "missile_targets": ["T001"],
    "jet_targets": [],
    "friendly_targets": ["T002"],
    "spoofer_suspects": [],
}

VALID_OBS = {
    "steps_taken": 3,
    "max_steps": 15,
    "radar_contacts": [],
    "engaged_targets": [],
    "held_targets": [],
    "threats_in_scope": ["T001"],
}


# ─── _try_parse_json ──────────────────────────────────────────────────────────

class TestTryParseJson:
    def test_plain_json(self):
        result = _try_parse_json('{"action_type": "hold_fire"}')
        assert result == {"action_type": "hold_fire"}

    def test_markdown_fenced(self):
        text = '```json\n{"action_type": "launch_abm"}\n```'
        result = _try_parse_json(text)
        assert result["action_type"] == "launch_abm"

    def test_json_with_preamble(self):
        text = 'Sure, here is my decision:\n{"action_type": "scan_airspace", "target_id": "T001"}'
        result = _try_parse_json(text)
        assert result["action_type"] == "scan_airspace"

    def test_invalid_returns_none(self):
        assert _try_parse_json("not json at all") is None

    def test_empty_string_returns_none(self):
        assert _try_parse_json("") is None


# ─── Scanner reward ───────────────────────────────────────────────────────────

class TestScannerReward:
    def test_perfect_match_scores_high(self):
        completion = json.dumps(VALID_INTEL)
        rewards = scanner_reward_fn([completion], [VALID_INTEL])
        assert rewards[0] >= 0.85

    def test_invalid_json_scores_zero(self):
        rewards = scanner_reward_fn(["not json"], [VALID_INTEL])
        assert rewards[0] == 0.0

    def test_missing_fields_loses_points(self):
        partial = {"intel_summary": "test", "classified_contacts": []}
        rewards = scanner_reward_fn([json.dumps(partial)], [VALID_INTEL])
        assert rewards[0] < 0.50

    def test_correct_classification_awards_points(self):
        # Only get classification right, miss targets
        completion = {
            **VALID_INTEL,
            "scan_targets": ["WRONG"],
            "missile_targets": ["WRONG"],
            "friendly_targets": ["WRONG"],
        }
        rewards = scanner_reward_fn([json.dumps(completion)], [VALID_INTEL])
        # Should still score for correct classified_contacts
        assert rewards[0] > 0.25

    def test_wrong_classification_loses_points(self):
        bad_intel = json.loads(json.dumps(VALID_INTEL))
        bad_intel["classified_contacts"][0]["classification"] = "FRIENDLY"  # wrong
        base_rewards = scanner_reward_fn([json.dumps(VALID_INTEL)], [VALID_INTEL])
        bad_rewards = scanner_reward_fn([json.dumps(bad_intel)], [VALID_INTEL])
        assert base_rewards[0] > bad_rewards[0]

    def test_spoofer_detection_bonus(self):
        ref_with_spoofer = {**VALID_INTEL, "spoofer_suspects": ["T003"]}
        pred_correct = json.dumps({**VALID_INTEL, "spoofer_suspects": ["T003"]})
        pred_missing = json.dumps({**VALID_INTEL, "spoofer_suspects": []})
        r_correct = scanner_reward_fn([pred_correct], [ref_with_spoofer])[0]
        r_missing = scanner_reward_fn([pred_missing], [ref_with_spoofer])[0]
        assert r_correct > r_missing

    def test_correct_no_spoofers_gets_bonus(self):
        # Both ref and pred have no spoofers — should get the 0.05 bonus
        completion = json.dumps(VALID_INTEL)
        rewards = scanner_reward_fn([completion], [VALID_INTEL])
        # 0.25 (json) + 0.10 (fields) + classification points + 0.05 (spoofer) >= 0.85
        assert rewards[0] >= 0.85

    def test_reward_capped_at_one(self):
        completion = json.dumps(VALID_INTEL)
        rewards = scanner_reward_fn([completion], [VALID_INTEL])
        assert rewards[0] <= 1.0

    def test_batch_length_matches(self):
        completions = [json.dumps(VALID_INTEL), "bad json", json.dumps(VALID_INTEL)]
        refs = [VALID_INTEL, VALID_INTEL, VALID_INTEL]
        rewards = scanner_reward_fn(completions, refs)
        assert len(rewards) == 3


# ─── Commander reward (simple / SFT phase) ────────────────────────────────────

class TestCommanderRewardSimple:
    def _ref(self, action_type, target_id=None):
        return {"action_type": action_type, "target_id": target_id}

    def test_exact_match_scores_high(self):
        completion = json.dumps({"action_type": "launch_abm", "target_id": "T001"})
        ref = self._ref("launch_abm", "T001")
        rewards = commander_reward_fn_simple([completion], [ref])
        assert rewards[0] >= 0.80

    def test_wrong_action_type_loses_points(self):
        completion = json.dumps({"action_type": "hold_fire", "target_id": "T001"})
        ref = self._ref("launch_abm", "T001")
        rewards = commander_reward_fn_simple([completion], [ref])
        assert rewards[0] < 0.50

    def test_wrong_target_loses_points(self):
        completion = json.dumps({"action_type": "launch_abm", "target_id": "T999"})
        ref = self._ref("launch_abm", "T001")
        rewards = commander_reward_fn_simple([completion], [ref])
        correct = commander_reward_fn_simple(
            [json.dumps({"action_type": "launch_abm", "target_id": "T001"})], [ref]
        )
        assert correct[0] > rewards[0]

    def test_invalid_json_scores_zero(self):
        rewards = commander_reward_fn_simple(["not json"], [self._ref("launch_abm")])
        assert rewards[0] == 0.0

    def test_submit_report_with_good_summary(self):
        completion = json.dumps({
            "action_type": "submit_report",
            "engagements": [{"target_id": "T001", "action": "launch_abm"}],
            "decisions_summary": (
                "Radar scan identified iff mismatch. Enemy missile intercepted via abm. "
                "Friendly aircraft protected with hold fire. Threat discrimination complete."
            ),
        })
        ref = {"action_type": "submit_report", "target_id": None}
        rewards = commander_reward_fn_simple([completion], [ref])
        assert rewards[0] >= 0.30


# ─── Commander reward (full / RL phase) ──────────────────────────────────────

class TestCommanderRewardFull:
    def test_env_reward_normalisation_clips_above_one(self):
        """Bug fix: env_reward > 0.99 must not push norm_env above 1.0."""
        completion = json.dumps({"action_type": "launch_abm", "target_id": "T001"})
        # Pass an env_reward well above the assumed max of 0.99
        score = _score_commander_completion(completion, env_reward=5.0,
                                           intel=VALID_INTEL, obs=VALID_OBS)
        assert score <= 1.0

    def test_env_reward_normalisation_clips_below_zero(self):
        """env_reward below -0.99 must not produce a negative normalised value."""
        completion = json.dumps({"action_type": "launch_abm", "target_id": "T001"})
        score = _score_commander_completion(completion, env_reward=-5.0,
                                           intel=VALID_INTEL, obs=VALID_OBS)
        assert score >= 0.0

    def test_coherent_action_scores_higher(self):
        """Action matching intel brief recommendations earns coherence bonus."""
        good = json.dumps({"action_type": "launch_abm", "target_id": "T001"})
        bad  = json.dumps({"action_type": "hold_fire",  "target_id": "T001"})
        good_score = _score_commander_completion(good, 0.5, VALID_INTEL, VALID_OBS)
        bad_score  = _score_commander_completion(bad,  0.5, VALID_INTEL, VALID_OBS)
        assert good_score > bad_score

    def test_invalid_action_type_gives_minimal_reward(self):
        completion = json.dumps({"action_type": "nuke_everything", "target_id": "T001"})
        score = _score_commander_completion(completion, 0.5, VALID_INTEL, VALID_OBS)
        assert score <= 0.10

    def test_submit_report_when_all_handled(self):
        obs_done = {
            **VALID_OBS,
            "engaged_targets": ["T001"],
            "held_targets": ["T002"],
        }
        intel_clear = {**VALID_INTEL, "scan_targets": [], "missile_targets": [],
                       "jet_targets": [], "friendly_targets": []}
        completion = json.dumps({
            "action_type": "submit_report",
            "decisions_summary": (
                "Radar scan complete. ABM launched at missile. Friendly held. "
                "IFF discrimination used. Threat neutralised. Engage enemy complete."
            ),
        })
        score = _score_commander_completion(completion, 0.8, intel_clear, obs_done)
        assert score >= 0.50


# ─── Report quality ───────────────────────────────────────────────────────────

class TestReportQuality:
    def test_keyword_rich_summary(self):
        summary = (
            "IFF scan confirmed radar contacts. Missile intercepted via ABM. "
            "Machine gun engaged enemy jet. Friendly aircraft held. Threat "
            "discrimination applied. Spoofing detected and excluded."
        )
        score = _report_quality_score(summary)
        assert score >= 0.70

    def test_empty_summary_scores_zero(self):
        assert _report_quality_score("") == 0.0

    def test_no_keywords_scores_zero(self):
        assert _report_quality_score("everything went well today") == 0.0

    def test_score_capped_at_one(self):
        # Repeat every keyword many times — should still cap at 1.0
        summary = " ".join([
            "iff scan radar missile intercept abm machine gun engage enemy "
            "friendly hostile threat discrimination spoofing"
        ] * 5)
        assert _report_quality_score(summary) <= 1.0
