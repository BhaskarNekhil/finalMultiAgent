"""
TRL GRPO Reward Functions for Dual-Agent Defense AI
=====================================================
Provides reward functions compatible with trl.GRPOTrainer.

SCANNER rewards:
  - JSON validity
  - Correct contact classification
  - Correct threat priorities
  - Spoofer detection in hard scenarios

COMMANDER rewards:
  - JSON validity
  - Valid action type
  - Action matches the intel brief recommendations
  - Environment reward (passed through from env.step())
  - Report quality on submit_report actions
"""

import json
import re
from typing import Any


# ─── SCANNER REWARD ───────────────────────────────────────────────────────────

def scanner_reward_fn(completions: list[str], references: list[dict], **kwargs) -> list[float]:
    """
    TRL reward function for the Scanner agent.

    Args:
        completions: list of model-generated strings (one per sample)
        references:  list of reference intel briefs (ground truth from rule agent)

    Returns:
        list of scalar rewards [0.0, 1.0]
    """
    rewards = []
    for completion, ref in zip(completions, references):
        reward = _score_scanner_completion(completion, ref)
        rewards.append(reward)
    return rewards


def _score_scanner_completion(completion: str, reference: dict) -> float:
    """
    Score a single scanner completion against the reference.
    """
    # 1. JSON validity (0.25)
    parsed = _try_parse_json(completion)
    if parsed is None:
        return 0.0

    score = 0.25

    # 2. Has required fields (0.10)
    required = ["intel_summary", "classified_contacts", "scan_targets",
                "missile_targets", "jet_targets", "friendly_targets"]
    if all(k in parsed for k in required):
        score += 0.10

    # 3. Classified contacts: check each contact's classification (0.30)
    ref_contacts = {c["target_id"]: c for c in reference.get("classified_contacts", [])}
    pred_contacts = {c.get("target_id", ""): c for c in parsed.get("classified_contacts", [])}

    if ref_contacts:
        correct_classifications = 0
        correct_priorities = 0
        correct_actions = 0

        for tid, ref_c in ref_contacts.items():
            pred_c = pred_contacts.get(tid, {})
            if pred_c.get("classification") == ref_c.get("classification"):
                correct_classifications += 1
            if pred_c.get("threat_priority") == ref_c.get("threat_priority"):
                correct_priorities += 1
            if pred_c.get("recommended_action") == ref_c.get("recommended_action"):
                correct_actions += 1

        n = len(ref_contacts)
        score += 0.15 * (correct_classifications / n)
        score += 0.075 * (correct_priorities / n)
        score += 0.075 * (correct_actions / n)

    # 4. Target lists accuracy (0.20)
    for key, weight in [("scan_targets", 0.05), ("missile_targets", 0.05),
                        ("jet_targets", 0.05), ("friendly_targets", 0.05)]:
        ref_set = set(reference.get(key, []))
        pred_set = set(parsed.get(key, []))
        if ref_set:
            overlap = len(ref_set & pred_set) / len(ref_set)
            score += weight * overlap
        elif not pred_set:
            score += weight  # Both empty = correct

    # 5. Spoofer detection bonus (0.05)
    ref_spoofers = set(reference.get("spoofer_suspects", []))
    pred_spoofers = set(parsed.get("spoofer_suspects", []))
    if ref_spoofers:
        if ref_spoofers == pred_spoofers:
            score += 0.05
    elif not pred_spoofers:
        score += 0.05  # Correctly no spoofers flagged

    return round(min(score, 1.0), 4)


# ─── COMMANDER REWARD ─────────────────────────────────────────────────────────

def commander_reward_fn(
    completions: list[str],
    env_rewards: list[float],
    intel_briefs: list[dict],
    obs_list: list[dict],
    **kwargs,
) -> list[float]:
    """
    TRL reward function for the Commander agent.

    Args:
        completions: model-generated action strings
        env_rewards:  actual environment rewards from env.step()
        intel_briefs: scanner intel briefs used as input
        obs_list:     observation dicts

    Returns:
        list of scalar rewards
    """
    rewards = []
    for completion, env_reward, intel, obs in zip(
        completions, env_rewards, intel_briefs, obs_list
    ):
        reward = _score_commander_completion(completion, env_reward, intel, obs)
        rewards.append(reward)
    return rewards


def commander_reward_fn_simple(
    completions: list[str],
    references: list[dict],
    **kwargs,
) -> list[float]:
    """
    Simplified reward for supervised fine-tuning phase.
    Scores against reference actions from rule agent.
    """
    rewards = []
    for completion, reference in zip(completions, references):
        reward = _score_commander_vs_reference(completion, reference)
        rewards.append(reward)
    return rewards


def _score_commander_completion(
    completion: str,
    env_reward: float,
    intel: dict,
    obs: dict,
) -> float:
    """
    Score a commander action against intel brief and environment reward.
    """
    # 1. JSON validity (required)
    parsed = _try_parse_json(completion)
    if parsed is None:
        return 0.0

    action_type = parsed.get("action_type", "")
    target_id   = parsed.get("target_id")

    # 2. Valid action type (0.15)
    valid_actions = {
        "scan_airspace", "engage_machine_gun", "launch_abm",
        "hold_fire", "submit_report"
    }
    if action_type not in valid_actions:
        return 0.05  # Minimal reward for valid JSON

    score = 0.15

    # 3. Environment reward component (0.40) — normalised to [0, 1]
    # env_reward is in [-0.99, 0.99], map to [0, 1]
    norm_env = (env_reward + 0.99) / 1.98
    score += 0.40 * norm_env

    # 4. Action coherent with intel brief (0.25)
    scan_targets     = set(intel.get("scan_targets", []))
    missile_targets  = set(intel.get("missile_targets", []))
    jet_targets      = set(intel.get("jet_targets", []))
    friendly_targets = set(intel.get("friendly_targets", []))

    if action_type == "scan_airspace" and target_id in scan_targets:
        score += 0.25
    elif action_type == "launch_abm" and target_id in missile_targets:
        score += 0.25
    elif action_type == "engage_machine_gun" and target_id in jet_targets:
        score += 0.25
    elif action_type == "hold_fire" and target_id in friendly_targets:
        score += 0.25
    elif action_type == "submit_report":
        # No more targets to handle
        all_targets = scan_targets | missile_targets | jet_targets | friendly_targets
        engaged = set(obs.get("engaged_targets", []))
        held    = set(obs.get("held_targets", []))
        if not (all_targets - engaged - held):
            score += 0.25  # Correct to submit when nothing left

    # 5. Report quality (0.20, only for submit_report)
    if action_type == "submit_report":
        summary = parsed.get("decisions_summary", "")
        score += 0.20 * _report_quality_score(summary)
        engagements = parsed.get("engagements", [])
        if engagements:
            score += 0.05

    return round(min(score, 1.0), 4)


def _score_commander_vs_reference(completion: str, reference: dict) -> float:
    """Score against a reference action (for SFT phase)."""
    parsed = _try_parse_json(completion)
    if parsed is None:
        return 0.0

    score = 0.20  # JSON valid

    ref_type   = reference.get("action_type", "")
    pred_type  = parsed.get("action_type", "")
    ref_target = reference.get("target_id")
    pred_target = parsed.get("target_id")

    # Action type match (0.40)
    if pred_type == ref_type:
        score += 0.40

    # Target match (0.25)
    if ref_target and pred_target == ref_target:
        score += 0.25

    # Report quality (0.15)
    if ref_type == "submit_report" and pred_type == "submit_report":
        summary = parsed.get("decisions_summary", "")
        score += 0.15 * _report_quality_score(summary)

    return round(min(score, 1.0), 4)


# ─── SHARED HELPERS ───────────────────────────────────────────────────────────

TACTICAL_KEYWORDS = [
    "iff", "scan", "radar", "missile", "intercept", "abm",
    "machine gun", "engage", "enemy", "friendly", "hostile",
    "threat", "discrimination", "spoofing",
]


def _report_quality_score(summary: str) -> float:
    """Score a tactical report summary: 0.0 to 1.0."""
    if not summary:
        return 0.0
    lower = summary.lower()
    hits = sum(1 for kw in TACTICAL_KEYWORDS if kw in lower)
    return min(hits / max(len(TACTICAL_KEYWORDS), 1), 1.0)


def _try_parse_json(text: str) -> dict | None:
    """Try to extract and parse JSON from model output."""
    text = text.strip()
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("{"):
                text = part
                break
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None
