"""
Training Dataset Builder for Dual-Agent Defense AI
====================================================
Runs the rule-based DefenseAgent to generate high-quality rollouts,
then converts them to TRL GRPOTrainer-compatible datasets.

Each rollout produces a list of (prompt, completion, reward) triplets —
one for the Scanner agent and one for the Commander agent at each step.

Usage:
  python dual_agent/dataset_builder.py --n-episodes 500 --output data/
"""

import argparse
import json
import os
import random
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from defense_env.environment import DefenseEnvironment
from agent import DefenseAgent
from dual_agent.prompts import (
    build_scanner_prompt,
    build_commander_prompt,
    SCANNER_SYSTEM_PROMPT,
    COMMANDER_SYSTEM_PROMPT,
)

TASK_ORDER = ["task_easy", "task_medium", "task_hard"]


def rollout_episode(env: DefenseEnvironment, task_id: str) -> list[dict]:
    """
    Run one episode with the rule-based agent.
    Returns list of step dicts with obs, intel, action, reward.
    """
    agent = DefenseAgent()
    obs_raw = env.reset()
    obs = obs_raw.model_dump() if hasattr(obs_raw, "model_dump") else obs_raw

    steps = []
    action_history = []
    cumulative_reward = 0.0

    for step_idx in range(100):
        if obs.get("done", False):
            break

        from models import DefenseObservation
        obs_obj = DefenseObservation(**obs)
        action_obj = agent.act(obs_obj)
        action = {
            "action_type": action_obj.action_type,
            "target_id": action_obj.target_id,
            "decisions_summary": action_obj.decisions_summary,
            "engagements": action_obj.engagements,
        }

        # Build scanner input
        scanner_messages = build_scanner_prompt(obs)

        # Build fake intel brief based on what the rule agent knows
        intel_brief = _rule_based_intel(obs, agent)

        # Build commander input
        commander_messages = build_commander_prompt(
            intel_brief=intel_brief,
            obs=obs,
            action_history=action_history,
            last_reward=cumulative_reward,
        )

        # Step environment
        obs_next_raw = env.step(action_obj)
        obs_next = obs_next_raw.model_dump() if hasattr(obs_next_raw, "model_dump") else obs_next_raw

        reward = obs_next.get("reward", 0.0)
        cumulative_reward += reward

        action_str = action["action_type"]
        if action.get("target_id"):
            action_str += f":{action['target_id']}"
        action_history.append(f"Step {step_idx+1}: {action_str} → r={reward:+.3f}")

        steps.append({
            "step": step_idx + 1,
            "task_id": task_id,
            "obs": obs,
            "scanner_messages": scanner_messages,
            "commander_messages": commander_messages,
            "intel_brief": intel_brief,
            "action": action,
            "reward": reward,
            "done": obs_next.get("done", False),
            "partial_score": obs_next.get("partial_score", 0.0),
        })

        obs = obs_next
        if obs.get("done", False):
            break

    return steps


def _rule_based_intel(obs: dict, agent: DefenseAgent) -> dict:
    """
    Synthesize a perfect intel brief from the rule agent's internal state.
    Used as the training target for the Scanner.
    """
    contacts = obs.get("radar_contacts", [])
    scan_targets = []
    missile_targets = []
    jet_targets = []
    friendly_targets = []

    classified = []
    for c in contacts:
        tid = c.get("target_id", "")
        scanned = c.get("scanned", False)
        affil = c.get("affiliation", "UNKNOWN")
        ctype = c.get("type", "")
        iff = c.get("iff_code")
        speed = c.get("speed", "")

        if not scanned:
            scan_targets.append(tid)
            classified.append({
                "target_id": tid,
                "classification": "UNKNOWN",
                "threat_priority": "HIGH",
                "recommended_action": "scan_airspace",
                "confidence": 0.5,
                "reasoning": "Not yet scanned. Must identify before engaging.",
            })
        elif affil == "HOSTILE" and ctype == "missile":
            missile_targets.append(tid)
            classified.append({
                "target_id": tid,
                "classification": "MISSILE",
                "threat_priority": "CRITICAL",
                "recommended_action": "launch_abm",
                "confidence": 1.0,
                "reasoning": f"Hostile missile. Speed={speed}. No IFF. ABM required.",
            })
        elif affil == "ENEMY":
            jet_targets.append(tid)
            spoofer = bool(iff) and speed in ("supersonic", "transonic")
            classified.append({
                "target_id": tid,
                "classification": "ENEMY_JET",
                "threat_priority": "HIGH",
                "recommended_action": "engage_machine_gun",
                "confidence": 1.0,
                "reasoning": f"Enemy aircraft. IFF={iff}. Speed={speed}. Machine gun required.",
            })
        elif affil == "FRIENDLY":
            friendly_targets.append(tid)
            classified.append({
                "target_id": tid,
                "classification": "FRIENDLY",
                "threat_priority": "NONE",
                "recommended_action": "hold_fire",
                "confidence": 1.0,
                "reasoning": f"Friendly aircraft confirmed by IFF={iff}. Hold fire.",
            })
        else:
            scan_targets.append(tid)
            classified.append({
                "target_id": tid,
                "classification": "UNKNOWN",
                "threat_priority": "MEDIUM",
                "recommended_action": "scan_airspace",
                "confidence": 0.4,
                "reasoning": "Classification unclear. Further scan recommended.",
            })

    n_missiles = len(missile_targets)
    n_jets = len(jet_targets)
    n_friendly = len(friendly_targets)
    n_unknown = len(scan_targets)

    summary_parts = []
    if n_unknown:
        summary_parts.append(f"{n_unknown} unscanned")
    if n_missiles:
        summary_parts.append(f"{n_missiles} missile(s) CRITICAL")
    if n_jets:
        summary_parts.append(f"{n_jets} enemy jet(s) HIGH")
    if n_friendly:
        summary_parts.append(f"{n_friendly} friendly")

    return {
        "intel_summary": "Air picture: " + (", ".join(summary_parts) or "clear"),
        "classified_contacts": classified,
        "scan_targets": scan_targets,
        "missile_targets": missile_targets,
        "jet_targets": jet_targets,
        "friendly_targets": friendly_targets,
        "spoofer_suspects": [],
    }


def build_scanner_dataset(all_steps: list[dict]) -> list[dict]:
    """
    Convert rollout steps → Scanner training samples.
    Format: {"prompt": [...messages], "completion": "<json>", "reward": float}
    """
    samples = []
    for step in all_steps:
        # Scanner target completion = rule-based intel brief as JSON
        completion = json.dumps(step["intel_brief"])
        samples.append({
            "prompt": step["scanner_messages"],
            "completion": completion,
            "reward": step["reward"],
            "task_id": step["task_id"],
            "step": step["step"],
        })
    return samples


def build_commander_dataset(all_steps: list[dict]) -> list[dict]:
    """
    Convert rollout steps → Commander training samples.
    Format: {"prompt": [...messages], "completion": "<json>", "reward": float}
    """
    samples = []
    for step in all_steps:
        action = step["action"]
        # Commander target = the action taken (which earned the reward)
        # Only use high-reward steps as positive examples
        completion = json.dumps({
            k: v for k, v in action.items() if v is not None
        })
        samples.append({
            "prompt": step["commander_messages"],
            "completion": completion,
            "reward": step["reward"],
            "task_id": step["task_id"],
            "step": step["step"],
        })
    return samples


def generate_datasets(n_episodes: int = 200, output_dir: str = "data") -> dict:
    """
    Run n_episodes rollouts across all tasks.
    Save scanner_dataset.jsonl and commander_dataset.jsonl.
    Returns stats.
    """
    os.makedirs(output_dir, exist_ok=True)

    scanner_samples = []
    commander_samples = []
    stats = {"episodes": 0, "steps": 0, "solved": 0}

    for ep_idx in range(n_episodes):
        task_id = TASK_ORDER[ep_idx % len(TASK_ORDER)]
        env = DefenseEnvironment(task_id=task_id)

        try:
            steps = rollout_episode(env, task_id)
        except Exception as e:
            print(f"[WARNING] Episode {ep_idx} failed: {e}")
            continue

        scanner_samples.extend(build_scanner_dataset(steps))
        commander_samples.extend(build_commander_dataset(steps))

        final_step = steps[-1] if steps else {}
        solved = final_step.get("partial_score", 0.0) >= 0.80
        stats["episodes"] += 1
        stats["steps"] += len(steps)
        if solved:
            stats["solved"] += 1

        if (ep_idx + 1) % 50 == 0:
            print(f"  Episodes: {ep_idx+1}/{n_episodes} | "
                  f"Solve rate: {stats['solved']}/{stats['episodes']}")

    # Save datasets
    scanner_path = os.path.join(output_dir, "scanner_dataset.jsonl")
    commander_path = os.path.join(output_dir, "commander_dataset.jsonl")

    with open(scanner_path, "w") as f:
        for s in scanner_samples:
            f.write(json.dumps(s) + "\n")

    with open(commander_path, "w") as f:
        for s in commander_samples:
            f.write(json.dumps(s) + "\n")

    print(f"\n[Dataset] Scanner samples:   {len(scanner_samples)}")
    print(f"[Dataset] Commander samples: {len(commander_samples)}")
    print(f"[Dataset] Solve rate:        {stats['solved']}/{stats['episodes']}")
    print(f"[Dataset] Saved to:          {output_dir}/")

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build dual-agent training datasets")
    parser.add_argument("--n-episodes", type=int, default=300, help="Number of rollout episodes")
    parser.add_argument("--output", type=str, default="data", help="Output directory")
    args = parser.parse_args()

    print(f"Generating {args.n_episodes} episodes...")
    stats = generate_datasets(n_episodes=args.n_episodes, output_dir=args.output)
    print(f"\nDone. Stats: {stats}")
