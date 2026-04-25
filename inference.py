"""
Defense-AI — Dual-Agent Inference Script
==========================================
Runs the dual Qwen agent pipeline (Scanner + Commander) against all 3 tasks
via the live server.

The pipeline:
  1. Scanner  (Qwen) reads raw radar → outputs structured intel brief
  2. Commander(Qwen) reads intel brief → outputs tactical action

Environment variables:
  SCANNER_MODEL_PATH   Path or HF model ID for Scanner Qwen
  COMMANDER_MODEL_PATH Path or HF model ID for Commander Qwen
  MODEL_NAME           Used for both agents if specific paths not set (default: Qwen/Qwen2.5-1.5B-Instruct)
  SERVER_URL           Default: http://localhost:7860
  USE_RULE_FALLBACK    Use rule-based fallback if models fail (default: true)

Usage:
  # With fine-tuned checkpoints
  SCANNER_MODEL_PATH=./checkpoints/scanner/scanner_final \\
  COMMANDER_MODEL_PATH=./checkpoints/commander/commander_final \\
  python inference.py

  # Zero-shot with base Qwen
  MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct python inference.py

  # Rule-based baseline
  MODEL_NAME=rule-agent python inference.py
"""

import asyncio
import json
import os
import sys
from typing import Any, Dict, List, Optional

import httpx

SCANNER_MODEL_PATH   = os.environ.get("SCANNER_MODEL_PATH",   "")
COMMANDER_MODEL_PATH = os.environ.get("COMMANDER_MODEL_PATH", "")
MODEL_NAME           = os.environ.get("MODEL_NAME",   "Qwen/Qwen2.5-1.5B-Instruct")
SERVER_URL           = os.environ.get("SERVER_URL",   "http://localhost:7860")
USE_RULE_FALLBACK    = os.environ.get("USE_RULE_FALLBACK", "true").lower() == "true"

_scanner_path   = SCANNER_MODEL_PATH  or MODEL_NAME
_commander_path = COMMANDER_MODEL_PATH or MODEL_NAME

SUCCESS_THRESHOLD = 0.80
TASKS = ["task_easy", "task_medium", "task_hard"]
MAX_STEPS         = {"task_easy": 10, "task_medium": 18, "task_hard": 25}
MAX_TOTAL_REWARD  = {"task_easy": 3.0, "task_medium": 5.0, "task_hard": 7.0}


def log_start(task, env, model):
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step, action, reward, done, error):
    error_val = error if error else "null"
    action_str = action if isinstance(action, str) else json.dumps(action)
    print(f"[STEP] step={step} action={action_str} reward={reward:.2f} done={str(done).lower()} error={error_val}", flush=True)

def log_end(success, steps, score, rewards):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.4f} rewards={rewards_str}", flush=True)


async def http_reset(session, task_id):
    r = await session.post(f"{SERVER_URL}/reset", json={"task_id": task_id}, timeout=30)
    r.raise_for_status(); return r.json()

async def http_step(session, action):
    r = await session.post(f"{SERVER_URL}/step", json=action, timeout=30)
    r.raise_for_status(); return r.json()

async def http_health(session):
    try:
        r = await session.get(f"{SERVER_URL}/health", timeout=10)
        return r.status_code == 200
    except Exception:
        return False


class RulePipeline:
    """Rule-based fallback — deterministic, no GPU needed."""
    def __init__(self):
        from agent import DefenseAgent
        self._agent = DefenseAgent()
        self.last_intel = {}

    def reset(self):
        self._agent.reset()

    def update_reward(self, r):
        pass

    def act(self, obs):
        from models import DefenseObservation
        obs_obj = DefenseObservation(**obs)
        a = self._agent.act(obs_obj)
        return {
            "action_type": a.action_type,
            "target_id": a.target_id,
            "decisions_summary": a.decisions_summary,
            "engagements": a.engagements,
        }


async def run_task(task_id, pipeline):
    env_name   = "Defense-AI-DualAgent"
    max_steps  = MAX_STEPS[task_id]
    max_reward = MAX_TOTAL_REWARD[task_id]
    model_label = f"scanner+commander:{_scanner_path}"
    log_start(task=task_id, env=env_name, model=model_label)

    pipeline.reset()
    rewards: List[float] = []
    steps_taken = 0
    obs: Dict = {}

    async with httpx.AsyncClient() as session:
        try:
            obs = await http_reset(session, task_id)
            for step in range(1, max_steps + 1):
                if obs.get("done", False):
                    break
                action = pipeline.act(obs)
                flat = {
                    "action_type":       action.get("action_type", "scan_airspace"),
                    "target_id":         action.get("target_id"),
                    "decisions_summary": action.get("decisions_summary"),
                    "engagements":       action.get("engagements"),
                }
                obs = await http_step(session, flat)
                reward = float(obs.get("reward", 0.0))
                done   = obs.get("done", False)
                error  = obs.get("action_error")
                pipeline.update_reward(reward)
                rewards.append(reward)
                steps_taken = step
                action_str = flat["action_type"] + (f":{flat['target_id']}" if flat.get("target_id") else "")
                log_step(step=step, action=action_str, reward=reward, done=done, error=error)
                if done:
                    break
        except Exception as exc:
            print(f"[DEBUG] Task {task_id} error: {exc}", flush=True)

    final_partial = float(obs.get("partial_score", 0.0)) if obs else 0.0
    score = final_partial if final_partial > 0.0 else (
        min(max(sum(rewards) / max_reward, 0.0), 1.0) if max_reward > 0 else 0.0
    )
    score = round(max(min(score, 0.9999), 0.01), 4)
    log_end(success=score >= SUCCESS_THRESHOLD, steps=steps_taken, score=score, rewards=rewards)
    return score


async def main():
    print(f"[DEBUG] Defense-AI Dual-Agent Inference", flush=True)
    print(f"[DEBUG] Scanner:   {_scanner_path}", flush=True)
    print(f"[DEBUG] Commander: {_commander_path}", flush=True)
    print(f"[DEBUG] Server:    {SERVER_URL}", flush=True)

    use_rule = MODEL_NAME.lower() in ("rule-agent", "rule_agent", "baseline")

    if use_rule:
        print("[DEBUG] Using rule-based pipeline", flush=True)
        pipeline = RulePipeline()
    else:
        try:
            from dual_agent.agents import DualAgentPipeline
            pipeline = DualAgentPipeline(
                scanner_model_path=_scanner_path,
                commander_model_path=_commander_path,
            )
            pipeline.load()
        except Exception as e:
            if USE_RULE_FALLBACK:
                print(f"[DEBUG] Model load failed ({e}), using rule fallback", flush=True)
                pipeline = RulePipeline()
            else:
                raise

    async with httpx.AsyncClient() as session:
        for attempt in range(30):
            if await http_health(session):
                print("[DEBUG] Server ready.", flush=True); break
            print(f"[DEBUG] Waiting for server... ({attempt+1}/30)", flush=True)
            await asyncio.sleep(2)
        else:
            print("[DEBUG] Server unreachable. Exiting.", flush=True)
            log_end(success=False, steps=0, score=0.01, rewards=[])
            return

    all_scores: Dict[str, float] = {}
    for task_id in TASKS:
        print(f"\n{'='*60}", flush=True)
        print(f"[DEBUG] Running task: {task_id}", flush=True)
        print(f"{'='*60}", flush=True)
        score = await run_task(task_id, pipeline)
        all_scores[task_id] = score
        await asyncio.sleep(1)

    mean = round(sum(all_scores.values()) / len(all_scores), 4)
    print(f"\n{'='*60}", flush=True)
    print(f"DUAL-AGENT RESULTS", flush=True)
    print(f"{'='*60}", flush=True)
    for tid, s in all_scores.items():
        print(f"  {tid:14s}  score={s:.4f}  {'✓ SOLVED' if s >= SUCCESS_THRESHOLD else '✗ failed'}", flush=True)
    print(f"  {'MEAN':14s}  score={mean:.4f}", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
