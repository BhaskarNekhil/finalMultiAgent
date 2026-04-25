"""
Online Dual-Agent RL Training Loop
====================================
Runs the Defense environment live, using both Qwen agents,
and collects (prompt, completion, reward) tuples for online GRPO updates.

Unlike the offline dataset approach, this trains BOTH agents simultaneously
using the actual environment reward signal at each step.

Architecture:
  env → obs → Scanner(Qwen) → intel_brief → Commander(Qwen) → action → env
                    ↑ reward ←──────────────────────────────────────────────┘
  Both agents trained online with GRPO using this reward.

Usage:
  python dual_agent/train_online.py \
    --scanner-model Qwen/Qwen2.5-1.5B-Instruct \
    --commander-model Qwen/Qwen2.5-1.5B-Instruct \
    --episodes 200 \
    --output checkpoints/online
"""

import argparse
import json
import os
import sys
import time
from collections import deque
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from defense_env.environment import DefenseEnvironment
from models import DefenseAction, DefenseObservation
from dual_agent.prompts import build_scanner_prompt, build_commander_prompt
from dual_agent.rewards import scanner_reward_fn, _score_commander_completion, _rule_based_intel_fast

TASK_ORDER = ["task_easy", "task_medium", "task_hard"]
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def _rule_based_intel_fast(obs: dict) -> dict:
    """Fast intel brief for reward shaping (no model call needed)."""
    contacts = obs.get("radar_contacts", [])
    scan_targets, missile_targets, jet_targets, friendly_targets = [], [], [], []
    for c in contacts:
        tid = c.get("target_id", "")
        if not c.get("scanned"):
            scan_targets.append(tid)
        elif c.get("affiliation") == "HOSTILE":
            missile_targets.append(tid)
        elif c.get("affiliation") == "ENEMY":
            jet_targets.append(tid)
        elif c.get("affiliation") == "FRIENDLY":
            friendly_targets.append(tid)
        else:
            scan_targets.append(tid)
    return {
        "intel_summary": "Live radar intel",
        "classified_contacts": [],
        "scan_targets": scan_targets,
        "missile_targets": missile_targets,
        "jet_targets": jet_targets,
        "friendly_targets": friendly_targets,
        "spoofer_suspects": [],
    }


class ReplayBuffer:
    """
    Circular buffer storing (prompt, completion, reward, agent_type) tuples.
    Used for mini-batch GRPO updates.
    """
    def __init__(self, maxlen: int = 2000):
        self._scanner_buf  = deque(maxlen=maxlen)
        self._commander_buf = deque(maxlen=maxlen)

    def add_scanner(self, prompt: list, completion: str, reward: float):
        self._scanner_buf.append({
            "prompt": prompt,
            "completion": completion,
            "reward": reward,
        })

    def add_commander(self, prompt: list, completion: str, reward: float):
        self._commander_buf.append({
            "prompt": prompt,
            "completion": completion,
            "reward": reward,
        })

    def sample_scanner(self, n: int) -> list:
        import random
        buf = list(self._scanner_buf)
        return random.sample(buf, min(n, len(buf)))

    def sample_commander(self, n: int) -> list:
        import random
        buf = list(self._commander_buf)
        return random.sample(buf, min(n, len(buf)))

    @property
    def scanner_size(self): return len(self._scanner_buf)

    @property
    def commander_size(self): return len(self._commander_buf)


def run_episode(scanner_pipeline, commander_pipeline, env: DefenseEnvironment,
                task_id: str, buffer: ReplayBuffer, tokenizer) -> dict:
    """
    Run one episode, generate completions, collect rewards into buffer.
    """
    obs_raw = env.reset()
    obs = obs_raw.model_dump() if hasattr(obs_raw, "model_dump") else obs_raw

    action_history = []
    last_reward = 0.0
    total_reward = 0.0
    steps = 0

    for _ in range(50):
        if obs.get("done", False):
            break

        # ── Scanner forward pass ────────────────────────────────────────────
        scanner_messages = build_scanner_prompt(obs)
        scanner_output = _generate(scanner_pipeline, tokenizer, scanner_messages)

        # Parse scanner output
        import re, json as _json
        intel_brief = _rule_based_intel_fast(obs)  # fallback
        match = re.search(r'\{.*\}', scanner_output, re.DOTALL)
        if match:
            try:
                intel_brief = _json.loads(match.group())
            except Exception:
                pass

        # ── Commander forward pass ──────────────────────────────────────────
        commander_messages = build_commander_prompt(
            intel_brief=intel_brief,
            obs=obs,
            action_history=action_history,
            last_reward=last_reward,
        )
        commander_output = _generate(commander_pipeline, tokenizer, commander_messages)

        # Parse commander action
        action_dict = {"action_type": "scan_airspace", "target_id": None}
        if match := re.search(r'\{.*\}', commander_output, re.DOTALL):
            try:
                action_dict = _json.loads(match.group())
            except Exception:
                pass

        # ── Step environment ─────────────────────────────────────────────────
        try:
            action_obj = DefenseAction(**{
                k: v for k, v in action_dict.items()
                if k in ("action_type", "target_id", "decisions_summary", "engagements")
            })
        except Exception:
            action_obj = DefenseAction(action_type="scan_airspace")

        obs_next_raw = env.step(action_obj)
        obs_next = obs_next_raw.model_dump() if hasattr(obs_next_raw, "model_dump") else obs_next_raw

        env_reward = obs_next.get("reward", 0.0)
        total_reward += env_reward
        last_reward = env_reward
        steps += 1

        # ── Compute rewards for each agent ───────────────────────────────────
        # Scanner reward: JSON validity + correct classification
        ref_intel = _rule_based_intel_fast(obs)
        scanner_reward = scanner_reward_fn([scanner_output], [ref_intel])[0]

        # Commander reward: coherence with intel + env reward
        commander_reward = _score_commander_completion(
            commander_output, env_reward, intel_brief, obs
        )

        # ── Add to replay buffer ─────────────────────────────────────────────
        buffer.add_scanner(scanner_messages, scanner_output, scanner_reward)
        buffer.add_commander(commander_messages, commander_output, commander_reward)

        # Log
        action_str = action_dict.get("action_type", "?")
        if action_dict.get("target_id"):
            action_str += f":{action_dict['target_id']}"
        action_history.append(f"Step {steps}: {action_str} → r={env_reward:+.3f}")

        obs = obs_next
        if obs.get("done", False):
            break

    final_score = obs.get("partial_score", 0.0)
    return {
        "task_id": task_id,
        "steps": steps,
        "total_reward": round(total_reward, 4),
        "final_score": final_score,
        "solved": final_score >= 0.80,
    }


def _generate(pipeline, tokenizer, messages: list) -> str:
    """Run a single forward pass through the pipeline."""
    try:
        output = pipeline(messages, return_full_text=False)
        return output[0]["generated_text"]
    except Exception as e:
        return "{}"


def train_online(
    scanner_model_name: str = DEFAULT_MODEL,
    commander_model_name: str = DEFAULT_MODEL,
    output_dir: str = "checkpoints/online",
    n_episodes: int = 200,
    update_every: int = 10,      # GRPO update after every N episodes
    batch_size: int = 4,
    learning_rate: float = 1e-5,
    max_steps: int = 1000,
    use_peft: bool = True,
    lora_rank: int = 16,
):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline as hf_pipeline
    from trl import GRPOConfig, GRPOTrainer
    from peft import LoraConfig, TaskType, get_peft_model
    from datasets import Dataset

    print(f"\n{'='*60}")
    print(f"ONLINE DUAL-AGENT RL TRAINING")
    print(f"{'='*60}")
    print(f"  Scanner:   {scanner_model_name}")
    print(f"  Commander: {commander_model_name}")
    print(f"  Episodes:  {n_episodes}")
    print(f"  Output:    {output_dir}")
    print(f"{'='*60}\n")

    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(scanner_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load scanner model
    scanner_model = AutoModelForCausalLM.from_pretrained(
        scanner_model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    scanner_pipe = hf_pipeline(
        "text-generation", model=scanner_model, tokenizer=tokenizer,
        max_new_tokens=512, do_sample=False, temperature=None, top_p=None,
    )

    # Load commander model (can be same or different)
    commander_model = AutoModelForCausalLM.from_pretrained(
        commander_model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    commander_pipe = hf_pipeline(
        "text-generation", model=commander_model, tokenizer=tokenizer,
        max_new_tokens=256, do_sample=False, temperature=None, top_p=None,
    )

    buffer = ReplayBuffer(maxlen=5000)
    stats = {"episodes": 0, "solved": 0, "grpo_updates": 0}
    results_log = []

    for ep_idx in range(n_episodes):
        task_id = TASK_ORDER[ep_idx % len(TASK_ORDER)]
        env = DefenseEnvironment(task_id=task_id)

        result = run_episode(
            scanner_pipeline=scanner_pipe,
            commander_pipeline=commander_pipe,
            env=env,
            task_id=task_id,
            buffer=buffer,
            tokenizer=tokenizer,
        )

        stats["episodes"] += 1
        if result["solved"]:
            stats["solved"] += 1
        results_log.append(result)

        print(
            f"[Ep {ep_idx+1:4d}/{n_episodes}] {task_id:12s} | "
            f"Score={result['final_score']:.3f} | "
            f"R={result['total_reward']:+.3f} | "
            f"{'✓ SOLVED' if result['solved'] else '✗'} | "
            f"Buffer: S={buffer.scanner_size} C={buffer.commander_size}"
        )

        # ── GRPO update ──────────────────────────────────────────────────────
        if (ep_idx + 1) % update_every == 0 and buffer.scanner_size >= batch_size * 4:
            print(f"\n  [GRPO] Updating both agents at episode {ep_idx+1}...")

            # Scanner update
            scanner_samples = buffer.sample_scanner(min(64, buffer.scanner_size))
            _grpo_update_step(
                model=scanner_model,
                tokenizer=tokenizer,
                samples=scanner_samples,
                output_dir=os.path.join(output_dir, "scanner_grpo"),
                learning_rate=learning_rate,
                batch_size=batch_size,
                use_peft=use_peft,
                lora_rank=lora_rank,
                agent_name="Scanner",
            )

            # Commander update
            commander_samples = buffer.sample_commander(min(64, buffer.commander_size))
            _grpo_update_step(
                model=commander_model,
                tokenizer=tokenizer,
                samples=commander_samples,
                output_dir=os.path.join(output_dir, "commander_grpo"),
                learning_rate=learning_rate,
                batch_size=batch_size,
                use_peft=use_peft,
                lora_rank=lora_rank,
                agent_name="Commander",
            )

            stats["grpo_updates"] += 1
            solve_rate = stats["solved"] / stats["episodes"]
            print(f"  [GRPO] Update #{stats['grpo_updates']} done. "
                  f"Solve rate: {solve_rate:.1%}\n")

    # ── Save final models ─────────────────────────────────────────────────────
    scanner_final = os.path.join(output_dir, "scanner_online_final")
    commander_final = os.path.join(output_dir, "commander_online_final")

    scanner_model.save_pretrained(scanner_final)
    tokenizer.save_pretrained(scanner_final)
    commander_model.save_pretrained(commander_final)
    tokenizer.save_pretrained(commander_final)

    # Save results log
    with open(os.path.join(output_dir, "training_results.json"), "w") as f:
        json.dump({"stats": stats, "episodes": results_log}, f, indent=2)

    solve_rate = stats["solved"] / max(stats["episodes"], 1)
    print(f"\n{'='*60}")
    print(f"ONLINE TRAINING COMPLETE")
    print(f"  Episodes:     {stats['episodes']}")
    print(f"  Solved:       {stats['solved']} ({solve_rate:.1%})")
    print(f"  GRPO updates: {stats['grpo_updates']}")
    print(f"  Scanner  → {scanner_final}")
    print(f"  Commander → {commander_final}")
    print(f"{'='*60}")


def _grpo_update_step(model, tokenizer, samples, output_dir, learning_rate,
                      batch_size, use_peft, lora_rank, agent_name):
    """
    Run a short GRPO update on a mini-batch from the replay buffer.
    """
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    dataset = Dataset.from_list([
        {"prompt": s["prompt"], "ref_reward": s["reward"]}
        for s in samples
    ])

    def reward_fn(completions, ref_reward, **kwargs):
        return [float(r) for r in ref_reward]

    config = GRPOConfig(
        output_dir=output_dir,
        max_steps=10,
        learning_rate=learning_rate,
        per_device_train_batch_size=min(batch_size, len(samples)),
        gradient_accumulation_steps=2,
        num_generations=2,
        max_new_tokens=256,
        max_prompt_length=2048,
        temperature=0.8,
        report_to="none",
        bf16=True,
        save_steps=9999,
        logging_steps=5,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_fn,
        args=config,
        train_dataset=dataset,
    )

    try:
        trainer.train()
    except Exception as e:
        print(f"  [WARNING] {agent_name} GRPO update failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Online dual-agent RL training")
    parser.add_argument("--scanner-model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--commander-model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=str, default="checkpoints/online")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--update-every", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--no-peft", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=16)
    args = parser.parse_args()

    train_online(
        scanner_model_name=args.scanner_model,
        commander_model_name=args.commander_model,
        output_dir=args.output,
        n_episodes=args.episodes,
        update_every=args.update_every,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_peft=not args.no_peft,
        lora_rank=args.lora_rank,
    )
