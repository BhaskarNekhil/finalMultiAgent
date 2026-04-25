"""
Train the Commander Agent (Qwen) with TRL GRPO
===============================================
Trains the Air Defense Commander to decide tactical actions
based on Scanner intel briefs, using environment reward as signal.

Two-phase training:
  Phase 1 — SFT warmup:   imitate rule-agent actions (supervised)
  Phase 2 — GRPO RL:      maximise environment reward via GRPO

Usage:
  python dual_agent/train_commander.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --data data/commander_dataset.jsonl \
    --output checkpoints/commander \
    --steps 1000 \
    --rl-steps 500

Requires: pip install trl>=0.9 transformers peft accelerate datasets
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dual_agent.rewards import commander_reward_fn_simple, commander_reward_fn


def load_commander_dataset(path: str):
    """Load commander JSONL dataset."""
    from datasets import Dataset

    samples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    processed = []
    for s in samples:
        processed.append({
            "prompt": s["prompt"],          # list of messages
            "reference_action": s.get("completion", "{}"),
            "env_reward": s.get("reward", 0.0),
            "task_id": s.get("task_id", ""),
        })

    return Dataset.from_list(processed)


def sft_phase(
    model_name: str,
    data_path: str,
    output_dir: str,
    max_steps: int = 200,
    learning_rate: float = 2e-5,
    batch_size: int = 4,
    use_peft: bool = True,
    lora_rank: int = 16,
):
    """
    Phase 1: Supervised Fine-Tuning warmup.
    Teaches the Commander to imitate rule-agent actions.
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from trl import SFTConfig, SFTTrainer
    from peft import LoraConfig, TaskType
    from datasets import Dataset

    print(f"\n{'='*60}")
    print(f"COMMANDER — PHASE 1: SFT WARMUP")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    if use_peft:
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank * 2,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

    # Build SFT dataset: prompt + completion concatenated
    raw_samples = []
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                raw_samples.append(json.loads(line))

    def format_sample(sample):
        messages = sample["prompt"]
        completion = sample.get("completion", "{}")
        # Append assistant turn
        full_messages = messages + [{"role": "assistant", "content": completion}]
        return {"messages": full_messages}

    formatted = [format_sample(s) for s in raw_samples]
    dataset = Dataset.from_list(formatted)

    sft_config = SFTConfig(
        output_dir=os.path.join(output_dir, "sft"),
        max_steps=max_steps,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        save_steps=100,
        logging_steps=10,
        report_to="none",
        bf16=True,
        gradient_checkpointing=True,
        max_seq_length=2048,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_config,
        train_dataset=dataset,
        peft_config=lora_config if use_peft else None,
    )

    print("[Commander] Starting SFT warmup...")
    trainer.train()

    sft_path = os.path.join(output_dir, "sft_checkpoint")
    trainer.save_model(sft_path)
    tokenizer.save_pretrained(sft_path)
    print(f"[Commander] SFT checkpoint saved to {sft_path}")

    return sft_path


def grpo_phase(
    model_path: str,
    data_path: str,
    output_dir: str,
    max_steps: int = 800,
    learning_rate: float = 5e-6,
    batch_size: int = 2,
    grad_accum: int = 8,
    num_generations: int = 4,
    max_new_tokens: int = 256,
):
    """
    Phase 2: GRPO RL training.
    Optimises Commander to maximise environment reward.
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from trl import GRPOConfig, GRPOTrainer

    print(f"\n{'='*60}")
    print(f"COMMANDER — PHASE 2: GRPO RL")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    dataset = load_commander_dataset(data_path)
    print(f"[Commander] Dataset loaded: {len(dataset)} samples")

    def reward_fn(completions, reference_action, **kwargs):
        """
        GRPO reward: score against reference action.
        """
        references = []
        for r in reference_action:
            try:
                references.append(json.loads(r) if isinstance(r, str) else r)
            except Exception:
                references.append({})
        return commander_reward_fn_simple(completions, references)

    grpo_config = GRPOConfig(
        output_dir=output_dir,
        max_steps=max_steps,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_generations=num_generations,
        max_new_tokens=max_new_tokens,
        max_prompt_length=2048,
        temperature=0.8,
        save_steps=100,
        logging_steps=10,
        report_to="none",
        bf16=True,
        gradient_checkpointing=True,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_fn,
        args=grpo_config,
        train_dataset=dataset,
    )

    print("[Commander] Starting GRPO training...")
    trainer.train()

    final_path = os.path.join(output_dir, "commander_final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\n[Commander] Model saved to {final_path}")

    return trainer


def train(
    model_name: str,
    data_path: str,
    output_dir: str,
    sft_steps: int = 200,
    rl_steps: int = 800,
    sft_lr: float = 2e-5,
    rl_lr: float = 5e-6,
    batch_size: int = 4,
    use_peft: bool = True,
    lora_rank: int = 16,
    skip_sft: bool = False,
):
    print(f"\n{'='*60}")
    print(f"COMMANDER AGENT TRAINING")
    print(f"{'='*60}")
    print(f"  Base model:  {model_name}")
    print(f"  Dataset:     {data_path}")
    print(f"  Output:      {output_dir}")
    print(f"  SFT steps:   {sft_steps}")
    print(f"  GRPO steps:  {rl_steps}")
    print(f"{'='*60}\n")

    if not skip_sft:
        # Phase 1: SFT warmup
        sft_checkpoint = sft_phase(
            model_name=model_name,
            data_path=data_path,
            output_dir=output_dir,
            max_steps=sft_steps,
            learning_rate=sft_lr,
            batch_size=batch_size,
            use_peft=use_peft,
            lora_rank=lora_rank,
        )
        grpo_base = sft_checkpoint
    else:
        grpo_base = model_name

    # Phase 2: GRPO RL
    grpo_phase(
        model_path=grpo_base,
        data_path=data_path,
        output_dir=output_dir,
        max_steps=rl_steps,
        learning_rate=rl_lr,
        batch_size=max(1, batch_size // 2),
    )

    print(f"\n[Commander] Full training complete.")
    print(f"  Final checkpoint: {os.path.join(output_dir, 'commander_final')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Commander Agent")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data", type=str, default="data/commander_dataset.jsonl")
    parser.add_argument("--output", type=str, default="checkpoints/commander")
    parser.add_argument("--sft-steps", type=int, default=200)
    parser.add_argument("--rl-steps", type=int, default=800)
    parser.add_argument("--sft-lr", type=float, default=2e-5)
    parser.add_argument("--rl-lr", type=float, default=5e-6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--no-peft", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--skip-sft", action="store_true", help="Skip SFT phase")
    args = parser.parse_args()

    train(
        model_name=args.model,
        data_path=args.data,
        output_dir=args.output,
        sft_steps=args.sft_steps,
        rl_steps=args.rl_steps,
        sft_lr=args.sft_lr,
        rl_lr=args.rl_lr,
        batch_size=args.batch_size,
        use_peft=not args.no_peft,
        lora_rank=args.lora_rank,
        skip_sft=args.skip_sft,
    )
