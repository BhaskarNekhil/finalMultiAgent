"""
Train the Scanner Agent (Qwen) with TRL GRPO
=============================================
Trains the Radar Intelligence Officer to classify radar contacts
and produce structured intel briefs.

Usage:
  python dual_agent/train_scanner.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --data data/scanner_dataset.jsonl \
    --output checkpoints/scanner \
    --steps 500

Requires: pip install trl>=0.9 transformers peft accelerate datasets
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dual_agent.rewards import scanner_reward_fn


def load_scanner_dataset(path: str):
    """Load scanner JSONL dataset and convert to HF Dataset format."""
    from datasets import Dataset

    samples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    # Convert prompt messages → single string for GRPO
    # TRL GRPOTrainer expects {"prompt": str, "reward": float, ...}
    processed = []
    for s in samples:
        messages = s["prompt"]
        processed.append({
            "prompt": messages,          # list of {"role": ..., "content": ...}
            "reference": s.get("completion", "{}"),
            "reward_label": s.get("reward", 0.0),
            "task_id": s.get("task_id", ""),
        })

    return Dataset.from_list(processed)


def make_reward_function(dataset):
    """
    Wrap scanner_reward_fn for TRL.
    TRL passes completions + any extra columns from the dataset.
    """
    def reward_fn(completions, reference, **kwargs):
        references = [json.loads(r) if isinstance(r, str) else r for r in reference]
        # Parse references to dict
        parsed_refs = []
        for r in references:
            if isinstance(r, str):
                try:
                    parsed_refs.append(json.loads(r))
                except Exception:
                    parsed_refs.append({})
            else:
                parsed_refs.append(r)
        return scanner_reward_fn(completions, parsed_refs)

    return reward_fn


def train(
    model_name: str,
    data_path: str,
    output_dir: str,
    max_steps: int = 500,
    learning_rate: float = 1e-5,
    batch_size: int = 4,
    grad_accum: int = 4,
    num_generations: int = 4,
    max_new_tokens: int = 512,
    use_peft: bool = True,
    lora_rank: int = 16,
    lora_alpha: int = 32,
):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from trl import GRPOConfig, GRPOTrainer
    from peft import LoraConfig, get_peft_model, TaskType

    print(f"\n{'='*60}")
    print(f"SCANNER AGENT TRAINING")
    print(f"{'='*60}")
    print(f"  Base model:  {model_name}")
    print(f"  Dataset:     {data_path}")
    print(f"  Output:      {output_dir}")
    print(f"  Steps:       {max_steps}")
    print(f"  PEFT/LoRA:   {use_peft}")
    print(f"{'='*60}\n")

    os.makedirs(output_dir, exist_ok=True)

    # ── Load tokenizer ──────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Load model ──────────────────────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    if use_peft:
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # ── Load dataset ─────────────────────────────────────────────────────────
    dataset = load_scanner_dataset(data_path)
    print(f"[Scanner] Dataset loaded: {len(dataset)} samples")

    # ── GRPO config ──────────────────────────────────────────────────────────
    grpo_config = GRPOConfig(
        output_dir=output_dir,
        max_steps=max_steps,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_generations=num_generations,
        max_new_tokens=max_new_tokens,
        max_prompt_length=1024,
        temperature=0.8,
        save_steps=100,
        logging_steps=10,
        report_to="none",
        bf16=True,
        gradient_checkpointing=True,
    )

    # ── Reward function ──────────────────────────────────────────────────────
    reward_fn = make_reward_function(dataset)

    # ── Trainer ─────────────────────────────────────────────────────────────
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_fn,
        args=grpo_config,
        train_dataset=dataset,
    )

    print("[Scanner] Starting GRPO training...")
    trainer.train()

    # ── Save ────────────────────────────────────────────────────────────────
    final_path = os.path.join(output_dir, "scanner_final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\n[Scanner] Model saved to {final_path}")

    return trainer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Scanner Agent with TRL GRPO")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="Base Qwen model name or path")
    parser.add_argument("--data", type=str, default="data/scanner_dataset.jsonl",
                        help="Path to scanner training dataset")
    parser.add_argument("--output", type=str, default="checkpoints/scanner",
                        help="Output directory for checkpoints")
    parser.add_argument("--steps", type=int, default=500, help="Training steps")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--generations", type=int, default=4,
                        help="Number of GRPO generations per prompt")
    parser.add_argument("--no-peft", action="store_true", help="Disable LoRA PEFT")
    parser.add_argument("--lora-rank", type=int, default=16)
    args = parser.parse_args()

    train(
        model_name=args.model,
        data_path=args.data,
        output_dir=args.output,
        max_steps=args.steps,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        num_generations=args.generations,
        use_peft=not args.no_peft,
        lora_rank=args.lora_rank,
    )
