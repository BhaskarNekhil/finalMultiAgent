#!/usr/bin/env python3
"""
train.py — Master Training Script for Dual-Agent Defense AI
=============================================================
Runs the full training pipeline in order:

  Step 1: Generate training data via rule-agent rollouts
  Step 2: Train Scanner agent (Qwen + TRL GRPO)
  Step 3: Train Commander agent (Qwen + TRL SFT → GRPO)
  Step 4: (Optional) Online RL — both agents together live in env

Usage:
  # Full offline pipeline
  python train.py \\
    --model Qwen/Qwen2.5-1.5B-Instruct \\
    --episodes 300 \\
    --scanner-steps 500 \\
    --commander-sft-steps 200 \\
    --commander-rl-steps 800

  # Online RL only (use pre-generated data)
  python train.py --online-only --episodes 200

  # Quick test run
  python train.py --model Qwen/Qwen2.5-0.5B-Instruct --episodes 50 --scanner-steps 50 --commander-sft-steps 20 --commander-rl-steps 50
"""

import argparse
import os
import sys
import time

def banner(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Dual-Agent Defense AI Training")

    # Model
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="Base Qwen model (used for both agents unless overridden)")
    parser.add_argument("--scanner-model", type=str, default="",
                        help="Override scanner model path")
    parser.add_argument("--commander-model", type=str, default="",
                        help="Override commander model path")

    # Data generation
    parser.add_argument("--episodes", type=int, default=300,
                        help="Number of rollout episodes for dataset generation")
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Directory to save training datasets")

    # Scanner training
    parser.add_argument("--scanner-steps", type=int, default=500,
                        help="GRPO steps for scanner training")
    parser.add_argument("--scanner-lr", type=float, default=1e-5)

    # Commander training
    parser.add_argument("--commander-sft-steps", type=int, default=200,
                        help="SFT warmup steps for commander")
    parser.add_argument("--commander-rl-steps", type=int, default=800,
                        help="GRPO RL steps for commander")
    parser.add_argument("--commander-lr", type=float, default=5e-6)

    # Online RL
    parser.add_argument("--online-episodes", type=int, default=0,
                        help="Additional online RL episodes (0 = skip)")
    parser.add_argument("--online-only", action="store_true",
                        help="Skip offline training, run online RL only")

    # Infrastructure
    parser.add_argument("--output", type=str, default="checkpoints",
                        help="Root output directory")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--no-peft", action="store_true", help="Disable LoRA")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--skip-data-gen", action="store_true",
                        help="Skip data generation (use existing data)")
    parser.add_argument("--skip-scanner", action="store_true")
    parser.add_argument("--skip-commander", action="store_true")

    args = parser.parse_args()

    scanner_model  = args.scanner_model  or args.model
    commander_model = args.commander_model or args.model

    os.makedirs(args.output, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    banner("DUAL-AGENT DEFENSE AI — TRAINING PIPELINE")
    print(f"  Scanner model:   {scanner_model}")
    print(f"  Commander model: {commander_model}")
    print(f"  Output:          {args.output}")
    print(f"  LoRA enabled:    {not args.no_peft} (rank={args.lora_rank})")

    scanner_dataset_path   = os.path.join(args.data_dir, "scanner_dataset.jsonl")
    commander_dataset_path = os.path.join(args.data_dir, "commander_dataset.jsonl")
    scanner_checkpoint     = os.path.join(args.output, "scanner", "scanner_final")
    commander_checkpoint   = os.path.join(args.output, "commander", "commander_final")

    # ─── Step 1: Data Generation ────────────────────────────────────────────
    if not args.skip_data_gen and not args.online_only:
        banner("STEP 1: DATA GENERATION")
        print(f"  Generating {args.episodes} episodes...")
        t0 = time.time()

        from dual_agent.dataset_builder import generate_datasets
        stats = generate_datasets(
            n_episodes=args.episodes,
            output_dir=args.data_dir,
        )
        print(f"  Done in {time.time()-t0:.1f}s. Stats: {stats}")
    else:
        print("[Skip] Data generation skipped.")
        if not os.path.exists(scanner_dataset_path):
            print(f"[ERROR] Scanner dataset not found at {scanner_dataset_path}")
            print("        Run without --skip-data-gen first.")
            sys.exit(1)

    # ─── Step 2: Train Scanner ───────────────────────────────────────────────
    if not args.skip_scanner and not args.online_only:
        banner("STEP 2: TRAIN SCANNER AGENT (Qwen + GRPO)")
        t0 = time.time()

        from dual_agent.train_scanner import train as train_scanner
        train_scanner(
            model_name=scanner_model,
            data_path=scanner_dataset_path,
            output_dir=os.path.join(args.output, "scanner"),
            max_steps=args.scanner_steps,
            learning_rate=args.scanner_lr,
            batch_size=args.batch_size,
            use_peft=not args.no_peft,
            lora_rank=args.lora_rank,
        )
        print(f"  Scanner training done in {time.time()-t0:.1f}s")
        print(f"  Checkpoint: {scanner_checkpoint}")
    else:
        print("[Skip] Scanner training skipped.")

    # ─── Step 3: Train Commander ─────────────────────────────────────────────
    if not args.skip_commander and not args.online_only:
        banner("STEP 3: TRAIN COMMANDER AGENT (Qwen + SFT → GRPO)")
        t0 = time.time()

        # If scanner was just trained, use it as initialisation for commander too
        # (shared knowledge, different roles)
        from dual_agent.train_commander import train as train_commander
        train_commander(
            model_name=commander_model,
            data_path=commander_dataset_path,
            output_dir=os.path.join(args.output, "commander"),
            sft_steps=args.commander_sft_steps,
            rl_steps=args.commander_rl_steps,
            sft_lr=2e-5,
            rl_lr=args.commander_lr,
            batch_size=args.batch_size,
            use_peft=not args.no_peft,
            lora_rank=args.lora_rank,
        )
        print(f"  Commander training done in {time.time()-t0:.1f}s")
        print(f"  Checkpoint: {commander_checkpoint}")
    else:
        print("[Skip] Commander training skipped.")

    # ─── Step 4: Online RL ──────────────────────────────────────────────────
    if args.online_episodes > 0 or args.online_only:
        n_online = args.online_episodes if args.online_episodes > 0 else 200
        banner(f"STEP 4: ONLINE RL ({n_online} episodes)")

        # Decide which model paths to use for online
        s_path = scanner_checkpoint  if os.path.exists(scanner_checkpoint)  else scanner_model
        c_path = commander_checkpoint if os.path.exists(commander_checkpoint) else commander_model

        print(f"  Scanner:   {s_path}")
        print(f"  Commander: {c_path}")

        from dual_agent.train_online import train_online
        train_online(
            scanner_model_name=s_path,
            commander_model_name=c_path,
            output_dir=os.path.join(args.output, "online"),
            n_episodes=n_online,
            batch_size=args.batch_size,
            learning_rate=1e-5,
            use_peft=not args.no_peft,
            lora_rank=args.lora_rank,
        )
    else:
        print("[Skip] Online RL skipped (pass --online-episodes N to enable).")

    # ─── Done ───────────────────────────────────────────────────────────────
    banner("TRAINING COMPLETE")
    if os.path.exists(scanner_checkpoint):
        print(f"  Scanner checkpoint:   {scanner_checkpoint}")
    if os.path.exists(commander_checkpoint):
        print(f"  Commander checkpoint: {commander_checkpoint}")

    print("""
  To run inference:
    SCANNER_MODEL_PATH={scanner}
    COMMANDER_MODEL_PATH={commander}
    python inference.py
  """.format(scanner=scanner_checkpoint, commander=commander_checkpoint))


if __name__ == "__main__":
    main()
