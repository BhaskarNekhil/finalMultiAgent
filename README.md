# Defense-AI Dual-Agent

A military air-defense system using two cooperative reinforcement learning agents trained with TRL GRPO on Qwen2.5.

## Architecture

```
env → obs → Scanner (Qwen) → intel brief → Commander (Qwen) → action → env
                                                                    ↑
                                                             reward signal
```

**Scanner** reads raw radar contacts and produces a structured intel brief — classifying each contact as `ENEMY_JET`, `MISSILE`, `FRIENDLY`, or `UNKNOWN`, assigning threat priorities, and flagging IFF spoofers.

**Commander** reads the intel brief and decides the single next tactical action: `scan_airspace`, `launch_abm`, `engage_machine_gun`, `hold_fire`, or `submit_report`.

## Tasks

| Task | Difficulty | Contacts | Max Steps |
|------|------------|----------|-----------|
| task_easy | easy | 3 | 10 |
| task_medium | medium | 5 + 1 spoofer | 18 |
| task_hard | hard | 8 + 2 spoofers | 25 |

An episode is solved when `partial_score >= 0.80`.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

## Training

```bash
python train.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --episodes 300 \
  --scanner-steps 500 \
  --commander-sft-steps 200 \
  --commander-rl-steps 800
```

Quick test run:

```bash
python train.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --episodes 50 \
  --scanner-steps 50 \
  --commander-sft-steps 20 \
  --commander-rl-steps 50
```

Skip data generation if datasets already exist:

```bash
python train.py --skip-data-gen --scanner-steps 500 --commander-rl-steps 800
```

Online RL after offline training:

```bash
python train.py --online-episodes 200
```

## Inference

```bash
SCANNER_MODEL_PATH=./checkpoints/scanner/scanner_final \
COMMANDER_MODEL_PATH=./checkpoints/commander/commander_final \
python inference.py
```

Zero-shot with base model:

```bash
MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct python inference.py
```

Rule-based baseline:

```bash
MODEL_NAME=rule-agent python inference.py
```

## Docker

```bash
docker build -t defense-ai .
docker run -p 7860:7860 defense-ai
docker run defense-ai python train.py --model Qwen/Qwen2.5-0.5B-Instruct --episodes 50
```

## Project Structure

```
defense-ai-dual-agent/
├── train.py
├── inference.py
├── agent.py
├── models.py
├── requirements.txt
├── Dockerfile
├── start.sh
├── .env.example
├── dual_agent/
│   ├── agents.py
│   ├── prompts.py
│   ├── rewards.py
│   ├── dataset_builder.py
│   ├── train_scanner.py
│   ├── train_commander.py
│   └── train_online.py
├── defense_env/
│   └── environment.py
├── tests/
│   ├── test_rewards.py
│   ├── test_agents.py
│   ├── test_prompts.py
│   └── test_dataset_builder.py
├── data/
└── checkpoints/
```

## Tests

```bash
pytest tests/ -v
```

## Reward Design

| Action | Condition | Reward |
|--------|-----------|--------|
| scan_airspace | unscanned contact | +0.30 |
| launch_abm | confirmed missile | +0.40 |
| engage_machine_gun | confirmed enemy jet | +0.40 |
| hold_fire | confirmed friendly | +0.20 |
| submit_report | all threats handled | +0.99 |
| any engagement | before scanning | -0.20 |
| wrong weapon | wrong target type | -0.15 to -0.30 |
| submit_report | threats remaining | -0.50 |
