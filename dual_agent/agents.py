"""
Dual-Agent Inference Pipeline
==============================
Loads two fine-tuned Qwen models and runs them as a pipeline:

  Scanner  (Qwen) → reads raw radar → produces structured intel brief
  Commander(Qwen) → reads intel brief → decides next DefenseAction

Usage:
  from dual_agent.agents import DualAgentPipeline
  pipeline = DualAgentPipeline(
      scanner_model_path="./checkpoints/scanner_final",
      commander_model_path="./checkpoints/commander_final",
  )
  action = pipeline.act(obs_dict)
"""

import json
import re
import sys
import os
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dual_agent.prompts import build_scanner_prompt, build_commander_prompt

# Default base model if checkpoints not available
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class ScannerAgent:
    """
    Radar Intelligence Officer — classifies radar contacts into structured intel.
    Wraps a Qwen model (or HF pipeline) fine-tuned with TRL.
    """

    def __init__(self, model_path: str, device: str = "auto", use_vllm: bool = False):
        self.model_path = model_path
        self.device = device
        self.use_vllm = use_vllm
        self._pipeline = None
        self._tokenizer = None
        self._model = None

    def load(self):
        """Lazy-load the model."""
        print(f"[Scanner] Loading model from {self.model_path}...")
        if self.use_vllm:
            self._load_vllm()
        else:
            self._load_hf()
        print(f"[Scanner] Model loaded.")

    def _load_hf(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        import torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
        )
        self._pipeline = pipeline(
            "text-generation",
            model=self._model,
            tokenizer=self._tokenizer,
            max_new_tokens=512,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    def _load_vllm(self):
        from vllm import LLM, SamplingParams
        self._model = LLM(model=self.model_path, dtype="bfloat16")
        self._sampling = SamplingParams(temperature=0.0, max_tokens=512)

    def analyse(self, obs: dict) -> dict:
        """
        Run scanner inference on a raw observation.
        Returns parsed intel brief dict.
        """
        messages = build_scanner_prompt(obs)

        if self.use_vllm:
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            outputs = self._model.generate([prompt], self._sampling)
            text = outputs[0].outputs[0].text
        else:
            output = self._pipeline(
                messages,
                return_full_text=False,
            )
            text = output[0]["generated_text"]

        return _parse_json_response(text, fallback=_fallback_intel(obs))


class CommanderAgent:
    """
    Air Defense Commander — decides the next tactical action from intel brief.
    Wraps a Qwen model fine-tuned with TRL.
    """

    def __init__(self, model_path: str, device: str = "auto", use_vllm: bool = False):
        self.model_path = model_path
        self.device = device
        self.use_vllm = use_vllm
        self._pipeline = None
        self._tokenizer = None
        self._model = None

    def load(self):
        print(f"[Commander] Loading model from {self.model_path}...")
        if self.use_vllm:
            self._load_vllm()
        else:
            self._load_hf()
        print(f"[Commander] Model loaded.")

    def _load_hf(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        import torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
        )
        self._pipeline = pipeline(
            "text-generation",
            model=self._model,
            tokenizer=self._tokenizer,
            max_new_tokens=512,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    def _load_vllm(self):
        from vllm import LLM, SamplingParams
        self._model = LLM(model=self.model_path, dtype="bfloat16")
        self._sampling = SamplingParams(temperature=0.0, max_tokens=512)

    def decide(self, intel_brief: dict, obs: dict, action_history: list, last_reward: float) -> dict:
        """
        Decide next action given intel brief.
        Returns a DefenseAction-compatible dict.
        """
        messages = build_commander_prompt(intel_brief, obs, action_history, last_reward)

        if self.use_vllm:
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            outputs = self._model.generate([prompt], self._sampling)
            text = outputs[0].outputs[0].text
        else:
            output = self._pipeline(
                messages,
                return_full_text=False,
            )
            text = output[0]["generated_text"]

        return _parse_json_response(text, fallback={"action_type": "scan_airspace", "target_id": None})


class DualAgentPipeline:
    """
    Full dual-agent pipeline combining Scanner + Commander.

    scanner_model_path  : path to fine-tuned Scanner Qwen checkpoint
    commander_model_path: path to fine-tuned Commander Qwen checkpoint

    If a path doesn't exist, falls back to the base Qwen model.
    """

    def __init__(
        self,
        scanner_model_path: str = DEFAULT_BASE_MODEL,
        commander_model_path: str = DEFAULT_BASE_MODEL,
        device: str = "auto",
        use_vllm: bool = False,
    ):
        self.scanner = ScannerAgent(
            model_path=scanner_model_path,
            device=device,
            use_vllm=use_vllm,
        )
        self.commander = CommanderAgent(
            model_path=commander_model_path,
            device=device,
            use_vllm=use_vllm,
        )
        self._action_history: list[str] = []
        self._last_reward: float = 0.0
        self._last_intel: dict = {}

    def load(self):
        """Load both models."""
        self.scanner.load()
        self.commander.load()

    def reset(self):
        """Reset episode state."""
        self._action_history = []
        self._last_reward = 0.0
        self._last_intel = {}

    def act(self, obs: dict) -> dict:
        """
        Full pipeline: obs → Scanner → intel brief → Commander → action.
        Returns DefenseAction dict.
        """
        # Step 1: Scanner analyses radar
        intel_brief = self.scanner.analyse(obs)
        self._last_intel = intel_brief

        # Step 2: Commander decides action
        action = self.commander.decide(
            intel_brief=intel_brief,
            obs=obs,
            action_history=self._action_history,
            last_reward=self._last_reward,
        )

        # Step 3: Log the action
        action_str = action.get("action_type", "unknown")
        if action.get("target_id"):
            action_str += f":{action['target_id']}"
        self._action_history.append(
            f"Step {obs.get('steps_taken', '?')}: {action_str}"
        )

        return action

    def update_reward(self, reward: float):
        """Call after each env.step() to pass reward signal to history."""
        self._last_reward = reward
        if self._action_history:
            self._action_history[-1] += f" → r={reward:+.3f}"

    @property
    def last_intel(self) -> dict:
        return self._last_intel


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _parse_json_response(text: str, fallback: dict) -> dict:
    """
    Extract JSON from model output. Handles markdown fences and stray text.
    """
    text = text.strip()
    # Strip markdown code fences
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("{"):
                text = part
                break
    # Find the first {...} block
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return fallback


def _fallback_intel(obs: dict) -> dict:
    """
    Rule-based fallback intel when scanner model fails.
    Identifies unscanned contacts and recommends scanning them first.
    """
    contacts = obs.get("radar_contacts", [])
    scan_targets = [
        c["target_id"] for c in contacts if not c.get("scanned", False)
    ]
    return {
        "intel_summary": "Fallback rule-based analysis. Scan unidentified contacts.",
        "classified_contacts": [],
        "scan_targets": scan_targets,
        "missile_targets": [],
        "jet_targets": [],
        "friendly_targets": [],
        "spoofer_suspects": [],
    }
