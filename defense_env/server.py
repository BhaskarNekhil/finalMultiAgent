"""
defense_env/server.py — FastAPI Server for Defense-AI Environment
=================================================================
Provides REST API endpoints for the DefenseEnvironment.

Endpoints:
  POST /reset    — Reset environment with task_id
  POST /step     — Execute action, return observation
  GET  /health   — Health check

Usage:
  uvicorn defense_env.server:app --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from defense_env.environment import DefenseEnvironment, TASK_REGISTRY


# ─── Request/Response Models ─────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: str = Field(default="task_easy", description="Task to reset: task_easy, task_medium, task_hard")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")


class ResetResponse(BaseModel):
    observation: Dict[str, Any]
    task_id: str
    max_steps: int
    max_reward: float


class StepRequest(BaseModel):
    action_type: str = Field(..., description="Action: scan_airspace, launch_abm, engage_machine_gun, hold_fire, submit_report")
    target_id: Optional[str] = Field(default=None, description="Target ID for the action")


class StepResponse(BaseModel):
    observation: Dict[str, Any]
    reward: float
    done: bool
    message: Optional[str] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    available_tasks: list[str]


# ─── App State ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Defense-AI Dual-Agent",
    description="Air-defense RL environment with dual-agent (Scanner + Commander) training",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global environment instance
_env: Optional[DefenseEnvironment] = None


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        available_tasks=list(TASK_REGISTRY.keys())
    )


@app.post("/reset", response_model=ResetResponse)
async def reset(request: ResetRequest):
    """Reset the environment to initial state."""
    global _env
    
    try:
        _env = DefenseEnvironment(task_id=request.task_id, seed=request.seed)
        obs = _env.reset()
        
        return ResetResponse(
            observation=obs.model_dump() if hasattr(obs, 'model_dump') else _observation_to_dict(obs),
            task_id=request.task_id,
            max_steps=_env._task["max_steps"],
            max_reward=_env._task["max_reward"],
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/step", response_model=StepResponse)
async def step(request: StepRequest):
    """Execute an action in the environment."""
    global _env
    
    if _env is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")
    
    try:
        from models import DefenseAction
        action = DefenseAction(
            action_type=request.action_type,
            target_id=request.target_id
        )
        obs = _env.step(action)
        
        return StepResponse(
            observation=obs.model_dump() if hasattr(obs, 'model_dump') else _observation_to_dict(obs),
            reward=obs.reward,
            done=obs.done,
            message=obs.feedback,
            error=obs.action_error,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _observation_to_dict(obs) -> Dict[str, Any]:
    """Convert DefenseObservation to dict for JSON serialization."""
    return {
        "task_id": obs.task_id,
        "difficulty": obs.difficulty,
        "task_description": obs.task_description,
        "radar_contacts": [
            {
                "target_id": c.target_id,
                "affiliation": c.affiliation,
                "type": c.type,
                "speed": c.speed,
                "altitude": c.altitude,
                "bearing": c.bearing,
                "iff_code": c.iff_code,
                "scanned": c.scanned,
            }
            for c in obs.radar_contacts
        ],
        "threats_in_scope": obs.threats_in_scope,
        "engaged_targets": obs.engaged_targets,
        "held_targets": obs.held_targets,
        "steps_taken": obs.steps_taken,
        "max_steps": obs.max_steps,
        "reward": obs.reward,
        "partial_score": obs.partial_score,
        "done": obs.done,
        "feedback": obs.feedback,
        "action_error": obs.action_error,
    }


# ─── Run locally ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)