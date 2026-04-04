from __future__ import annotations

"""
server/app.py — FastAPI server exposing the OpenEnv HTTP API.

Endpoints
---------
POST /reset   — Reset (or start) an episode.
POST /step    — Submit one action.
GET  /state   — Return current state snapshot.
GET  /health  — Liveness check.
GET  /ui      — Dashboard page.
"""

import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from server.support_env import SupportOpsEnv

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Support-Ops OpenEnv",
    description="Customer support operations environment for OpenEnv benchmarks.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_env: Optional[SupportOpsEnv] = None

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task: Optional[str] = "ticket-classify"
    ticket_id: Optional[str] = None
    seed: Optional[int] = None


class StepRequest(BaseModel):
    action: Dict[str, Any]


class ObservationResponse(BaseModel):
    ticket_id: str
    subject: str
    body: str
    task: str
    step: int
    last_feedback: Optional[str] = None


class ResetResponse(BaseModel):
    observation: ObservationResponse


class StepResponse(BaseModel):
    observation: ObservationResponse
    reward: float
    done: bool
    info: Dict[str, Any]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "message": "Support-Ops OpenEnv is running",
        "endpoints": {
            "health": "/health",
            "reset": "/reset",
            "step": "/step",
            "state": "/state",
            "ui": "/ui"
        }
    }
@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/reset", response_model=ResetResponse)
def reset(body: ResetRequest = ResetRequest()) -> ResetResponse:
    global _env
    task = (body.task or "ticket-classify").strip()
    _env = SupportOpsEnv(task=task, seed=body.seed)
    obs = _env.reset(ticket_id=body.ticket_id)
    return ResetResponse(
        observation=ObservationResponse(
            ticket_id=obs.ticket_id,
            subject=obs.subject,
            body=obs.body,
            task=obs.task,
            step=obs.step,
            last_feedback=obs.last_feedback,
        )
    )


@app.post("/step", response_model=StepResponse)
def step(body: StepRequest) -> StepResponse:
    global _env
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset before /step")
    try:
        result = _env.step(body.action)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    obs = result.observation
    return StepResponse(
        observation=ObservationResponse(
            ticket_id=obs.ticket_id,
            subject=obs.subject,
            body=obs.body,
            task=obs.task,
            step=obs.step,
            last_feedback=obs.last_feedback,
        ),
        reward=result.reward,
        done=result.done,
        info=result.info,
    )


@app.get("/state")
def state() -> Dict[str, Any]:
    global _env
    if _env is None:
        return {"status": "no_episode", "task": None, "step": 0, "done": False}
    return _env.state()


@app.get("/ui")
def dashboard():
    return FileResponse("server/dashboard.html")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import uvicorn
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("server.app:app", host="0.0.0.0", port=port, reload=False)


if __name__ == "__main__":
    main()
