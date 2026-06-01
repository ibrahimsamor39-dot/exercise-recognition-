from __future__ import annotations

from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import ExerciseInfo, FrameAnalyzeRequest, FrameAnalyzeResponse, ResetSessionRequest
from app.services.exercise_analyzer import ExerciseAPIAnalyzer

app = FastAPI(
    title="BeForma Exercise Recognition API",
    version="1.0.0",
    description=(
        "API-ready version of BeForma exercise recognition for Flutter/mobile integration. "
        "Use guided mode with selected_exercise for best accuracy and lowest confusion."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer = ExerciseAPIAnalyzer()


@app.on_event("shutdown")
def shutdown_event() -> None:
    analyzer.close()


@app.get("/")
def root() -> dict:
    return {
        "service": "BeForma Exercise Recognition API",
        "status": "ok",
        "docs": "/docs",
        "recommended_mobile_mode": "guided",
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "active_sessions": analyzer.get_session_count(),
        "supported_exercises": analyzer.supported_exercises,
    }


@app.get("/api/v1/exercises", response_model=List[ExerciseInfo])
def get_exercises() -> List[ExerciseInfo]:
    exercises = []
    for key, cfg in analyzer.config["exercises"].items():
        exercises.append(
            ExerciseInfo(
                key=key,
                display_name=cfg.get("display_name", key),
                tips=cfg.get("tips", []),
            )
        )
    return exercises


@app.post("/api/v1/analyze-frame", response_model=FrameAnalyzeResponse)
def analyze_frame(payload: FrameAnalyzeRequest) -> FrameAnalyzeResponse:
    try:
        result = analyzer.analyze_frame(
            session_id=payload.session_id,
            image_base64=payload.image_base64,
            selected_exercise=payload.selected_exercise,
            mode=payload.mode,
            return_annotated=payload.return_annotated,
        )
        return FrameAnalyzeResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal analysis error: {exc}") from exc


@app.post("/api/v1/reset-session")
def reset_session(payload: ResetSessionRequest) -> dict:
    existed = analyzer.reset_session(payload.session_id)
    return {"ok": True, "session_id": payload.session_id, "existed": existed}


@app.post("/api/v1/cleanup-sessions")
def cleanup_sessions() -> dict:
    removed = analyzer.cleanup_old_sessions()
    return {"ok": True, "removed": removed, "active_sessions": analyzer.get_session_count()}
