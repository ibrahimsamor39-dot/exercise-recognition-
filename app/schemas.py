from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class FrameAnalyzeRequest(BaseModel):
    """Single-frame request from the mobile app."""

    session_id: str = Field(..., description="Stable ID per workout/session/user device.")
    image_base64: str = Field(..., description="JPEG/PNG frame encoded as base64. Data URL prefix is allowed.")
    selected_exercise: Optional[str] = Field(
        default=None,
        description="Exercise selected in Flutter UI. Strongly recommended to reduce exercise confusion.",
    )
    mode: str = Field(default="guided", description="guided or auto. guided is recommended for mobile.")
    return_annotated: bool = Field(default=False, description="Return annotated image as base64.")


class ResetSessionRequest(BaseModel):
    session_id: str


class ExerciseInfo(BaseModel):
    key: str
    display_name: str
    tips: List[str]


class FrameAnalyzeResponse(BaseModel):
    session_id: str
    ok: bool
    message: str
    mode: str
    exercise: str
    display_name: str
    reps: int
    hold_seconds: float
    quality: int
    confidence: float
    view: Optional[str] = None
    side: Optional[str] = None
    tips: List[str]
    counted: bool
    pose_detected: bool
    confusion_warning: Optional[str] = None
    top_scores: Dict[str, float]
    annotated_image_base64: Optional[str] = None
