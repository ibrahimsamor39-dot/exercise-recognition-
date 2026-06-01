from __future__ import annotations

import base64
import re
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from app.core.beforma_exercise_ai_enhanced import (
    ExerciseClassifier,
    FeedbackEngine,
    LandmarkSmoother,
    PoseFeatureExtractor,
    RepCounter,
    ensure_config,
    mp_drawing,
    mp_pose,
    to_np,
)

DATA_URL_RE = re.compile(r"^data:image/[^;]+;base64,", re.IGNORECASE)

# Exercises that are commonly confused. Used only for safer warnings, not for blocking a valid selected exercise.
CONFUSION_GROUPS = [
    {"squat", "lunges"},
    {"shoulder_press", "lateral_raise", "jumping_jack"},
    {"push_up", "plank", "tricep_dip", "sit_up"},
]


@dataclass
class SessionState:
    session_id: str
    config: Dict
    extractor: PoseFeatureExtractor
    smoother: LandmarkSmoother
    classifier: ExerciseClassifier
    feedback: FeedbackEngine
    counter: RepCounter
    auto_buffer: Deque[str] = field(default_factory=lambda: deque(maxlen=10))
    created_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)


class ExerciseAPIAnalyzer:
    """Reusable service for frame-by-frame exercise analysis.

    Mobile recommendation:
    - Use mode='guided' and send selected_exercise from Flutter.
    - The API will keep counting only that exercise and use auto scores for confidence/warnings.
    """

    def __init__(self) -> None:
        self.config = ensure_config()
        self.supported_exercises = list(self.config["exercises"].keys())
        self._sessions: Dict[str, SessionState] = {}
        self._pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,  # faster and lighter for Railway/mobile API workloads
            enable_segmentation=False,
            smooth_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self._lock = threading.Lock()

        g = self.config.setdefault("global", {})
        # Additional API-level gates to reduce exercise switching/confusion.
        g.setdefault("auto_margin_threshold", 0.12)
        g.setdefault("guided_min_selected_score", 0.28)
        g.setdefault("guided_warning_margin", 0.18)
        g.setdefault("max_sessions", 250)
        g.setdefault("session_ttl_seconds", 60 * 60)

    def close(self) -> None:
        try:
            self._pose.close()
        except Exception:
            pass

    def reset_session(self, session_id: str) -> bool:
        with self._lock:
            existed = session_id in self._sessions
            self._sessions.pop(session_id, None)
            return existed

    def cleanup_old_sessions(self) -> int:
        ttl = float(self.config["global"].get("session_ttl_seconds", 3600))
        now = time.time()
        removed = 0
        with self._lock:
            for sid in list(self._sessions.keys()):
                if now - self._sessions[sid].last_seen > ttl:
                    self._sessions.pop(sid, None)
                    removed += 1
        return removed

    def get_session_count(self) -> int:
        return len(self._sessions)

    def get_or_create_session(self, session_id: str) -> SessionState:
        self.cleanup_old_sessions()
        with self._lock:
            state = self._sessions.get(session_id)
            if state is not None:
                state.last_seen = time.time()
                return state

            max_sessions = int(self.config["global"].get("max_sessions", 250))
            if len(self._sessions) >= max_sessions:
                # Remove the least recently used session.
                oldest = min(self._sessions.items(), key=lambda kv: kv[1].last_seen)[0]
                self._sessions.pop(oldest, None)

            gcfg = self.config["global"]
            state = SessionState(
                session_id=session_id,
                config=self.config,
                extractor=PoseFeatureExtractor(min_visibility=gcfg.get("min_visibility", 0.55)),
                smoother=LandmarkSmoother(alpha=gcfg.get("ema_alpha", 0.35)),
                classifier=ExerciseClassifier(self.config, history_size=gcfg.get("history_size", 24)),
                feedback=FeedbackEngine(self.config),
                counter=RepCounter(self.config),
            )
            self._sessions[session_id] = state
            return state

    @staticmethod
    def _decode_image(image_base64: str) -> np.ndarray:
        clean = DATA_URL_RE.sub("", image_base64.strip())
        raw = base64.b64decode(clean, validate=False)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid image_base64. Could not decode image.")
        return frame

    @staticmethod
    def _encode_image(frame: np.ndarray) -> str:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            return ""
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    @staticmethod
    def _sorted_scores(scores: Dict[str, float], limit: int = 5) -> Dict[str, float]:
        items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
        return {k: round(float(v), 4) for k, v in items}

    @staticmethod
    def _same_confusion_group(a: str, b: str) -> bool:
        return any(a in group and b in group for group in CONFUSION_GROUPS)

    def _robust_auto_label(self, state: SessionState, scores: Dict[str, float]) -> Tuple[str, float, Optional[str]]:
        """Pick auto label only when confidence and margin are strong and temporally stable."""
        if not scores:
            return "unknown", 0.0, "No scores produced."

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_label, best_score = ranked[0]
        second_label, second_score = ranked[1] if len(ranked) > 1 else ("unknown", 0.0)

        unknown_thr = float(self.config["global"].get("unknown_score_threshold", 0.55))
        margin_thr = float(self.config["global"].get("auto_margin_threshold", 0.12))
        margin = float(best_score - second_score)

        if best_score < unknown_thr:
            state.auto_buffer.append("unknown")
            return "unknown", float(best_score), "Low confidence."

        if margin < margin_thr:
            state.auto_buffer.append("unknown")
            return "unknown", float(best_score), f"Ambiguous between {best_label} and {second_label}."

        state.auto_buffer.append(best_label)
        stable_label, stable_count = Counter(state.auto_buffer).most_common(1)[0]
        required = int(self.config["global"].get("min_class_stability_frames", 8))
        if stable_count < min(required, state.auto_buffer.maxlen or required):
            return "unknown", float(best_score), "Waiting for stable movement classification."

        return stable_label, float(scores.get(stable_label, best_score)), None

    def _guided_label(
        self,
        selected_exercise: str,
        scores: Dict[str, float],
    ) -> Tuple[str, float, Optional[str]]:
        selected_score = float(scores.get(selected_exercise, 0.0))
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_label, best_score = ranked[0] if ranked else ("unknown", 0.0)

        min_selected = float(self.config["global"].get("guided_min_selected_score", 0.28))
        warning_margin = float(self.config["global"].get("guided_warning_margin", 0.18))

        warning = None
        if selected_score < min_selected:
            warning = f"Selected exercise score is low ({selected_score:.2f}). Check camera angle/full body visibility."
        elif best_label != selected_exercise and (best_score - selected_score) > warning_margin:
            if self._same_confusion_group(selected_exercise, best_label):
                warning = f"Movement looks close to {best_label}; guided mode kept counting {selected_exercise}."
            else:
                warning = f"Auto classifier thinks this may be {best_label}; guided mode kept selected exercise."

        # Guided mode intentionally locks the workout to the user-selected exercise.
        return selected_exercise, selected_score, warning

    def analyze_frame(
        self,
        *,
        session_id: str,
        image_base64: str,
        selected_exercise: Optional[str] = None,
        mode: str = "guided",
        return_annotated: bool = False,
    ) -> Dict:
        if mode not in {"guided", "auto"}:
            mode = "guided"

        if selected_exercise and selected_exercise not in self.supported_exercises:
            raise ValueError(f"Unsupported selected_exercise: {selected_exercise}")

        frame = self._decode_image(image_base64)
        state = self.get_or_create_session(session_id)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with self._lock:
            results = self._pose.process(rgb)

        if not results.pose_landmarks:
            return {
                "session_id": session_id,
                "ok": True,
                "message": "No body detected.",
                "mode": mode,
                "exercise": "unknown",
                "display_name": "Unknown",
                "reps": 0,
                "hold_seconds": round(state.counter.plank_hold_seconds, 2),
                "quality": 0,
                "confidence": 0.0,
                "view": None,
                "side": None,
                "tips": ["Make sure your full body is visible in the frame."],
                "counted": False,
                "pose_detected": False,
                "confusion_warning": None,
                "top_scores": {},
                "annotated_image_base64": self._encode_image(frame) if return_annotated else None,
            }

        landmarks_img = to_np(results.pose_landmarks.landmark)
        landmarks = state.smoother.update(landmarks_img)
        features = state.extractor.extract(landmarks)

        if return_annotated:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(255, 150, 0), thickness=2, circle_radius=2),
            )

        if features is None:
            return {
                "session_id": session_id,
                "ok": True,
                "message": "Pose detected but visibility is too low.",
                "mode": mode,
                "exercise": "unknown",
                "display_name": "Unknown",
                "reps": 0,
                "hold_seconds": round(state.counter.plank_hold_seconds, 2),
                "quality": 0,
                "confidence": 0.0,
                "view": None,
                "side": None,
                "tips": ["Improve lighting and keep your full body inside the camera frame."],
                "counted": False,
                "pose_detected": True,
                "confusion_warning": None,
                "top_scores": {},
                "annotated_image_base64": self._encode_image(frame) if return_annotated else None,
            }

        _raw_label, _raw_score, scores = state.classifier.update(features)

        confusion_warning: Optional[str]
        if mode == "guided" and selected_exercise:
            exercise, confidence, confusion_warning = self._guided_label(selected_exercise, scores)
        else:
            exercise, confidence, confusion_warning = self._robust_auto_label(state, scores)

        quality, tips = state.feedback.analyze(exercise, features)
        counted = state.counter.update(exercise, features, quality)

        display_name = self.config["exercises"].get(exercise, {}).get("display_name", "Unknown")
        reps = state.counter.counts.get(exercise, 0) if exercise != "unknown" else 0
        hold = state.counter.plank_hold_seconds if exercise == "plank" else 0.0

        return {
            "session_id": session_id,
            "ok": True,
            "message": "Frame analyzed successfully.",
            "mode": mode,
            "exercise": exercise,
            "display_name": display_name,
            "reps": int(reps),
            "hold_seconds": round(float(hold), 2),
            "quality": int(quality),
            "confidence": round(float(confidence), 4),
            "view": str(features.get("view")),
            "side": str(features.get("best_side")),
            "tips": tips,
            "counted": bool(counted),
            "pose_detected": True,
            "confusion_warning": confusion_warning,
            "top_scores": self._sorted_scores(scores),
            "annotated_image_base64": self._encode_image(frame) if return_annotated else None,
        }
