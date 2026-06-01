"""
BeForma Exercise AI — Enhanced v2
Supports 10 exercises, manual/auto mode, quality gating, rep counting,
plank hold timer, uncertain sequence logging, and English UI.

Usage:
    python beforma_exercise_ai_enhanced.py              # webcam
    python beforma_exercise_ai_enhanced.py demo.mp4    # video file

Keyboard:
    Q  = quit
    S  = save frame
    A  = auto-detect mode
    1  = squat          6  = lateral raise
    2  = push-up        7  = plank
    3  = bicep curl     8  = lunges
    4  = shoulder press 9  = sit-up
    5  = jumping jack   0  = tricep dip
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CONFIG_PATH = Path(__file__).with_name("beforma_exercise_config.json")

DEFAULT_CONFIG: Dict = {
    "global": {
        "min_visibility": 0.55,
        "min_pose_presence": 0.55,
        "min_class_stability_frames": 8,
        "history_size": 24,
        "quality_count_threshold": 70,
        "unknown_score_threshold": 0.55,
        "ema_alpha": 0.35,
        "save_uncertain_sequences": True,
        "uncertain_dir": "captured_uncertain_sequences",
    },
    "exercises": {
        "squat": {
            "display_name": "Squat",
            "rep_logic": {
                "down_knee_angle": 105,
                "up_knee_angle": 155,
                "min_depth_delta": 0.06,
                "max_knee_collapse_ratio": 0.85,
                "max_torso_lean_deg": 45,
            },
            "tips": [
                "Go slightly deeper while keeping your back straight.",
                "Push your knees outward and avoid letting them collapse inward.",
                "Keep your core tight and balance your weight through the mid-foot.",
            ],
        },
        "push_up": {
            "display_name": "Push-Up",
            "rep_logic": {
                "down_elbow_angle": 90,
                "up_elbow_angle": 155,
                "max_body_line_error": 0.08,
                "min_chest_drop": 0.04,
            },
            "tips": [
                "Keep your body in one straight line from head to heel.",
                "Lower your chest enough before pushing back up.",
                "Keep your elbows at a comfortable angle, not too wide.",
            ],
        },
        "bicep_curl": {
            "display_name": "Bicep Curl",
            "rep_logic": {
                "top_elbow_angle": 55,
                "bottom_elbow_angle": 150,
                "max_upper_arm_drift": 0.08,
            },
            "tips": [
                "Keep your upper arm pinned to your side throughout.",
                "Do not use momentum from your back or shoulder.",
                "Complete the full range of motion on every rep.",
            ],
        },
        "shoulder_press": {
            "display_name": "Shoulder Press",
            "rep_logic": {
                "bottom_elbow_angle": 95,
                "top_elbow_angle": 160,
                "min_wrist_above_shoulder": 0.02,
                "max_spine_lean_deg": 25,
            },
            "tips": [
                "Avoid excessive lower-back arch — brace your core.",
                "Press the weight directly overhead in a stable path.",
                "Fully extend your arms without locking your elbows hard.",
            ],
        },
        "jumping_jack": {
            "display_name": "Jumping Jack",
            "rep_logic": {
                "feet_apart_ratio": 1.6,
                "feet_together_ratio": 1.1,
                "hands_overhead_margin": 0.03,
            },
            "tips": [
                "Open your feet wider at the top of the movement.",
                "Raise both hands clearly above your head.",
                "Keep a steady rhythm rather than rushing unevenly.",
            ],
        },
        "lateral_raise": {
            "display_name": "Lateral Raise",
            "rep_logic": {
                "top_wrist_to_shoulder_margin": 0.05,
                "bottom_arm_down_margin": 0.10,
                "max_torso_sway": 0.06,
            },
            "tips": [
                "Raise your arms only to shoulder height — no higher.",
                "Minimize torso sway and use an appropriate weight.",
                "Maintain a slight bend in the elbow throughout the movement.",
            ],
        },
        "plank": {
            "display_name": "Plank",
            "rep_logic": {
                "max_body_line_error": 0.07,
                "max_hip_sag_ratio": 0.10,
                "max_hip_pike_ratio": 0.08,
                "min_hold_seconds": 5,
            },
            "tips": [
                "Align your body in one straight line from head to heels.",
                "Squeeze your glutes and keep your hips from sagging or piking.",
                "Look at the floor to keep your neck in a neutral position.",
            ],
        },
        "lunges": {
            "display_name": "Lunges",
            "rep_logic": {
                "down_front_knee_angle": 100,
                "up_knee_angle": 160,
                "max_torso_lean_deg": 20,
            },
            "tips": [
                "Lower your back knee toward the floor without touching it.",
                "Keep your front knee directly above your ankle.",
                "Stay upright — avoid leaning forward at the torso.",
            ],
        },
        "sit_up": {
            "display_name": "Sit-Up",
            "rep_logic": {
                "up_hip_angle": 70,
                "down_hip_angle": 140,
                "max_neck_strain_deg": 40,
            },
            "tips": [
                "Curl your torso up smoothly using your core, not your neck.",
                "Lower yourself all the way down before the next rep.",
                "Keep your feet flat on the floor or lightly anchored.",
            ],
        },
        "tricep_dip": {
            "display_name": "Tricep Dip",
            "rep_logic": {
                "down_elbow_angle": 90,
                "up_elbow_angle": 155,
                "max_shoulder_forward_lean": 0.12,
            },
            "tips": [
                "Lower yourself until your elbows reach 90 degrees.",
                "Push straight back up without swinging your body.",
                "Keep your shoulders back — avoid rounding forward.",
            ],
        },
    },
}

# Keyboard map: key char -> exercise key (or 'auto')
KEY_MAP: Dict[str, str] = {
    "a": "auto",
    "1": "squat",
    "2": "push_up",
    "3": "bicep_curl",
    "4": "shoulder_press",
    "5": "jumping_jack",
    "6": "lateral_raise",
    "7": "plank",
    "8": "lunges",
    "9": "sit_up",
    "0": "tricep_dip",
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
POSE_LANDMARK = mp_pose.PoseLandmark


def ensure_config() -> Dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        # Merge any new exercises from DEFAULT_CONFIG that may be missing
        for ex_key, ex_val in DEFAULT_CONFIG["exercises"].items():
            if ex_key not in cfg.get("exercises", {}):
                cfg.setdefault("exercises", {})[ex_key] = ex_val
        return cfg
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(DEFAULT_CONFIG, f, ensure_ascii=False, indent=2)
    return DEFAULT_CONFIG


def to_np(landmarks) -> np.ndarray:
    arr = np.zeros((len(landmarks), 4), dtype=np.float32)
    for i, lm in enumerate(landmarks):
        arr[i] = [lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)]
    return arr


def point(lm: np.ndarray, idx: int) -> np.ndarray:
    return lm[idx, :3]


def vis(lm: np.ndarray, idx: int) -> float:
    return float(lm[idx, 3])


def average_visibility(lm: np.ndarray, indices: List[int]) -> float:
    return float(np.mean([vis(lm, i) for i in indices]))


def safe_norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v) + 1e-8)


def angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    cosine = float(np.dot(ba, bc) / (safe_norm(ba) * safe_norm(bc)))
    return float(np.degrees(np.arccos(float(np.clip(cosine, -1.0, 1.0)))))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def normalize(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def smooth_text(frame, text: str, org: Tuple[int, int], scale: float = 0.7, thickness: int = 2):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Landmark smoothing
# ---------------------------------------------------------------------------
class LandmarkSmoother:
    def __init__(self, alpha: float = 0.35):
        self.alpha = alpha
        self.prev: Optional[np.ndarray] = None

    def update(self, current: np.ndarray) -> np.ndarray:
        if self.prev is None:
            self.prev = current.copy()
            return current
        smoothed = self.alpha * current + (1.0 - self.alpha) * self.prev
        self.prev = smoothed.copy()
        return smoothed


# ---------------------------------------------------------------------------
# Pose feature extractor
# ---------------------------------------------------------------------------
class PoseFeatureExtractor:
    def __init__(self, min_visibility: float = 0.55):
        self.min_visibility = min_visibility

    def _side_indices(self, side: str) -> Dict[str, int]:
        if side == "left":
            return {
                "shoulder": POSE_LANDMARK.LEFT_SHOULDER.value,
                "elbow": POSE_LANDMARK.LEFT_ELBOW.value,
                "wrist": POSE_LANDMARK.LEFT_WRIST.value,
                "hip": POSE_LANDMARK.LEFT_HIP.value,
                "knee": POSE_LANDMARK.LEFT_KNEE.value,
                "ankle": POSE_LANDMARK.LEFT_ANKLE.value,
            }
        return {
            "shoulder": POSE_LANDMARK.RIGHT_SHOULDER.value,
            "elbow": POSE_LANDMARK.RIGHT_ELBOW.value,
            "wrist": POSE_LANDMARK.RIGHT_WRIST.value,
            "hip": POSE_LANDMARK.RIGHT_HIP.value,
            "knee": POSE_LANDMARK.RIGHT_KNEE.value,
            "ankle": POSE_LANDMARK.RIGHT_ANKLE.value,
        }

    def choose_best_side(self, lm: np.ndarray) -> str:
        left_ids = [
            POSE_LANDMARK.LEFT_SHOULDER.value, POSE_LANDMARK.LEFT_ELBOW.value,
            POSE_LANDMARK.LEFT_WRIST.value, POSE_LANDMARK.LEFT_HIP.value,
            POSE_LANDMARK.LEFT_KNEE.value, POSE_LANDMARK.LEFT_ANKLE.value,
        ]
        right_ids = [
            POSE_LANDMARK.RIGHT_SHOULDER.value, POSE_LANDMARK.RIGHT_ELBOW.value,
            POSE_LANDMARK.RIGHT_WRIST.value, POSE_LANDMARK.RIGHT_HIP.value,
            POSE_LANDMARK.RIGHT_KNEE.value, POSE_LANDMARK.RIGHT_ANKLE.value,
        ]
        return "left" if average_visibility(lm, left_ids) >= average_visibility(lm, right_ids) else "right"

    def estimate_view(self, lm: np.ndarray) -> str:
        ls = point(lm, POSE_LANDMARK.LEFT_SHOULDER.value)
        rs = point(lm, POSE_LANDMARK.RIGHT_SHOULDER.value)
        lh = point(lm, POSE_LANDMARK.LEFT_HIP.value)
        rh = point(lm, POSE_LANDMARK.RIGHT_HIP.value)
        front_score = abs(ls[0] - rs[0]) + abs(lh[0] - rh[0])
        side_score = abs(ls[2] - rs[2]) + abs(lh[2] - rh[2])
        if front_score > side_score * 1.8:
            return "front"
        if side_score > front_score * 0.65:
            return "side"
        return "angled"

    def extract(self, lm: np.ndarray) -> Optional[Dict[str, float]]:
        best_side = self.choose_best_side(lm)
        idx = self._side_indices(best_side)
        opp = self._side_indices("right" if best_side == "left" else "left")

        if average_visibility(lm, list(idx.values())) < self.min_visibility:
            return None

        shoulder = point(lm, idx["shoulder"])
        elbow = point(lm, idx["elbow"])
        wrist = point(lm, idx["wrist"])
        hip = point(lm, idx["hip"])
        knee = point(lm, idx["knee"])
        ankle = point(lm, idx["ankle"])

        o_shoulder = point(lm, opp["shoulder"])
        o_elbow = point(lm, opp["elbow"])
        o_wrist = point(lm, opp["wrist"])
        o_hip = point(lm, opp["hip"])
        o_knee = point(lm, opp["knee"])
        o_ankle = point(lm, opp["ankle"])

        shoulder_center = (shoulder + o_shoulder) / 2.0
        hip_center = (hip + o_hip) / 2.0
        ankle_center = (ankle + o_ankle) / 2.0

        torso_len = distance(shoulder_center, hip_center)
        leg_len = distance(hip_center, ankle_center)
        body_scale = max(torso_len + leg_len, 1e-6)

        # Nose for head position (used in sit-up)
        nose = point(lm, POSE_LANDMARK.NOSE.value)

        return {
            "best_side": best_side,
            "view": self.estimate_view(lm),
            "elbow_angle": angle_3d(shoulder, elbow, wrist),
            "knee_angle": angle_3d(hip, knee, ankle),
            "hip_angle": angle_3d(shoulder, hip, knee),
            "torso_lean_deg": angle_3d(
                np.array([hip[0], hip[1] - 0.15, hip[2]]), hip, shoulder
            ),
            "shoulder_to_wrist_y": float(shoulder[1] - wrist[1]),
            "hip_to_shoulder_y": float(hip[1] - shoulder[1]),
            "knee_to_hip_y": float(knee[1] - hip[1]),
            "wrist_to_shoulder_dist": distance(wrist, shoulder) / body_scale,
            "wrist_to_hip_dist": distance(wrist, hip) / body_scale,
            "ankle_gap": distance(ankle, o_ankle) / body_scale,
            "wrist_gap": distance(wrist, o_wrist) / body_scale,
            "shoulder_gap": distance(shoulder, o_shoulder) / body_scale,
            "hip_gap": distance(hip, o_hip) / body_scale,
            "left_knee_angle": (
                angle_3d(o_hip, o_knee, o_ankle)
                if best_side == "right"
                else angle_3d(hip, knee, ankle)
            ),
            "right_knee_angle": (
                angle_3d(hip, knee, ankle)
                if best_side == "right"
                else angle_3d(o_hip, o_knee, o_ankle)
            ),
            "left_elbow_angle": (
                angle_3d(o_shoulder, o_elbow, o_wrist)
                if best_side == "right"
                else angle_3d(shoulder, elbow, wrist)
            ),
            "right_elbow_angle": (
                angle_3d(shoulder, elbow, wrist)
                if best_side == "right"
                else angle_3d(o_shoulder, o_elbow, o_wrist)
            ),
            "spine_line_error": abs(
                (shoulder_center[1] + ankle_center[1]) / 2.0 - hip_center[1]
            ) / max(body_scale, 1e-6),
            "upper_arm_drift": distance(shoulder, elbow) / body_scale,
            "shoulder_center_y": float(shoulder_center[1]),
            "hip_center_y": float(hip_center[1]),
            "ankle_center_y": float(ankle_center[1]),
            "nose_y": float(nose[1]),
            "wrist_above_head": float(
                (shoulder_center[1] - min(wrist[1], o_wrist[1])) > 0.22 * body_scale
            ),
            "body_scale": body_scale,
            "pose_confidence": average_visibility(lm, list(idx.values())),
            # For plank: measure how flat the body is horizontally
            "body_horizontal_ratio": abs(shoulder_center[1] - ankle_center[1]) / max(body_scale, 1e-6),
            # For sit-up: hip angle (torso–hip–knee)
            "sit_hip_angle": angle_3d(shoulder, hip, knee),
            # For lunges: step width
            "step_width": distance(ankle, o_ankle) / body_scale,
        }


# ---------------------------------------------------------------------------
# Exercise classifier (auto-detect scoring)
# ---------------------------------------------------------------------------
class ExerciseClassifier:
    EXERCISE_KEYS = [
        "squat", "push_up", "bicep_curl", "shoulder_press",
        "jumping_jack", "lateral_raise",
        "plank", "lunges", "sit_up", "tricep_dip",
    ]

    def __init__(self, config: Dict, history_size: int = 24):
        self.config = config
        self.history: Deque[Dict[str, float]] = deque(maxlen=history_size)
        self.label_buffer: Deque[str] = deque(maxlen=max(8, history_size // 2))
        self.last_label = "unknown"

    def update(self, features: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
        self.history.append(features)
        scores = self._score_all()
        label, score = max(scores.items(), key=lambda x: x[1])
        if score < self.config["global"]["unknown_score_threshold"]:
            label = "unknown"
        self.label_buffer.append(label)
        stable = Counter(self.label_buffer).most_common(1)[0][0]
        stable_score = scores.get(stable, 0.0)
        self.last_label = stable
        return stable, max(score, stable_score), scores

    def _delta(self, key: str) -> float:
        if len(self.history) < 2:
            return 0.0
        vals = [h[key] for h in self.history if key in h]
        return float(vals[-1] - vals[0]) if len(vals) >= 2 else 0.0

    def _variance(self, key: str) -> float:
        values = [h[key] for h in self.history if key in h]
        return float(np.var(values)) if len(values) >= 2 else 0.0

    def _score_all(self) -> Dict[str, float]:
        cur = self.history[-1]
        cfg = self.config["exercises"]
        return {
            "squat": self._score_squat(cur, cfg["squat"]["rep_logic"]),
            "push_up": self._score_push_up(cur, cfg["push_up"]["rep_logic"]),
            "bicep_curl": self._score_bicep_curl(cur, cfg["bicep_curl"]["rep_logic"]),
            "shoulder_press": self._score_shoulder_press(cur, cfg["shoulder_press"]["rep_logic"]),
            "jumping_jack": self._score_jumping_jack(cur, cfg["jumping_jack"]["rep_logic"]),
            "lateral_raise": self._score_lateral_raise(cur, cfg["lateral_raise"]["rep_logic"]),
            "plank": self._score_plank(cur, cfg["plank"]["rep_logic"]),
            "lunges": self._score_lunges(cur, cfg["lunges"]["rep_logic"]),
            "sit_up": self._score_sit_up(cur, cfg["sit_up"]["rep_logic"]),
            "tricep_dip": self._score_tricep_dip(cur, cfg["tricep_dip"]["rep_logic"]),
        }

    # --- Original 6 ---

    def _score_squat(self, cur: Dict, logic: Dict) -> float:
        bilateral_knee = (cur["left_knee_angle"] + cur["right_knee_angle"]) / 2.0
        knee_variance = self._variance("left_knee_angle") + self._variance("right_knee_angle")
        ankle_gap_ok = normalize(cur["ankle_gap"], 0.22, 0.45)
        knee_motion = normalize(knee_variance, 60, 1800)
        upright = 1.0 - normalize(cur["torso_lean_deg"], logic["max_torso_lean_deg"], 75)
        arm_neutral = 1.0 - normalize(cur["wrist_gap"], 0.55, 1.5)
        bend = 1.0 - normalize(abs(bilateral_knee - 120), 0, 55)
        return float(np.clip(0.35 * knee_motion + 0.2 * ankle_gap_ok + 0.25 * upright + 0.1 * arm_neutral + 0.1 * bend, 0, 1))

    def _score_push_up(self, cur: Dict, logic: Dict) -> float:
        elbow_motion = normalize(self._variance("elbow_angle"), 50, 1700)
        body_line = 1.0 - normalize(cur["spine_line_error"], logic["max_body_line_error"], 0.18)
        side_bonus = 1.0 if cur["view"] in {"side", "angled"} else 0.55
        floor_like = 1.0 - normalize(cur["hip_to_shoulder_y"], 0.18, 0.35)
        return float(np.clip(0.4 * elbow_motion + 0.3 * body_line + 0.15 * side_bonus + 0.15 * floor_like, 0, 1))

    def _score_bicep_curl(self, cur: Dict, logic: Dict) -> float:
        elbow_motion = normalize(self._variance("elbow_angle"), 80, 1400)
        lower_body_stable = 1.0 - normalize(self._variance("knee_angle"), 10, 150)
        arm_path = normalize(cur["wrist_to_shoulder_dist"], 0.08, 0.45)
        return float(np.clip(0.5 * elbow_motion + 0.25 * lower_body_stable + 0.25 * arm_path, 0, 1))

    def _score_shoulder_press(self, cur: Dict, logic: Dict) -> float:
        overhead = normalize(cur["shoulder_to_wrist_y"], 0.02, 0.25)
        elbow_motion = normalize(self._variance("elbow_angle"), 60, 1500)
        view_bonus = 1.0 if cur["view"] in {"front", "angled"} else 0.7
        return float(np.clip(0.45 * overhead + 0.35 * elbow_motion + 0.2 * view_bonus, 0, 1))

    def _score_jumping_jack(self, cur: Dict, logic: Dict) -> float:
        foot_motion = normalize(self._variance("ankle_gap"), 0.002, 0.05)
        hand_motion = normalize(self._variance("wrist_gap"), 0.005, 0.08)
        overhead = normalize(cur["wrist_above_head"], 0.2, 1.0)
        return float(np.clip(0.4 * foot_motion + 0.35 * hand_motion + 0.25 * overhead, 0, 1))

    def _score_lateral_raise(self, cur: Dict, logic: Dict) -> float:
        arm_symmetry = 1.0 - normalize(abs(cur["left_elbow_angle"] - cur["right_elbow_angle"]), 15, 80)
        arm_height = normalize(cur["wrist_gap"], 0.35, 1.2)
        torso_stable = 1.0 - normalize(cur["spine_line_error"], 0.02, 0.12)
        return float(np.clip(0.35 * arm_symmetry + 0.35 * arm_height + 0.3 * torso_stable, 0, 1))

    # --- New 4 ---

    def _score_plank(self, cur: Dict, logic: Dict) -> float:
        # Body near horizontal, little vertical displacement, low motion
        body_flat = 1.0 - normalize(cur["body_horizontal_ratio"], 0.05, 0.4)
        spine_ok = 1.0 - normalize(cur["spine_line_error"], logic["max_body_line_error"], 0.18)
        motion_low = 1.0 - normalize(self._variance("hip_center_y"), 0.0, 0.002)
        view_bonus = 1.0 if cur["view"] in {"side", "angled"} else 0.6
        return float(np.clip(0.35 * body_flat + 0.3 * spine_ok + 0.2 * motion_low + 0.15 * view_bonus, 0, 1))

    def _score_lunges(self, cur: Dict, logic: Dict) -> float:
        # Asymmetric knee angles (one bent, one straighter), vertical torso
        knee_asymmetry = normalize(
            abs(cur["left_knee_angle"] - cur["right_knee_angle"]), 20, 80
        )
        front_knee_bend = 1.0 - normalize(cur["knee_angle"], 60, logic["down_front_knee_angle"])
        upright = 1.0 - normalize(cur["torso_lean_deg"], logic["max_torso_lean_deg"], 60)
        step_ok = normalize(cur["step_width"], 0.18, 0.55)
        return float(np.clip(0.35 * knee_asymmetry + 0.25 * front_knee_bend + 0.25 * upright + 0.15 * step_ok, 0, 1))

    def _score_sit_up(self, cur: Dict, logic: Dict) -> float:
        # Hip angle changes as torso curls
        hip_motion = normalize(self._variance("sit_hip_angle"), 50, 1200)
        knee_bent = 1.0 - normalize(cur["knee_angle"], 70, 130)
        torso_rise = normalize(abs(self._delta("hip_center_y")), 0.01, 0.15)
        return float(np.clip(0.45 * hip_motion + 0.3 * knee_bent + 0.25 * torso_rise, 0, 1))

    def _score_tricep_dip(self, cur: Dict, logic: Dict) -> float:
        # Elbow motion, arms behind/beside body, low wrist
        elbow_motion = normalize(self._variance("elbow_angle"), 60, 1500)
        wrist_low = 1.0 - normalize(cur["shoulder_to_wrist_y"], -0.1, 0.15)
        body_vertical = 1.0 - normalize(cur["body_horizontal_ratio"], 0.6, 1.0)
        return float(np.clip(0.5 * elbow_motion + 0.25 * wrist_low + 0.25 * body_vertical, 0, 1))


# ---------------------------------------------------------------------------
# Feedback engine
# ---------------------------------------------------------------------------
class FeedbackEngine:
    def __init__(self, config: Dict):
        self.config = config

    def analyze(self, exercise: str, features: Dict[str, float]) -> Tuple[int, List[str]]:
        if exercise == "unknown":
            return 0, ["Make sure your full body is visible in the frame."]

        tips: List[str] = []
        quality = 100
        logic = self.config["exercises"][exercise]["rep_logic"]

        if exercise == "squat":
            mean_knee = (features["left_knee_angle"] + features["right_knee_angle"]) / 2.0
            if mean_knee > logic["down_knee_angle"] + 10:
                tips.append("Go deeper to complete a valid rep.")
                quality -= 18
            if features["torso_lean_deg"] > logic["max_torso_lean_deg"]:
                tips.append("Reduce torso lean and keep your chest up.")
                quality -= 18
            if abs(features["left_knee_angle"] - features["right_knee_angle"]) > 20:
                tips.append("Balance the movement evenly between both legs.")
                quality -= 10

        elif exercise == "push_up":
            if features["spine_line_error"] > logic["max_body_line_error"]:
                tips.append("Brace your core to keep your body in one straight line.")
                quality -= 22
            if features["elbow_angle"] > logic["down_elbow_angle"] + 15:
                tips.append("Lower your chest further to reach the full range.")
                quality -= 16
            if features["view"] == "front":
                tips.append("A side-on camera angle gives more accurate tracking.")
                quality -= 6

        elif exercise == "bicep_curl":
            if features["elbow_angle"] > logic["top_elbow_angle"] + 20:
                tips.append("Curl the weight higher to complete the rep.")
                quality -= 12
            if features["upper_arm_drift"] > logic["max_upper_arm_drift"]:
                tips.append("Keep your upper arm still — do not swing the shoulder.")
                quality -= 16
            if features["spine_line_error"] > 0.06:
                tips.append("Avoid using your back or momentum to lift the weight.")
                quality -= 14

        elif exercise == "shoulder_press":
            if features["elbow_angle"] < logic["top_elbow_angle"] - 12:
                tips.append("Fully extend your arms at the top of the press.")
                quality -= 14
            if features["torso_lean_deg"] > logic["max_spine_lean_deg"]:
                tips.append("Reduce the lower-back arch and brace your core.")
                quality -= 18
            if features["shoulder_to_wrist_y"] < logic["min_wrist_above_shoulder"]:
                tips.append("Press the weight clearly above shoulder height.")
                quality -= 10

        elif exercise == "jumping_jack":
            if features["ankle_gap"] < logic["feet_apart_ratio"] * 0.18:
                tips.append("Open your feet wider at the top of the movement.")
                quality -= 15
            if not features["wrist_above_head"]:
                tips.append("Raise both hands clearly above your head.")
                quality -= 15

        elif exercise == "lateral_raise":
            if features["spine_line_error"] > logic["max_torso_sway"]:
                tips.append("Minimize body sway and use an appropriate weight.")
                quality -= 18
            if features["shoulder_to_wrist_y"] < -logic["top_wrist_to_shoulder_margin"]:
                tips.append("Raise your arms to shoulder level — not higher.")
                quality -= 12

        elif exercise == "plank":
            if features["spine_line_error"] > logic["max_body_line_error"]:
                tips.append("Keep your hips level — neither sagging nor piking.")
                quality -= 25
            if features["body_horizontal_ratio"] > 0.35:
                tips.append("Lower your body closer to horizontal.")
                quality -= 15

        elif exercise == "lunges":
            if features["knee_angle"] > logic["down_front_knee_angle"] + 10:
                tips.append("Step forward further and lower your back knee more.")
                quality -= 18
            if features["torso_lean_deg"] > logic["max_torso_lean_deg"]:
                tips.append("Stay upright — keep your torso vertical.")
                quality -= 16

        elif exercise == "sit_up":
            if features["sit_hip_angle"] > logic["down_hip_angle"] - 10:
                tips.append("Lower all the way back down before the next rep.")
                quality -= 15
            if features["torso_lean_deg"] < 20:
                tips.append("Curl your torso up higher using your core.")
                quality -= 15

        elif exercise == "tricep_dip":
            if features["elbow_angle"] > logic["down_elbow_angle"] + 15:
                tips.append("Lower yourself further until elbows reach ~90 degrees.")
                quality -= 20
            if features["spine_line_error"] > 0.08:
                tips.append("Keep your shoulders back and avoid rounding forward.")
                quality -= 15

        if not tips:
            tips = [self.config["exercises"][exercise]["tips"][0]]
        return max(0, min(100, quality)), tips[:2]


# ---------------------------------------------------------------------------
# Rep counter (plank = hold timer, others = rep counting)
# ---------------------------------------------------------------------------
class RepCounter:
    PLANK_HOLD_EXERCISE = "plank"

    def __init__(self, config: Dict):
        self.config = config
        all_keys = list(config["exercises"].keys())
        self.counts: Dict[str, int] = {k: 0 for k in all_keys}
        self.state: Dict[str, str] = {k: "init" for k in all_keys}
        self.bottom_marks: Dict[str, Optional[float]] = {k: None for k in all_keys}
        self.last_quality = 0
        self.last_counted = False
        # Plank hold tracking
        self.plank_hold_start: Optional[float] = None
        self.plank_hold_seconds: float = 0.0
        self.plank_in_position: bool = False

    def update(self, exercise: str, features: Dict[str, float], quality: int) -> bool:
        self.last_counted = False
        if exercise == "unknown":
            return False

        logic = self.config["exercises"][exercise]["rep_logic"]
        threshold = self.config["global"]["quality_count_threshold"]

        if exercise == self.PLANK_HOLD_EXERCISE:
            self._update_plank(features, quality, logic, threshold)
            return False

        # Rep-based exercises
        if exercise == "squat":
            knee = (features["left_knee_angle"] + features["right_knee_angle"]) / 2.0
            if knee <= logic["down_knee_angle"]:
                self.state[exercise] = "down"
                self.bottom_marks[exercise] = knee
            elif knee >= logic["up_knee_angle"] and self.state[exercise] == "down":
                if quality >= threshold:
                    self.counts[exercise] += 1
                    self.last_counted = True
                self.state[exercise] = "up"

        elif exercise == "push_up":
            elbow = features["elbow_angle"]
            if elbow <= logic["down_elbow_angle"]:
                self.state[exercise] = "down"
            elif elbow >= logic["up_elbow_angle"] and self.state[exercise] == "down":
                if quality >= threshold:
                    self.counts[exercise] += 1
                    self.last_counted = True
                self.state[exercise] = "up"

        elif exercise == "bicep_curl":
            elbow = features["elbow_angle"]
            if elbow >= logic["bottom_elbow_angle"]:
                if self.state[exercise] == "up" and quality >= threshold:
                    self.counts[exercise] += 1
                    self.last_counted = True
                self.state[exercise] = "down"
            elif elbow <= logic["top_elbow_angle"]:
                self.state[exercise] = "up"

        elif exercise == "shoulder_press":
            elbow = features["elbow_angle"]
            if elbow <= logic["bottom_elbow_angle"]:
                self.state[exercise] = "down"
            elif elbow >= logic["top_elbow_angle"] and self.state[exercise] == "down":
                if quality >= threshold:
                    self.counts[exercise] += 1
                    self.last_counted = True
                self.state[exercise] = "up"

        elif exercise == "jumping_jack":
            top_pose = features["ankle_gap"] > 0.32 and bool(features["wrist_above_head"])
            bottom_pose = features["ankle_gap"] < 0.22 and not bool(features["wrist_above_head"])
            if top_pose:
                self.state[exercise] = "top"
            elif bottom_pose and self.state[exercise] == "top":
                if quality >= threshold:
                    self.counts[exercise] += 1
                    self.last_counted = True
                self.state[exercise] = "bottom"

        elif exercise == "lateral_raise":
            top_pose = features["shoulder_to_wrist_y"] > -logic["top_wrist_to_shoulder_margin"]
            bottom_pose = features["wrist_to_hip_dist"] < logic["bottom_arm_down_margin"] + 0.4
            if top_pose:
                self.state[exercise] = "top"
            elif bottom_pose and self.state[exercise] == "top":
                if quality >= threshold:
                    self.counts[exercise] += 1
                    self.last_counted = True
                self.state[exercise] = "bottom"

        elif exercise == "lunges":
            knee = features["knee_angle"]
            if knee <= logic["down_front_knee_angle"]:
                self.state[exercise] = "down"
            elif knee >= logic["up_knee_angle"] and self.state[exercise] == "down":
                if quality >= threshold:
                    self.counts[exercise] += 1
                    self.last_counted = True
                self.state[exercise] = "up"

        elif exercise == "sit_up":
            hip = features["sit_hip_angle"]
            if hip <= logic["up_hip_angle"]:
                self.state[exercise] = "up"
            elif hip >= logic["down_hip_angle"] and self.state[exercise] == "up":
                if quality >= threshold:
                    self.counts[exercise] += 1
                    self.last_counted = True
                self.state[exercise] = "down"

        elif exercise == "tricep_dip":
            elbow = features["elbow_angle"]
            if elbow <= logic["down_elbow_angle"]:
                self.state[exercise] = "down"
            elif elbow >= logic["up_elbow_angle"] and self.state[exercise] == "down":
                if quality >= threshold:
                    self.counts[exercise] += 1
                    self.last_counted = True
                self.state[exercise] = "up"

        self.last_quality = quality
        return self.last_counted

    def _update_plank(self, features: Dict, quality: int, logic: Dict, threshold: int):
        in_position = (
            quality >= threshold
            and features["spine_line_error"] <= logic["max_body_line_error"]
            and features["body_horizontal_ratio"] < 0.4
        )
        now = time.time()
        if in_position:
            if self.plank_hold_start is None:
                self.plank_hold_start = now
            self.plank_hold_seconds = now - self.plank_hold_start
            self.plank_in_position = True
        else:
            self.plank_hold_start = None
            self.plank_in_position = False


# ---------------------------------------------------------------------------
# Uncertain sequence logger
# ---------------------------------------------------------------------------
class UncertainSequenceLogger:
    def __init__(self, enabled: bool, output_dir: str):
        self.enabled = enabled
        self.output_dir = Path(output_dir)
        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sequence: List[Dict[str, float]] = []
        self.max_seq = 32

    def update(self, features: Dict[str, float], label: str, score: float):
        if not self.enabled:
            return
        row = {k: float(v) for k, v in features.items() if isinstance(v, (int, float, np.floating))}
        row["predicted_label"] = label
        row["score"] = float(score)
        self.sequence.append(row)
        if len(self.sequence) > self.max_seq:
            self.sequence.pop(0)

    def dump_if_uncertain(self, score: float, predicted_label: str):
        if not self.enabled:
            return
        if predicted_label != "unknown" and score >= 0.62:
            return
        if len(self.sequence) < self.max_seq:
            return
        ts = int(time.time() * 1000)
        path = self.output_dir / f"uncertain_{ts}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.sequence, f, ensure_ascii=False, indent=2)
        self.sequence.clear()


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
class BeFormaExerciseAI:
    MODE_AUTO = "auto"

    def __init__(self, video_source=0):
        self.config = ensure_config()
        gcfg = self.config["global"]
        self.extractor = PoseFeatureExtractor(min_visibility=gcfg["min_visibility"])
        self.smoother = LandmarkSmoother(alpha=gcfg["ema_alpha"])
        self.classifier = ExerciseClassifier(self.config, history_size=gcfg["history_size"])
        self.feedback = FeedbackEngine(self.config)
        self.counter = RepCounter(self.config)
        self.logger = UncertainSequenceLogger(
            enabled=gcfg["save_uncertain_sequences"],
            output_dir=gcfg["uncertain_dir"],
        )
        self.video_source = video_source
        self.stable_label_frames = 0
        self.current_label = "unknown"
        # Mode / manual selection
        self.mode = self.MODE_AUTO
        self.selected_exercise: Optional[str] = None

    def _handle_key(self, key: int):
        char = chr(key).lower() if 0 <= key <= 127 else ""
        if char not in KEY_MAP:
            return
        target = KEY_MAP[char]
        if target == "auto":
            self.mode = self.MODE_AUTO
            self.selected_exercise = None
        else:
            self.mode = "manual"
            self.selected_exercise = target

    def _mode_label(self) -> str:
        if self.mode == self.MODE_AUTO:
            return "Mode: Auto"
        display = self.config["exercises"].get(self.selected_exercise, {}).get(
            "display_name", self.selected_exercise or "?"
        )
        return f"Mode: Manual - {display}"

    def run(self):
        if isinstance(self.video_source, int):
            cap = cv2.VideoCapture(self.video_source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.video_source)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.video_source}")

        print("Camera opened successfully.")

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            smooth_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        ) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Failed to read frame from camera/video source.")
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(rgb)

                exercise = "unknown"
                quality = 0
                tips = ["Make sure your full body is visible in the frame."]
                score = 0.0

                if results.pose_landmarks:
                    landmarks_img = to_np(results.pose_landmarks.landmark)
                    landmarks = self.smoother.update(landmarks_img)
                    features = self.extractor.extract(landmarks)

                    mp_drawing.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        mp_drawing.DrawingSpec(color=(255, 150, 0), thickness=2, circle_radius=2),
                    )

                    if features is not None:
                        predicted, score, scores = self.classifier.update(features)

                        # Determine active exercise based on mode
                        if self.mode == self.MODE_AUTO:
                            if predicted == self.current_label:
                                self.stable_label_frames += 1
                            else:
                                self.current_label = predicted
                                self.stable_label_frames = 1
                            stability_ok = (
                                self.stable_label_frames
                                >= self.config["global"]["min_class_stability_frames"]
                            )
                            exercise = self.current_label if stability_ok else "unknown"
                        else:
                            # Manual mode: bypass classifier
                            exercise = self.selected_exercise or "unknown"
                            # Use classifier score for the selected exercise
                            score = scores.get(exercise, 0.0)

                        quality, tips = self.feedback.analyze(exercise, features)
                        self.counter.update(exercise, features, quality)
                        self.logger.update(features, exercise, score)
                        self.logger.dump_if_uncertain(score, exercise)

                        display_name = self.config["exercises"].get(exercise, {}).get(
                            "display_name", "Unknown"
                        )

                        # Build on-screen info
                        if exercise == "plank":
                            hold_s = self.counter.plank_hold_seconds
                            status = "Holding" if self.counter.plank_in_position else "Not in position"
                            info = [
                                f"Exercise: {display_name}",
                                f"Hold: {hold_s:.1f}s  [{status}]",
                                f"Quality: {quality}/100",
                                f"View: {features['view']} | Side: {features['best_side']}",
                                f"Confidence: {score:.2f}",
                            ]
                        else:
                            reps = self.counter.counts.get(exercise, 0)
                            info = [
                                f"Exercise: {display_name}",
                                f"Reps: {reps}",
                                f"Quality: {quality}/100",
                                f"View: {features['view']} | Side: {features['best_side']}",
                                f"Confidence: {score:.2f}",
                            ]

                        for i, text in enumerate(info):
                            smooth_text(frame, text, (20, 35 + i * 30), 0.75)

                        smooth_text(frame, f"Tip: {tips[0]}", (20, frame.shape[0] - 50), 0.65)
                        if len(tips) > 1:
                            smooth_text(frame, f"     {tips[1]}", (20, frame.shape[0] - 22), 0.65)

                        if self.counter.last_counted:
                            smooth_text(frame, "Valid rep counted!", (frame.shape[1] - 260, 35), 0.75)
                    else:
                        smooth_text(frame, "Pose detected — visibility too low", (20, 35), 0.7)
                else:
                    smooth_text(frame, "No body detected", (20, 35), 0.8)

                # HUD: mode + controls
                smooth_text(frame, self._mode_label(), (20, frame.shape[0] - 80), 0.6)
                smooth_text(
                    frame,
                    "Q:quit  S:save  A:auto  1-9,0:select exercise",
                    (20, frame.shape[0] - 105),
                    0.55,
                )
                cv2.imshow("BeForma Exercise AI", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    out = Path("saved_frames")
                    out.mkdir(exist_ok=True)
                    cv2.imwrite(str(out / f"frame_{int(time.time())}.jpg"), frame)
                self._handle_key(key)

        cap.release()
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        source = 0
    else:
        arg = sys.argv[1]
        source = int(arg) if arg.isdigit() else arg

    print(f"Using video source: {source} ({type(source).__name__})")

    app = BeFormaExerciseAI(video_source=source)
    app.run()
