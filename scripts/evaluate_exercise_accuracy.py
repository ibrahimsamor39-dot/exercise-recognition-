"""
evaluate_exercise_accuracy.py
------------------------------
Evaluates the real ExerciseClassifier against a labeled dataset of
pre-extracted pose feature sequences.

⚠️  IMPORTANT: True accuracy can ONLY be calculated using labeled ground-truth
data. Without a labeled dataset, this script cannot produce real accuracy
numbers — only confidence statistics from captured_uncertain_sequences.

Dataset layout expected:
    dataset/
      squat/
        sample_001.json
        sample_002.json
      push_up/
        sample_001.json
      bicep_curl/
        sample_001.json
      shoulder_press/
        sample_001.json
      jumping_jack/
        sample_001.json
      lateral_raise/
        sample_001.json
      plank/
        sample_001.json
      lunges/
        sample_001.json
      sit_up/
        sample_001.json
      tricep_dip/
        sample_001.json

Each JSON file = list of frame dicts with numeric pose features
(elbow_angle, knee_angle, hip_angle, torso_lean_deg, etc.)

Ground-truth label = folder name.

Usage:
    python evaluate_exercise_accuracy.py
    python evaluate_exercise_accuracy.py --dataset dataset
    python evaluate_exercise_accuracy.py --dataset dataset --out report.json --csv preds.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Load config + ExerciseClassifier from the existing module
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
        "save_uncertain_sequences": False,
        "uncertain_dir": "captured_uncertain_sequences",
    },
    "exercises": {
        "squat":          {"display_name": "Squat",          "rep_logic": {"down_knee_angle": 105, "up_knee_angle": 155, "min_depth_delta": 0.06, "max_knee_collapse_ratio": 0.85, "max_torso_lean_deg": 45}},
        "push_up":        {"display_name": "Push-Up",        "rep_logic": {"down_elbow_angle": 90, "up_elbow_angle": 155, "max_body_line_error": 0.08, "min_chest_drop": 0.04}},
        "bicep_curl":     {"display_name": "Bicep Curl",     "rep_logic": {"top_elbow_angle": 55, "bottom_elbow_angle": 150, "max_upper_arm_drift": 0.08}},
        "shoulder_press": {"display_name": "Shoulder Press", "rep_logic": {"bottom_elbow_angle": 95, "top_elbow_angle": 160, "min_wrist_above_shoulder": 0.02, "max_spine_lean_deg": 25}},
        "jumping_jack":   {"display_name": "Jumping Jack",   "rep_logic": {"feet_apart_ratio": 1.6, "feet_together_ratio": 1.1, "hands_overhead_margin": 0.03}},
        "lateral_raise":  {"display_name": "Lateral Raise",  "rep_logic": {"top_wrist_to_shoulder_margin": 0.05, "bottom_arm_down_margin": 0.10, "max_torso_sway": 0.06}},
        "plank":          {"display_name": "Plank",          "rep_logic": {"max_body_line_error": 0.07, "max_hip_sag_ratio": 0.10, "max_hip_pike_ratio": 0.08, "min_hold_seconds": 5}},
        "lunges":         {"display_name": "Lunges",         "rep_logic": {"down_front_knee_angle": 100, "up_knee_angle": 160, "max_torso_lean_deg": 20}},
        "sit_up":         {"display_name": "Sit-Up",         "rep_logic": {"up_hip_angle": 70, "down_hip_angle": 140, "max_neck_strain_deg": 40}},
        "tricep_dip":     {"display_name": "Tricep Dip",     "rep_logic": {"down_elbow_angle": 90, "up_elbow_angle": 155, "max_shoulder_forward_lean": 0.12}},
    },
}


def load_config() -> Dict:
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            # Merge missing exercise keys
            for key, val in DEFAULT_CONFIG["exercises"].items():
                cfg.setdefault("exercises", {})[key] = cfg.get("exercises", {}).get(key, val)
            return cfg
        except Exception:
            pass
    return DEFAULT_CONFIG


def _import_classifier():
    """
    Try to import ExerciseClassifier from beforma_exercise_ai_enhanced.
    Falls back to the built-in scorer if cv2/mediapipe are not available.
    """
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from beforma_exercise_ai_enhanced import ExerciseClassifier  # type: ignore
        return ExerciseClassifier
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Built-in scorer (used only when import of the real module fails)
# ---------------------------------------------------------------------------
def _normalize(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    clamped = max(0.0, min(1.0, (value - low) / (high - low)))
    return float(clamped)


def _variance(history: List[Dict], key: str) -> float:
    vals = [h.get(key, 0.0) for h in history if key in h]
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    return sum((v - mean) ** 2 for v in vals) / len(vals)


def _score_sequence_builtin(sequence: List[Dict], config: Dict) -> str:
    """Fallback scorer that mirrors ExerciseClassifier logic without numpy/cv2."""
    if not sequence:
        return "unknown"

    cfg_ex = config["exercises"]
    unknown_thr = config["global"].get("unknown_score_threshold", 0.55)
    history: List[Dict] = []
    frame_labels: List[str] = []

    for frame in sequence:
        history.append(frame)
        window = history[-24:]
        cur = frame

        def var(k: str) -> float:
            return _variance(window, k)

        logic = {k: cfg_ex.get(k, {}).get("rep_logic", {}) for k in DEFAULT_CONFIG["exercises"]}

        scores: Dict[str, float] = {}

        # squat
        bilateral = (cur.get("left_knee_angle", 0) + cur.get("right_knee_angle", 0)) / 2.0
        knee_var = var("left_knee_angle") + var("right_knee_angle")
        ankle_ok = _normalize(cur.get("ankle_gap", 0), 0.22, 0.45)
        knee_mot = _normalize(knee_var, 60, 1800)
        upright = 1.0 - _normalize(cur.get("torso_lean_deg", 0), logic["squat"].get("max_torso_lean_deg", 45), 75)
        arm_n = 1.0 - _normalize(cur.get("wrist_gap", 0), 0.55, 1.5)
        bend = 1.0 - _normalize(abs(bilateral - 120), 0, 55)
        scores["squat"] = max(0.0, min(1.0, 0.35*knee_mot + 0.2*ankle_ok + 0.25*upright + 0.1*arm_n + 0.1*bend))

        # push_up
        el_mot = _normalize(var("elbow_angle"), 50, 1700)
        bl = 1.0 - _normalize(cur.get("spine_line_error", 0), logic["push_up"].get("max_body_line_error", 0.08), 0.18)
        fl = 1.0 - _normalize(cur.get("hip_to_shoulder_y", 0), 0.18, 0.35)
        scores["push_up"] = max(0.0, min(1.0, 0.4*el_mot + 0.3*bl + 0.15*0.7 + 0.15*fl))

        # bicep_curl
        el2 = _normalize(var("elbow_angle"), 80, 1400)
        lb = 1.0 - _normalize(var("knee_angle"), 10, 150)
        ap = _normalize(cur.get("wrist_to_shoulder_dist", 0), 0.08, 0.45)
        scores["bicep_curl"] = max(0.0, min(1.0, 0.5*el2 + 0.25*lb + 0.25*ap))

        # shoulder_press
        oh = _normalize(cur.get("shoulder_to_wrist_y", 0), 0.02, 0.25)
        em = _normalize(var("elbow_angle"), 60, 1500)
        scores["shoulder_press"] = max(0.0, min(1.0, 0.45*oh + 0.35*em + 0.2*0.8))

        # jumping_jack
        fm = _normalize(var("ankle_gap"), 0.002, 0.05)
        hm = _normalize(var("wrist_gap"), 0.005, 0.08)
        ov = _normalize(cur.get("wrist_above_head", 0), 0.2, 1.0)
        scores["jumping_jack"] = max(0.0, min(1.0, 0.4*fm + 0.35*hm + 0.25*ov))

        # lateral_raise
        sym = 1.0 - _normalize(abs(cur.get("left_elbow_angle", 0) - cur.get("right_elbow_angle", 0)), 15, 80)
        ah = _normalize(cur.get("wrist_gap", 0), 0.35, 1.2)
        ts = 1.0 - _normalize(cur.get("spine_line_error", 0), 0.02, 0.12)
        scores["lateral_raise"] = max(0.0, min(1.0, 0.35*sym + 0.35*ah + 0.3*ts))

        # plank
        bf = 1.0 - _normalize(cur.get("body_horizontal_ratio", 0.5), 0.05, 0.4)
        sp = 1.0 - _normalize(cur.get("spine_line_error", 0), logic["plank"].get("max_body_line_error", 0.07), 0.18)
        ml = 1.0 - _normalize(var("hip_center_y"), 0.0, 0.002)
        scores["plank"] = max(0.0, min(1.0, 0.35*bf + 0.3*sp + 0.2*ml + 0.15*0.7))

        # lunges
        ka = _normalize(abs(cur.get("left_knee_angle", 0) - cur.get("right_knee_angle", 0)), 20, 80)
        fk = 1.0 - _normalize(cur.get("knee_angle", 0), 60, logic["lunges"].get("down_front_knee_angle", 100))
        up2 = 1.0 - _normalize(cur.get("torso_lean_deg", 0), logic["lunges"].get("max_torso_lean_deg", 20), 60)
        sw = _normalize(cur.get("step_width", 0), 0.18, 0.55)
        scores["lunges"] = max(0.0, min(1.0, 0.35*ka + 0.25*fk + 0.25*up2 + 0.15*sw))

        # sit_up
        hm2 = _normalize(var("sit_hip_angle"), 50, 1200)
        kb = 1.0 - _normalize(cur.get("knee_angle", 0), 70, 130)
        tr = _normalize(abs(cur.get("hip_center_y", 0)), 0.01, 0.15)
        scores["sit_up"] = max(0.0, min(1.0, 0.45*hm2 + 0.3*kb + 0.25*tr))

        # tricep_dip
        em2 = _normalize(var("elbow_angle"), 60, 1500)
        wl = 1.0 - _normalize(cur.get("shoulder_to_wrist_y", 0), -0.1, 0.15)
        bv = 1.0 - _normalize(cur.get("body_horizontal_ratio", 0), 0.6, 1.0)
        scores["tricep_dip"] = max(0.0, min(1.0, 0.5*em2 + 0.25*wl + 0.25*bv))

        best_label, best_score = max(scores.items(), key=lambda x: x[1])
        if best_score < unknown_thr:
            best_label = "unknown"
        frame_labels.append(best_label)

    if not frame_labels:
        return "unknown"
    return Counter(frame_labels).most_common(1)[0][0]


def score_sequence_via_classifier(sequence: List[Dict], config: Dict, ExerciseClassifier) -> str:
    """Use the real ExerciseClassifier.update() on each frame, then return majority label."""
    classifier = ExerciseClassifier(config, history_size=config["global"].get("history_size", 24))
    frame_labels: List[str] = []
    for frame in sequence:
        # Provide safe defaults for any missing keys
        safe_frame = {k: float(v) for k, v in frame.items() if isinstance(v, (int, float))}
        safe_frame.setdefault("view", "front")
        safe_frame.setdefault("best_side", "right")
        try:
            label, score, scores = classifier.update(safe_frame)
            frame_labels.append(label)
        except Exception:
            frame_labels.append("unknown")
    if not frame_labels:
        return "unknown"
    return Counter(frame_labels).most_common(1)[0][0]


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------
def load_dataset(dataset_dir: Path) -> Tuple[List[List[Dict]], List[str], List[str]]:
    """Returns (sequences, labels, file_paths)."""
    sequences, labels, paths = [], [], []
    for class_dir in sorted(dataset_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        json_files = sorted(class_dir.glob("*.json"))
        if not json_files:
            print(f"  [skip] Empty class folder: {class_dir.name}")
            continue
        for file in json_files:
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    sequences.append(data)
                    labels.append(label)
                    paths.append(str(file))
                else:
                    print(f"  [skip] Empty or invalid JSON: {file.name}")
            except (json.JSONDecodeError, OSError) as exc:
                print(f"  [skip] Could not load {file}: {exc}")
    return sequences, labels, paths


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true: List[str], y_pred: List[str]) -> Dict:
    classes = sorted(set(y_true) | set(y_pred))
    label_to_idx = {c: i for i, c in enumerate(classes)}
    n = len(classes)
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        row = label_to_idx.get(t)
        col = label_to_idx.get(p)
        if row is not None and col is not None:
            cm[row][col] += 1

    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    wrong = total - correct
    unknown_count = sum(1 for p in y_pred if p == "unknown")
    accuracy = correct / total if total else 0.0

    per_class: Dict[str, Dict] = {}
    macro_p = macro_r = macro_f1 = 0.0
    for i, cls in enumerate(classes):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n) if r != i)
        fn = sum(cm[i][c] for c in range(n) if c != i)
        p_val = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_val = (2 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
        cls_acc = tp / max(sum(cm[i]), 1)
        per_class[cls] = {
            "precision": round(p_val, 4),
            "recall": round(r_val, 4),
            "f1": round(f1_val, 4),
            "class_accuracy": round(cls_acc, 4),
            "support": sum(cm[i]),
        }
        macro_p += p_val
        macro_r += r_val
        macro_f1 += f1_val

    nc = max(len(classes), 1)
    return {
        "total_samples": total,
        "correct_samples": correct,
        "wrong_samples": wrong,
        "unknown_prediction_rate": round(unknown_count / total, 4) if total else 0.0,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_p / nc, 4),
        "macro_recall": round(macro_r / nc, 4),
        "macro_f1": round(macro_f1 / nc, 4),
        "per_class": per_class,
        "confusion_matrix": {"classes": classes, "matrix": cm},
    }


# ---------------------------------------------------------------------------
# Report printing
# ---------------------------------------------------------------------------
def print_report(metrics: Dict, elapsed: float):
    sep = "=" * 66
    print(f"\n{sep}")
    print("  BeForma Exercise Accuracy Report")
    print(sep)
    print(f"  Total samples          : {metrics['total_samples']}")
    print(f"  Correct predictions    : {metrics['correct_samples']}")
    print(f"  Wrong predictions      : {metrics['wrong_samples']}")
    print(f"  Unknown prediction rate: {metrics['unknown_prediction_rate']*100:.2f} %")
    print(f"  Overall Accuracy       : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f} %)")
    print(f"  Macro Precision        : {metrics['macro_precision']:.4f}")
    print(f"  Macro Recall           : {metrics['macro_recall']:.4f}")
    print(f"  Macro F1               : {metrics['macro_f1']:.4f}")
    print(f"  Evaluation time        : {elapsed:.2f} s")
    print()
    header = f"  {'Class':<22} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Accuracy':>10} {'Support':>8}"
    print(header)
    print("  " + "-" * 74)
    for cls, m in sorted(metrics["per_class"].items()):
        print(
            f"  {cls:<22} {m['precision']:>10.4f} {m['recall']:>10.4f}"
            f" {m['f1']:>10.4f} {m['class_accuracy']:>10.4f} {m['support']:>8}"
        )
    print()
    print("  Confusion matrix  (rows = true label, cols = predicted label):")
    classes = metrics["confusion_matrix"]["classes"]
    col_w = max(max((len(c) for c in classes), default=8), 8)
    header_row = "  " + " " * 22 + "  ".join(f"{c[:col_w]:<{col_w}}" for c in classes)
    print(header_row)
    for i, row in enumerate(metrics["confusion_matrix"]["matrix"]):
        row_str = "  ".join(f"{v:>{col_w}}" for v in row)
        print(f"  {classes[i]:<22}  {row_str}")
    print(sep)
    print()
    print("  ⚠️  NOTE: True accuracy requires labeled ground-truth data.")
    print("       Without a labeled dataset this script cannot calculate real accuracy.")
    print(sep)


# ---------------------------------------------------------------------------
# CSV saver
# ---------------------------------------------------------------------------
def save_csv(
    file_paths: List[str],
    y_true: List[str],
    y_pred: List[str],
    times_ms: List[float],
    out_path: Path,
):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file", "true_label", "predicted_label", "correct", "inference_ms"]
        )
        writer.writeheader()
        for fp, t, p, ms in zip(file_paths, y_true, y_pred, times_ms):
            writer.writerow({
                "file": Path(fp).name,
                "true_label": t,
                "predicted_label": p,
                "correct": "yes" if t == p else "no",
                "inference_ms": round(ms, 2),
            })
    print(f"  Prediction details saved to: {out_path.resolve()}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the exercise classifier on a labeled pose-feature dataset."
    )
    parser.add_argument(
        "--dataset", "--input", dest="dataset", default="dataset",
        help="Path to labeled dataset directory (default: dataset/).",
    )
    parser.add_argument(
        "--out", default="exercise_accuracy_report.json",
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--csv", default="exercise_predictions.csv",
        help="Output CSV prediction-details path.",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        print("Accuracy cannot be calculated because no labeled dataset was found.")
        print(f"Expected directory: {dataset_dir.resolve()}")
        print()
        print("Create folders like:")
        print("  dataset/squat/sample_001.json")
        print("  dataset/push_up/sample_001.json")
        print("  ... etc.")
        print()
        print("⚠️  captured_uncertain_sequences/ contains PREDICTED labels, NOT ground-truth.")
        print("    Run analyze_uncertain_sequences.py to inspect those files instead.")
        return

    print(f"\nLoading dataset from: {dataset_dir.resolve()}")
    sequences, y_true, file_paths = load_dataset(dataset_dir)

    if not sequences:
        print("Accuracy cannot be calculated because no labeled dataset was found.")
        print("All class folders were empty or contained no valid JSON files.")
        return

    config = load_config()
    ExerciseClassifier = _import_classifier()

    if ExerciseClassifier is not None:
        print(f"  Using real ExerciseClassifier from beforma_exercise_ai_enhanced.py")
        scorer = lambda seq: score_sequence_via_classifier(seq, config, ExerciseClassifier)
    else:
        print("  Note: cv2/mediapipe not available — using built-in scorer (same logic).")
        scorer = lambda seq: _score_sequence_builtin(seq, config)

    n_classes = len(set(y_true))
    print(f"  Loaded {len(sequences)} sequences across {n_classes} class(es).")
    print("  Running classifier on all sequences...\n")

    y_pred: List[str] = []
    times_ms: List[float] = []
    for i, seq in enumerate(sequences):
        t0 = time.perf_counter()
        pred = scorer(seq)
        elapsed = (time.perf_counter() - t0) * 1000
        y_pred.append(pred)
        times_ms.append(elapsed)
        status = "✓" if pred == y_true[i] else "✗"
        print(f"  [{i+1:>3}/{len(sequences)}] {status}  true={y_true[i]:<18} pred={pred:<18}  ({elapsed:.1f} ms)")

    t_eval_start = time.perf_counter()
    metrics = compute_metrics(y_true, y_pred)
    total_elapsed = sum(times_ms) / 1000.0

    print_report(metrics, total_elapsed)

    # Save JSON report
    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"  Full report saved to  : {out_path.resolve()}")

    # Save CSV
    csv_path = Path(args.csv)
    save_csv(file_paths, y_true, y_pred, times_ms, csv_path)


if __name__ == "__main__":
    main()
