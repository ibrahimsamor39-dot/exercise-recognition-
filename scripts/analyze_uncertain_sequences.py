"""
analyze_uncertain_sequences.py
--------------------------------
Reads JSON files from captured_uncertain_sequences/ and produces a
confidence-distribution summary.

⚠️  IMPORTANT: These files contain PREDICTED labels written by the classifier,
NOT ground-truth labels assigned by a human.  The statistics here describe
classifier confidence behaviour only — NOT true accuracy.

To calculate true accuracy, create a labeled dataset and run:
    python evaluate_exercise_accuracy.py --dataset dataset

Usage:
    python analyze_uncertain_sequences.py
    python analyze_uncertain_sequences.py --input captured_uncertain_sequences
    python analyze_uncertain_sequences.py --input path/to/dir --out_csv my_summary.csv --out_json my_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_sequences(directory: Path) -> Tuple[int, List[Dict], List[str]]:
    """
    Read all JSON files from directory.

    Returns
    -------
    (n_files, all_frames, file_names_with_errors)
    """
    all_frames: List[Dict] = []
    error_files: List[str] = []

    json_files = sorted(directory.glob("*.json"))
    for path in json_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                all_frames.extend(data)
            else:
                # Single-frame dict stored directly
                all_frames.append(data)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  [warn] Could not read {path.name}: {exc}")
            error_files.append(path.name)

    return len(json_files), all_frames, error_files


def per_file_summary(directory: Path) -> List[Dict]:
    """Return one summary dict per file for the CSV detail section."""
    rows = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            frames = data if isinstance(data, list) else [data]
            scores = [float(f["score"]) for f in frames if "score" in f]
            labels = [str(f["predicted_label"]) for f in frames if "predicted_label" in f]
            rows.append({
                "file": path.name,
                "frames": len(frames),
                "avg_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
                "min_score": round(min(scores), 4) if scores else 0.0,
                "max_score": round(max(scores), 4) if scores else 0.0,
                "dominant_label": Counter(labels).most_common(1)[0][0] if labels else "—",
                "pct_unknown": round(
                    100.0 * labels.count("unknown") / len(labels), 2
                ) if labels else 0.0,
                "pct_low_conf": round(
                    100.0 * sum(1 for s in scores if s < 0.62) / len(scores), 2
                ) if scores else 0.0,
            })
        except Exception as exc:
            print(f"  [warn] Skipping {path.name}: {exc}")
    return rows


# ---------------------------------------------------------------------------
# Aggregate analysis
# ---------------------------------------------------------------------------

def analyze(n_files: int, all_frames: List[Dict]) -> Dict:
    if not all_frames:
        return {}

    scores = [float(f["score"]) for f in all_frames if "score" in f]
    labels = [str(f["predicted_label"]) for f in all_frames if "predicted_label" in f]

    label_dist = Counter(labels)
    n_unknown = label_dist.get("unknown", 0)
    n_low_conf = sum(1 for s in scores if s < 0.62)

    return {
        "total_sequences": n_files,
        "total_frames": len(all_frames),
        "frames_with_score": len(scores),
        "frames_with_label": len(labels),
        "label_distribution": dict(label_dist.most_common()),
        "average_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "min_score": round(min(scores), 4) if scores else 0.0,
        "max_score": round(max(scores), 4) if scores else 0.0,
        "pct_unknown": round(100.0 * n_unknown / len(labels), 2) if labels else 0.0,
        "pct_low_confidence": round(100.0 * n_low_conf / len(scores), 2) if scores else 0.0,
        "note": (
            "Labels are PREDICTED by the classifier, NOT human ground-truth. "
            "These statistics reflect classifier confidence, not true accuracy."
        ),
    }


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def print_report(stats: Dict, directory: Path, error_files: List[str]):
    sep = "=" * 62
    print(f"\n{sep}")
    print("  BeForma — Uncertain Sequence Analysis")
    print(sep)
    print(f"  Directory : {directory.resolve()}")
    print()

    if not stats:
        print("  No JSON files found in the directory.")
        print(sep)
        return

    print(f"  Total sequences (files)  : {stats['total_sequences']}")
    print(f"  Total frames             : {stats['total_frames']}")
    print(f"  Frames with score        : {stats['frames_with_score']}")
    print(f"  Average confidence score : {stats['average_score']}")
    print(f"  Min score                : {stats['min_score']}")
    print(f"  Max score                : {stats['max_score']}")
    print(f"  Unknown predictions      : {stats['pct_unknown']} %")
    print(f"  Low-confidence (<0.62)   : {stats['pct_low_confidence']} %")

    if error_files:
        print(f"\n  Files with read errors   : {len(error_files)}")
        for ef in error_files:
            print(f"    - {ef}")

    print()
    print("  Predicted label distribution (PREDICTED, not ground-truth):")
    for label, count in stats["label_distribution"].items():
        bar = "█" * min(count, 40)
        print(f"    {label:<22} {count:>5}  {bar}")

    print()
    print("  ⚠️  NOTE: Labels above are PREDICTED by the classifier.")
    print("       They are NOT ground-truth labels.")
    print("       Run evaluate_exercise_accuracy.py for true accuracy.")
    print(sep)


# ---------------------------------------------------------------------------
# Savers
# ---------------------------------------------------------------------------

def save_json(stats: Dict, out_path: Path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"  JSON summary saved to : {out_path.resolve()}")


def save_csv(stats: Dict, file_rows: List[Dict], out_path: Path):
    if not stats:
        return

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # --- aggregate block ---
        writer.writerow(["=== AGGREGATE SUMMARY ==="])
        writer.writerow(["metric", "value"])
        agg_fields = [
            "total_sequences", "total_frames", "frames_with_score",
            "average_score", "min_score", "max_score",
            "pct_unknown", "pct_low_confidence",
        ]
        for field in agg_fields:
            writer.writerow([field, stats.get(field, "")])

        writer.writerow([])
        writer.writerow(["=== LABEL DISTRIBUTION (predicted, not ground-truth) ==="])
        writer.writerow(["label", "frame_count"])
        for label, cnt in stats["label_distribution"].items():
            writer.writerow([label, cnt])

        # --- per-file block ---
        if file_rows:
            writer.writerow([])
            writer.writerow(["=== PER-FILE DETAILS ==="])
            writer.writerow(list(file_rows[0].keys()))
            for row in file_rows:
                writer.writerow(list(row.values()))

    print(f"  CSV summary saved to  : {out_path.resolve()}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Analyse captured uncertain sequences (confidence stats only — NOT true accuracy). "
            "True accuracy requires labeled ground-truth data; "
            "run evaluate_exercise_accuracy.py for that."
        )
    )
    parser.add_argument(
        "--input", "--dir", dest="input_dir",
        default="captured_uncertain_sequences",
        help="Directory containing uncertain sequence JSON files (default: captured_uncertain_sequences).",
    )
    parser.add_argument(
        "--out_csv", "--out",
        default="uncertain_sequences_summary.csv",
        help="Output CSV filename (default: uncertain_sequences_summary.csv).",
    )
    parser.add_argument(
        "--out_json",
        default="uncertain_sequences_summary.json",
        help="Output JSON filename (default: uncertain_sequences_summary.json).",
    )
    args = parser.parse_args()

    directory = Path(args.input_dir)
    if not directory.exists() or not directory.is_dir():
        print(f"Directory not found: {directory.resolve()}")
        print("Please provide a valid path with --input.")
        return

    n_files, all_frames, error_files = load_sequences(directory)
    stats = analyze(n_files, all_frames)
    file_rows = per_file_summary(directory)

    print_report(stats, directory, error_files)

    if stats:
        save_json(stats, Path(args.out_json))
        save_csv(stats, file_rows, Path(args.out_csv))
    else:
        print("  Nothing to save — no valid data found.")


if __name__ == "__main__":
    main()
