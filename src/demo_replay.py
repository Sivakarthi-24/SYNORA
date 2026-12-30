"""
Stage 8 - Fallback demo mode (landmark CSV replay) for SYNORA.

What this file does:
- Replays a recorded landmark CSV file from data/raw/ WITHOUT needing a webcam.
- Draws the normalised Left and Right hand skeletons onto a dark canvas.
- If models/best_model.joblib exists, also runs SignPredictor (10-frame smoothing)
  on each replayed row. If no model exists yet, replays in preview mode.
- Controls:
    p -> pause / resume replay
    q -> quit cleanly

Run from the project root:
    python src/demo_replay.py
Or choose a specific CSV file:
    python src/demo_replay.py data/raw/S01.csv
"""

import os
import sys
import time
import cv2
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from landmarks import FEATURE_VECTOR_SIZE, VALUES_PER_HAND  # noqa: E402
from predict_live import (  # noqa: E402
    MODEL_PATH,
    UNKNOWN_LABEL,
    SignPredictor,
    load_trained_model,
    load_vocab_info,
)

RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
FEATURE_COLUMNS = [f"f{i}" for i in range(FEATURE_VECTOR_SIZE)]

# Standard MediaPipe 21-landmark hand bone connections.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def has_data_rows(csv_path):
    """Return True if the CSV has at least one non-empty row after the header."""
    try:
        with open(csv_path, "r", encoding="utf-8") as file:
            next(file, None)  # skip header
            for line in file:
                if line.strip():
                    return True
    except OSError:
        return False
    return False


def choose_csv_path():
    """Return the CSV path from CLI arg, or the first non-empty CSV in data/raw/."""
    if len(sys.argv) >= 2:
        path = sys.argv[1]
        if os.path.isfile(path):
            return path
        print(f"Error: Demo CSV file not found: {path}")
        return None

    if not os.path.isdir(RAW_DATA_DIR):
        print(f"Error: Folder not found: {RAW_DATA_DIR}")
        return None

    csv_files = sorted(
        os.path.join(RAW_DATA_DIR, name)
        for name in os.listdir(RAW_DATA_DIR)
        if name.endswith(".csv")
    )
    if not csv_files:
        print("Error: No landmark CSV files found in data/raw/.")
        print("Record a sample file first with: python src/collect_data.py")
        return None

    for path in csv_files:
        if has_data_rows(path):
            return path

    print("Error: No landmark CSV files with recorded rows found in data/raw/.")
    print("Record a sample file first with: python src/collect_data.py")
    return None


def draw_normalised_hand(canvas, values_63, center_xy, scale, label):
    """Draw one 21-landmark normalised hand if its vector is non-zero."""
    if np.allclose(values_63, 0.0):
        cv2.putText(
            canvas,
            f"{label}: not present",
            (center_xy[0] - 85, center_xy[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            1,
        )
        return False

    coords = np.asarray(values_63, dtype=np.float32).reshape(21, 3)
    cx, cy = center_xy
    points = [
        (int(cx + pt[0] * scale), int(cy + pt[1] * scale))
        for pt in coords
    ]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(canvas, points[start_idx], points[end_idx], (200, 200, 200), 2)
    for point in points:
        cv2.circle(canvas, point, 4, (0, 215, 255), -1)

    cv2.putText(
        canvas,
        label,
        (cx - 40, cy - scale - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    return True


def run_demo_replay(csv_path):
    """Replay recorded landmark rows on a dark high-contrast canvas."""
    try:
        df = pd.read_csv(
            csv_path,
            dtype={"signer_id": str, "label": str, "sign_type": str},
        )
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        print(f"Error: Could not read CSV '{csv_path}': {error}")
        return

    missing = [col for col in ["signer_id", "label"] + FEATURE_COLUMNS if col not in df.columns]
    if missing:
        print(f"Error: CSV is missing required columns (e.g. {missing[:5]}).")
        return

    if df.empty:
        print(f"Error: CSV file '{csv_path}' has no recorded rows.")
        return

    features_df = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    features_df = features_df.replace([np.inf, -np.inf], np.nan)
    valid_rows = features_df.notna().all(axis=1)
    skipped = int((~valid_rows).sum())
    if skipped:
        print(f"Warning: Skipping {skipped} row(s) with missing or invalid landmark values.")
    df = df.loc[valid_rows].reset_index(drop=True)
    if df.empty:
        print(f"Error: CSV file '{csv_path}' has no rows with valid landmark values.")
        return
    df[FEATURE_COLUMNS] = features_df.loc[valid_rows].reset_index(drop=True)

    display_map, unverified_count = load_vocab_info()
    # Preview mode without a trained model is expected, so do not print a
    # "model not found" error message in that case.
    artifact = load_trained_model() if os.path.exists(MODEL_PATH) else None
    predictor = SignPredictor(artifact) if artifact is not None else None

    window_name = "SYNORA - Stage 8 Fallback Demo Replay (p pause, q quit)"
    row_idx = 0
    paused = False

    print(f"\nReplaying landmark CSV: {csv_path} ({len(df)} rows)")
    print("Mode:", f"Model ({predictor.model_name})" if predictor else "Landmark replay only (no trained model)")
    print("Controls: 'p' pause/resume | 'q' quit")

    try:
        while True:
            row = df.iloc[row_idx]
            features = row[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
            left_hand = features[:VALUES_PER_HAND]
            right_hand = features[VALUES_PER_HAND:]

            canvas = np.zeros((480, 760, 3), dtype=np.uint8)
            canvas[:] = (20, 20, 20)

            has_left = draw_normalised_hand(canvas, left_hand, (220, 300), 115, "Left hand")
            has_right = draw_normalised_hand(canvas, right_hand, (540, 300), 115, "Right hand")
            hand_count = int(has_left) + int(has_right)

            recorded_label = str(row["label"])
            signer_id = str(row["signer_id"])

            if predictor is not None:
                pred_label, confidence = predictor.predict_frame(features, hand_count)
                pred_text = (
                    UNKNOWN_LABEL
                    if pred_label == UNKNOWN_LABEL
                    else f"{display_map.get(pred_label, pred_label)} ({confidence * 100:.0f}%)"
                )
            else:
                pred_text = "No trained model (replay only)"

            cv2.putText(
                canvas,
                f"DEMO REPLAY (No Webcam) | Row {row_idx + 1}/{len(df)} | Signer: {signer_id}",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 215, 255),
                2,
            )
            cv2.putText(
                canvas,
                f"Recorded label: {recorded_label} | Prediction: {pred_text}",
                (16, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                1,
            )
            if unverified_count is not None and unverified_count > 0:
                cv2.putText(
                    canvas,
                    f"WARNING: {unverified_count} sign(s) in vocabulary.json are UNVERIFIED",
                    (16, 92),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 215, 255),
                    1,
                )
            status = "PAUSED" if paused else "PLAYING"
            cv2.putText(
                canvas,
                f"Status: {status} | Keys: [p] pause/resume  [q] quit",
                (16, 458),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (200, 255, 200),
                1,
            )

            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(100) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                paused = not paused

            if not paused:
                row_idx = (row_idx + 1) % len(df)
                time.sleep(0.02)
    except KeyboardInterrupt:
        print("\nInterrupted. Closing demo replay...")
    finally:
        cv2.destroyAllWindows()
        print("Demo replay closed.")


def main():
    csv_path = choose_csv_path()
    if csv_path is None:
        return
    run_demo_replay(csv_path)


if __name__ == "__main__":
    main()
