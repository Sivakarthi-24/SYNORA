"""
Stage 3 - Landmark-only data collection for SYNORA.

What this file does:
- Loads sign labels and types (static/dynamic) from config/vocabulary.json.
- Shows a warning while any sign in vocabulary.json has "verified": false.
- Asks for a signer ID and explicit consent before opening the webcam.
- Saves ONLY normalised hand landmark numbers (126 floats per frame) to
  data/raw/<signer_id>.csv. Never saves video or images.
- Controls in the video window:
    n     -> next sign label
    p     -> previous sign label
    SPACE -> record samples for the selected sign
             * static sign:  saves 20 single frames (skips frames with no hand)
             * dynamic sign: saves one 30-frame sequence
    q     -> quit cleanly

Run from the project root:
    python src/collect_data.py
Or choose a different camera index:
    python src/collect_data.py 1
"""

import csv
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
import cv2

# Allow importing src/landmarks.py when run directly with: python src/collect_data.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from landmarks import (  # noqa: E402
    FEATURE_VECTOR_SIZE,
    create_hand_detector,
    draw_hand_landmarks,
    extract_landmarks,
    open_camera,
)

VOCAB_PATH = os.path.join(PROJECT_ROOT, "config", "vocabulary.json")
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")

# How many frames to save each time you press SPACE.
STATIC_FRAMES_PER_PRESS = 20
DYNAMIC_SEQUENCE_FRAMES = 30

# CSV column names: metadata + 126 normalised landmark values.
FEATURE_COLUMNS = [f"f{i}" for i in range(FEATURE_VECTOR_SIZE)]
CSV_HEADER = [
    "signer_id",
    "label",
    "sign_type",
    "sequence_id",
    "frame_index",
    "timestamp",
] + FEATURE_COLUMNS


def load_vocabulary(vocab_path=VOCAB_PATH):
    """Load the list of signs from config/vocabulary.json."""
    if not os.path.exists(vocab_path):
        print(f"Error: Vocabulary file not found at: {vocab_path}")
        print("Make sure config/vocabulary.json exists and try again.")
        return []

    try:
        with open(vocab_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError) as error:
        print(f"Error: Could not read vocabulary.json: {error}")
        return []

    signs = data.get("signs", [])
    if not signs:
        print("Error: 'signs' list in config/vocabulary.json is empty.")
        return []
    return signs


def count_unverified_signs(signs):
    """Return how many signs still have verified set to false."""
    return sum(1 for sign in signs if not sign.get("verified", False))


def ask_signer_and_consent():
    """Ask for a safe signer ID and confirm recording consent."""
    print("\n--- SYNORA Stage 3: Data Collection ---")
    print("Privacy note: This script stores ONLY hand landmark numbers (CSV).")
    print("No photos or videos are saved.\n")

    raw_id = input("Enter signer ID (letters/numbers/underscore, e.g. S01): ").strip()
    if not raw_id:
        print("Error: Signer ID cannot be empty. Exiting.")
        return None

    # Keep only safe filename characters.
    signer_id = re.sub(r"[^A-Za-z0-9_-]", "", raw_id)
    if signer_id != raw_id or not signer_id:
        print("Error: Please use only letters, numbers, '-' or '_' in the signer ID.")
        return None

    # Normalize so S01 and s01 cannot be counted as two different signers.
    signer_id = signer_id.upper()

    print("\nConsent check:")
    print(f"Signer '{signer_id}', do you agree to record anonymous hand landmark")
    print("numbers locally on this laptop for the SYNORA student prototype?")
    answer = input("Type 'yes' to confirm consent (anything else cancels): ").strip().lower()
    if answer != "yes":
        print("Consent not given. Nothing was recorded.")
        return None

    return signer_id


def ensure_csv_exists(csv_path):
    """Create data/raw/<signer_id>.csv with headers if missing or empty."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(CSV_HEADER)


def load_sample_counts(raw_dir=RAW_DATA_DIR):
    """
    Count saved samples from all CSV files in data/raw/.

    Returns:
        signer_totals (dict): {signer_id: total_samples}
        sign_totals (dict): {label: total_samples}
        signer_sign_totals (dict): {(signer_id, label): total_samples}
        next_sequence_num (int): next unused sequence number for dynamic signs
    """
    signer_totals = {}
    sign_totals = {}
    signer_sign_totals = {}
    seen_sequences = set()
    max_seq_num = 0

    if not os.path.isdir(raw_dir):
        return signer_totals, sign_totals, signer_sign_totals, 1

    for filename in os.listdir(raw_dir):
        if not filename.endswith(".csv"):
            continue
        csv_path = os.path.join(raw_dir, filename)
        try:
            with open(csv_path, "r", newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                for row in reader:
                    signer = (row.get("signer_id", "") or "").strip().upper()
                    label = (row.get("label", "") or "").strip()
                    sign_type = (row.get("sign_type", "static") or "static").strip().lower()
                    seq_id = row.get("sequence_id", "")

                    if not signer or not label:
                        continue

                    if sign_type == "dynamic":
                        # Count each 30-frame sequence once.
                        if seq_id and seq_id not in seen_sequences:
                            seen_sequences.add(seq_id)
                            signer_totals[signer] = signer_totals.get(signer, 0) + 1
                            sign_totals[label] = sign_totals.get(label, 0) + 1
                            key = (signer, label)
                            signer_sign_totals[key] = signer_sign_totals.get(key, 0) + 1
                    else:
                        signer_totals[signer] = signer_totals.get(signer, 0) + 1
                        sign_totals[label] = sign_totals.get(label, 0) + 1
                        key = (signer, label)
                        signer_sign_totals[key] = signer_sign_totals.get(key, 0) + 1

                    # Track numeric suffix of sequence_id (e.g. "S01_0003" -> 3).
                    if "_" in seq_id:
                        suffix = seq_id.split("_")[-1]
                        if suffix.isdigit():
                            max_seq_num = max(max_seq_num, int(suffix))
        except (OSError, UnicodeDecodeError, csv.Error) as error:
            print(f"Warning: Could not read {filename}: {error}")

    return signer_totals, sign_totals, signer_sign_totals, max_seq_num + 1


def save_rows_to_csv(csv_path, rows):
    """Append one or more landmark rows to the signer's CSV file."""
    with open(csv_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows(rows)


def read_camera_index():
    """Read an optional camera index from the command line (default is 0)."""
    if len(sys.argv) < 2:
        return 0
    try:
        index = int(sys.argv[1])
    except ValueError:
        print(f"Error: '{sys.argv[1]}' is not a valid camera index.")
        print("Try: python src/collect_data.py 0")
        return None
    if index < 0:
        print("Error: Camera index must be 0 or higher.")
        return None
    return index


def draw_overlay(
    frame,
    signer_id,
    sign,
    unverified_count,
    hand_count,
    sign_total,
    signer_total,
    this_signer_sign_total,
    is_recording,
    recorded_count,
    target_count,
    status_message,
):
    """Draw clear instructions, warnings, and counters on the video preview."""
    label = sign["label"]
    sign_type = sign.get("type", "static")
    verified_text = "VERIFIED" if sign.get("verified", False) else "UNVERIFIED"

    # Dark strip behind top text so it stays readable in bright lighting.
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 165), (20, 20, 20), -1)

    cv2.putText(
        frame,
        f"Signer: {signer_id} | Sign: {label} ({sign_type}, {verified_text})",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Samples -> This sign (you): {this_signer_sign_total} | Sign total: {sign_total} | Signer total: {signer_total}",
        (12, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
    )
    cv2.putText(
        frame,
        f"Hands: {hand_count}/2 | Keys: [n] next  [p] prev  [SPACE] record  [q] quit",
        (12, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (180, 255, 180),
        1,
    )

    if unverified_count > 0:
        cv2.putText(
            frame,
            f"WARNING: {unverified_count} sign(s) in vocabulary.json are UNVERIFIED",
            (12, 112),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 215, 255),
            2,
        )

    if is_recording:
        cv2.putText(
            frame,
            f"RECORDING ({sign_type}): {recorded_count}/{target_count} frames",
            (12, 144),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )
    elif status_message:
        cv2.putText(
            frame,
            status_message,
            (12, 144),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )


def make_row(signer_id, label, sign_type, sequence_id, frame_index, features):
    """Create one CSV row containing metadata and the 126 landmark floats."""
    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    landmark_values = [round(float(v), 6) for v in features]
    return [signer_id, label, sign_type, sequence_id, frame_index, timestamp] + landmark_values


def run_collector(camera_index, signer_id, signs):
    """Main interactive webcam loop for recording landmark data."""
    csv_path = os.path.join(RAW_DATA_DIR, f"{signer_id}.csv")
    ensure_csv_exists(csv_path)

    signer_totals, sign_totals, signer_sign_totals, next_seq_num = load_sample_counts()
    unverified_count = count_unverified_signs(signs)

    if unverified_count > 0:
        print(
            f"\nWARNING: {unverified_count} sign(s) in config/vocabulary.json are UNVERIFIED."
        )
        print("Verify signs using the ISLRTC ISL dictionary and a qualified ISL signer.\n")

    cap = open_camera(camera_index)
    if cap is None:
        print(f"Could not open camera index {camera_index}.")
        print("Close other apps using the camera, or try: python src/collect_data.py 1")
        return

    print(f"Saving landmarks to: {csv_path}")
    print("Controls: 'n' next sign | 'p' previous sign | SPACE record | 'q' quit")

    window_name = "SYNORA - Stage 3 Data Collection (Landmark Only)"
    current_idx = 0
    is_recording = False
    recorded_rows = []
    target_frames = 0
    active_sequence_id = ""
    status_message = "Ready. Press SPACE to record."
    last_capture_time = 0.0

    try:
        with create_hand_detector() as hands:
            while True:
                success, frame = cap.read()
                if not success or frame is None:
                    print("Error: Failed to read a frame from the camera.")
                    break

                # Mirror BEFORE MediaPipe for handedness-safe Left/Right slots.
                frame = cv2.flip(frame, 1)
                features, results, hand_count = extract_landmarks(frame, hands)
                draw_hand_landmarks(frame, results)

                sign = signs[current_idx]
                label = sign["label"]
                sign_type = sign.get("type", "static")

                # Handle active recording.
                if is_recording:
                    now = time.time()
                    if hand_count == 0:
                        status_message = "Paused: No hand detected. Show your hand."
                    elif sign_type == "dynamic" or (now - last_capture_time) >= 0.08:
                        frame_index = len(recorded_rows)
                        row = make_row(
                            signer_id,
                            label,
                            sign_type,
                            active_sequence_id,
                            frame_index,
                            features,
                        )
                        recorded_rows.append(row)
                        last_capture_time = now

                        if len(recorded_rows) >= target_frames:
                            save_rows_to_csv(csv_path, recorded_rows)
                            is_recording = False

                            if sign_type == "dynamic":
                                added = 1
                                status_message = f"Saved 1 sequence ({target_frames} frames) for {label}."
                            else:
                                added = len(recorded_rows)
                                status_message = f"Saved {added} frames for {label}."

                            signer_totals[signer_id] = signer_totals.get(signer_id, 0) + added
                            sign_totals[label] = sign_totals.get(label, 0) + added
                            pair_key = (signer_id, label)
                            signer_sign_totals[pair_key] = signer_sign_totals.get(pair_key, 0) + added
                            recorded_rows = []

                draw_overlay(
                    frame=frame,
                    signer_id=signer_id,
                    sign=sign,
                    unverified_count=unverified_count,
                    hand_count=hand_count,
                    sign_total=sign_totals.get(label, 0),
                    signer_total=signer_totals.get(signer_id, 0),
                    this_signer_sign_total=signer_sign_totals.get((signer_id, label), 0),
                    is_recording=is_recording,
                    recorded_count=len(recorded_rows),
                    target_count=target_frames,
                    status_message=status_message,
                )

                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    print("Quit key 'q' pressed. Closing collector...")
                    break
                elif key == ord("n") and not is_recording:
                    current_idx = (current_idx + 1) % len(signs)
                    status_message = f"Selected {signs[current_idx]['label']}."
                elif key == ord("p") and not is_recording:
                    current_idx = (current_idx - 1) % len(signs)
                    status_message = f"Selected {signs[current_idx]['label']}."
                elif key == ord(" ") and not is_recording:
                    if hand_count == 0:
                        status_message = "No hand detected! Show your hand first, then press SPACE."
                    else:
                        is_recording = True
                        recorded_rows = []
                        last_capture_time = 0.0
                        if sign_type == "dynamic":
                            target_frames = DYNAMIC_SEQUENCE_FRAMES
                            active_sequence_id = f"{signer_id}_{next_seq_num:04d}"
                            next_seq_num += 1
                        else:
                            target_frames = STATIC_FRAMES_PER_PRESS
                            active_sequence_id = f"{signer_id}_static"
                        status_message = f"Recording {label}..."
    except KeyboardInterrupt:
        print("\nInterrupted from terminal. Closing collector...")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released and window closed.")
        print(f"Total samples saved for {signer_id}: {signer_totals.get(signer_id, 0)}")


def main():
    camera_index = read_camera_index()
    if camera_index is None:
        return

    signs = load_vocabulary()
    if not signs:
        return

    signer_id = ask_signer_and_consent()
    if signer_id is None:
        return

    run_collector(camera_index, signer_id, signs)


if __name__ == "__main__":
    main()
