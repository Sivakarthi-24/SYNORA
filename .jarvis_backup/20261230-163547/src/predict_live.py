"""
Stage 5 - Real-time isolated-sign prediction to text and speech for SYNORA.

What this file does:
- Loads the trained baseline model from models/best_model.joblib.
- Extracts 126 normalised hand landmarks per webcam frame (CPU only).
- Smooths predictions with a majority vote over the last 10 frames.
- Uses a confidence threshold; shows "unknown / no sign" when unsure or
  when no hand is visible.
- Speaks accepted words offline via src/speech.py (separate thread + cooldown)
  so the video preview stays responsive.
- Shows a clear warning if any sign in config/vocabulary.json is unverified.

Note: This is isolated-sign recognition, NOT full ISL sentence translation.

Run from the project root:
    python src/predict_live.py
Or choose a different camera index:
    python src/predict_live.py 1
"""

import json
import os
import sys
import time
from collections import Counter, deque
import cv2
import joblib
import numpy as np

# Allow importing sibling files when run directly: python src/predict_live.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from landmarks import (  # noqa: E402
    create_hand_detector,
    draw_hand_landmarks,
    extract_landmarks,
    open_camera,
)
from speech import SpeechEngine  # noqa: E402

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_model.joblib")
VOCAB_PATH = os.path.join(PROJECT_ROOT, "config", "vocabulary.json")

SMOOTHING_WINDOW = 10
CONFIDENCE_THRESHOLD = 0.60
SPEECH_COOLDOWN_SECONDS = 3.0
UNKNOWN_LABEL = "unknown / no sign"


def load_vocab_info(vocab_path=VOCAB_PATH):
    """Load display names and count of unverified signs from vocabulary.json."""
    if not os.path.exists(vocab_path):
        return {}, None

    try:
        with open(vocab_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError):
        return {}, None

    signs = data.get("signs", [])
    display_map = {
        sign["label"]: sign.get("display_name", sign["label"])
        for sign in signs
        if "label" in sign
    }
    unverified_count = sum(1 for sign in signs if not sign.get("verified", False))
    return display_map, unverified_count


def load_trained_model(model_path=MODEL_PATH):
    """Load the saved joblib model bundle with friendly error messages."""
    if not os.path.exists(model_path):
        print(f"Error: Trained model not found at: {model_path}")
        print("How to fix:")
        print("1. Collect landmark CSVs from at least 3 signers: python src/collect_data.py")
        print("2. Train and save the best baseline model:         python src/train.py")
        print("3. Then run this script again:                     python src/predict_live.py")
        return None

    try:
        artifact = joblib.load(model_path)
    except Exception as error:
        print(f"Error: Could not load model file '{model_path}': {error}")
        return None

    if not isinstance(artifact, dict) or "model" not in artifact:
        print("Error: Saved model file has an unexpected format. Re-run: python src/train.py")
        return None
    return artifact


class SignPredictor:
    """Reusable predictor with 10-frame majority vote smoothing and threshold."""

    def __init__(self, artifact, window_size=SMOOTHING_WINDOW, threshold=CONFIDENCE_THRESHOLD):
        self.model = artifact["model"]
        self.model_name = artifact.get("model_name", "Unknown")
        self.threshold = float(threshold)
        self.history = deque(maxlen=window_size)

    def predict_frame(self, features, hand_count):
        """
        Predict one frame and return (smoothed_label, raw_confidence).

        If no hand is detected or confidence is below threshold, the frame
        votes for "unknown / no sign".
        """
        if hand_count == 0:
            self.history.append(UNKNOWN_LABEL)
            return self._smoothed_label(), 0.0

        sample = np.asarray(features, dtype=np.float32).reshape(1, -1)

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(sample)[0]
            best_idx = int(np.argmax(probabilities))
            confidence = float(probabilities[best_idx])
            raw_label = str(self.model.classes_[best_idx])
        else:
            raw_label = str(self.model.predict(sample)[0])
            confidence = 1.0

        if confidence < self.threshold:
            voted_label = UNKNOWN_LABEL
        else:
            voted_label = raw_label

        self.history.append(voted_label)
        return self._smoothed_label(), confidence

    def _smoothed_label(self):
        """Return the most common prediction in the last N frames."""
        if not self.history:
            return UNKNOWN_LABEL
        most_common_label, _ = Counter(self.history).most_common(1)[0]
        return most_common_label


def read_camera_index():
    """Read an optional camera index from the command line (default is 0)."""
    if len(sys.argv) < 2:
        return 0
    try:
        index = int(sys.argv[1])
    except ValueError:
        print(f"Error: '{sys.argv[1]}' is not a valid camera index.")
        print("Try: python src/predict_live.py 0")
        return None
    if index < 0:
        print("Error: Camera index must be 0 or higher.")
        return None
    return index


def draw_prediction_overlay(
    frame,
    prediction_text,
    confidence,
    fps,
    hand_count,
    last_spoken,
    voice_language,
    unverified_count,
    model_name,
):
    """Draw readable high-contrast overlays on the live video preview."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 165), (20, 20, 20), -1)

    cv2.putText(
        frame,
        f"Sign: {prediction_text} ({confidence * 100:.0f}%)",
        (12, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if prediction_text != UNKNOWN_LABEL else (0, 215, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Last spoken caption: {last_spoken or '-'} | Voice: {voice_language}",
        (12, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )
    cv2.putText(
        frame,
        f"Model: {model_name} | FPS: {fps:.1f} | Hands: {hand_count}/2 | Press 'q' to quit",
        (12, 94),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (200, 255, 200),
        1,
    )
    if unverified_count is not None and unverified_count > 0:
        cv2.putText(
            frame,
            f"WARNING: {unverified_count} sign(s) in vocabulary.json are UNVERIFIED",
            (12, 124),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 215, 255),
            2,
        )
    cv2.putText(
        frame,
        "Isolated-sign recognition only (not full ISL translation)",
        (12, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 210, 210),
        1,
    )


def run_live_prediction(camera_index, artifact):
    """Run live webcam sign recognition with smoothing and offline speech."""
    display_map, unverified_count = load_vocab_info()
    if unverified_count is not None and unverified_count > 0:
        print(
            f"WARNING: {unverified_count} sign(s) in config/vocabulary.json are UNVERIFIED."
        )

    cap = open_camera(camera_index)
    if cap is None:
        print(f"Could not open camera index {camera_index}.")
        print("Close other apps using the camera, or try: python src/predict_live.py 1")
        return

    predictor = SignPredictor(artifact)
    speaker = SpeechEngine(cooldown_seconds=SPEECH_COOLDOWN_SECONDS, prefer_tamil=True)

    window_name = "SYNORA - Stage 5 Live Sign to Text/Speech (Press q to quit)"
    prev_time = time.time()
    print(f"Loaded model: {predictor.model_name}")
    print("Show a trained isolated sign to the webcam. Press 'q' to quit.")

    try:
        with create_hand_detector() as hands:
            while True:
                success, frame = cap.read()
                if not success or frame is None:
                    print("Error: Failed to read a frame from the camera.")
                    break

                frame = cv2.flip(frame, 1)
                features, results, hand_count = extract_landmarks(frame, hands)
                draw_hand_landmarks(frame, results)

                smoothed_label, confidence = predictor.predict_frame(features, hand_count)
                if smoothed_label == UNKNOWN_LABEL:
                    shown_text = UNKNOWN_LABEL
                else:
                    shown_text = display_map.get(smoothed_label, smoothed_label)
                    speaker.speak(shown_text)

                now = time.time()
                elapsed = now - prev_time
                fps = (1.0 / elapsed) if elapsed > 0 else 0.0
                prev_time = now

                draw_prediction_overlay(
                    frame=frame,
                    prediction_text=shown_text,
                    confidence=confidence,
                    fps=fps,
                    hand_count=hand_count,
                    last_spoken=speaker.last_spoken_text,
                    voice_language=speaker.active_language,
                    unverified_count=unverified_count,
                    model_name=predictor.model_name,
                )

                cv2.imshow(window_name, frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    print("Quit key 'q' pressed. Closing...")
                    break
    except KeyboardInterrupt:
        print("\nInterrupted from terminal. Closing...")
    finally:
        speaker.stop()
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released and window closed.")


def main():
    camera_index = read_camera_index()
    if camera_index is None:
        return

    artifact = load_trained_model()
    if artifact is None:
        return

    run_live_prediction(camera_index, artifact)


if __name__ == "__main__":
    main()
