"""
Stage 7 - Local Flask web interface for SYNORA.

What this file does:
- Serves a two-tab accessible web UI on localhost ONLY (127.0.0.1:5000):
    1. Sign to Text/Speech (live webcam MJPEG stream + captions + speech status)
    2. Text to Sign        (word lookup against config/vocabulary.json)
- Runs 100% locally on CPU. No cloud, no paid APIs, no external uploads.
- Shows a clear warning while any sign in vocabulary.json is unverified.
- Never describes isolated-sign recognition as full ISL sentence translation.

If models/best_model.joblib does not exist yet, the camera tab still works in
landmark-preview mode and explains how to train the model honestly.

Run from the project root:
    python app.py
Then open in your browser:
    http://127.0.0.1:5000
"""

import atexit
import os
import sys
import threading
import time
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

# Allow importing modules from src/.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from landmarks import (  # noqa: E402
    create_hand_detector,
    draw_hand_landmarks,
    extract_landmarks,
    open_camera,
)
from predict_live import (  # noqa: E402
    SPEECH_COOLDOWN_SECONDS,
    UNKNOWN_LABEL,
    SignPredictor,
    load_trained_model,
    load_vocab_info,
)
from speech import SpeechEngine  # noqa: E402
from text_to_sign import LOOKUP_DISCLAIMER, lookup_phrase  # noqa: E402

app = Flask(__name__)


class LiveSessionState:
    """Thread-safe state shared between Flask routes and the webcam stream."""

    def __init__(self):
        self.lock = threading.Lock()
        self.stream_lock = threading.Lock()
        self.stream_generation = 0
        self.streaming = False
        self.camera_index = 0
        self.prediction = UNKNOWN_LABEL
        self.confidence = 0.0
        self.hand_count = 0
        self.fps = 0.0
        self.last_spoken = ""
        self.status_message = "Camera stopped. Press Start Camera to begin."
        self.model_loaded = False
        self.model_name = "None (preview mode)"
        self.voice_language = "Not started"
        self.voice_notice = "Speech starts when the camera starts."
        self.speaker = None

    def to_dict(self):
        with self.lock:
            return {
                "streaming": self.streaming,
                "prediction": self.prediction,
                "confidence": round(self.confidence, 3),
                "hand_count": self.hand_count,
                "fps": round(self.fps, 1),
                "last_spoken": self.last_spoken,
                "status_message": self.status_message,
                "model_loaded": self.model_loaded,
                "model_name": self.model_name,
                "voice_language": self.voice_language,
                "voice_notice": self.voice_notice,
            }

    def ensure_speaker(self):
        with self.lock:
            if self.speaker is None:
                self.speaker = SpeechEngine(
                    cooldown_seconds=SPEECH_COOLDOWN_SECONDS,
                    prefer_tamil=True,
                )
            return self.speaker

    def stop_all(self):
        with self.lock:
            self.streaming = False
            self.status_message = "Camera stopped. Press Start Camera to begin."
            speaker = self.speaker
            self.speaker = None
        if speaker is not None:
            speaker.stop()


state = LiveSessionState()
atexit.register(state.stop_all)


def make_message_frame(line1, line2=""):
    """Create a simple high-contrast JPEG frame for camera errors."""
    canvas = np.zeros((360, 640, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 20)
    cv2.putText(
        canvas,
        line1,
        (28, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 215, 255),
        2,
    )
    if line2:
        cv2.putText(
            canvas,
            line2,
            (28, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
    ok, buffer = cv2.imencode(".jpg", canvas)
    return buffer.tobytes() if ok else b""


def generate_video_stream():
    """Yield live webcam frames as an MJPEG stream (local CPU only)."""
    # Only one camera stream may run at a time. A second Start request must
    # not open the camera again or reset state.streaming for the live stream.
    if not state.stream_lock.acquire(timeout=1.5):
        jpg = make_message_frame(
            "Camera stream already active",
            "Stop the current stream before starting again.",
        )
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        return

    with state.lock:
        generation = state.stream_generation

    cap = None
    try:
        display_map, _ = load_vocab_info()
        artifact = load_trained_model()
        predictor = SignPredictor(artifact) if artifact is not None else None
        speaker = state.ensure_speaker()

        cap = open_camera(state.camera_index)
        if cap is None:
            msg = f"Could not open camera index {state.camera_index}."
            with state.lock:
                state.streaming = False
                state.status_message = msg + " Close other camera apps and retry."
            jpg = make_message_frame(msg, "Close Zoom/Teams/Camera app and retry.")
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            return

        with state.lock:
            state.model_loaded = predictor is not None
            state.model_name = predictor.model_name if predictor else "None (landmark preview)"
            state.status_message = (
                "Camera active — live isolated-sign recognition."
                if predictor
                else "Camera active — no trained model yet (landmark preview only)."
            )

        prev_time = time.time()
        with create_hand_detector() as hands:
            while True:
                with state.lock:
                    if not state.streaming or state.stream_generation != generation:
                        break

                success, frame = cap.read()
                if not success or frame is None:
                    with state.lock:
                        state.status_message = "Error: Failed to read a frame from the camera."
                    break

                frame = cv2.flip(frame, 1)
                features, results, hand_count = extract_landmarks(frame, hands)
                draw_hand_landmarks(frame, results)

                if predictor is not None:
                    smoothed_label, confidence = predictor.predict_frame(features, hand_count)
                    if smoothed_label == UNKNOWN_LABEL:
                        shown_text = UNKNOWN_LABEL
                    else:
                        shown_text = display_map.get(smoothed_label, smoothed_label)
                        speaker.speak(shown_text)
                else:
                    shown_text = "No trained model (preview only)"
                    confidence = 0.0

                now = time.time()
                elapsed = now - prev_time
                fps = (1.0 / elapsed) if elapsed > 0 else 0.0
                prev_time = now

                with state.lock:
                    state.prediction = shown_text
                    state.confidence = confidence
                    state.hand_count = hand_count
                    state.fps = fps
                    state.last_spoken = speaker.last_spoken_text
                    state.voice_language = speaker.active_language
                    state.voice_notice = speaker.voice_notice

                ok, buffer = cv2.imencode(".jpg", frame)
                if not ok:
                    continue
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )
    finally:
        if cap is not None:
            cap.release()
        with state.lock:
            # A newer Start may already own the session; never clear its state.
            if state.stream_generation == generation:
                state.streaming = False
                state.fps = 0.0
                state.hand_count = 0
                if state.status_message.startswith(("Camera active", "Starting")):
                    state.status_message = "Camera stopped. Press Start Camera to begin."
        state.stream_lock.release()


@app.route("/")
def index():
    """Render the main two-tab accessible SYNORA page."""
    _, unverified_count = load_vocab_info()
    return render_template(
        "index.html",
        unverified_count=unverified_count if unverified_count is not None else 0,
        lookup_disclaimer=LOOKUP_DISCLAIMER,
    )


@app.route("/api/start", methods=["POST"])
def api_start():
    """Start the local webcam recognition stream."""
    with state.lock:
        if not state.streaming:
            state.stream_generation += 1
            state.streaming = True
            state.status_message = "Starting local webcam stream..."
    return jsonify(state.to_dict())


@app.route("/api/stop", methods=["POST"])
def api_stop():
    """Stop the local webcam recognition stream and release resources."""
    state.stop_all()
    return jsonify(state.to_dict())


@app.route("/api/status")
def api_status():
    """Return latest live prediction, captions, and voice notice."""
    return jsonify(state.to_dict())


@app.route("/video_feed")
def video_feed():
    """MJPEG webcam stream endpoint (localhost only)."""
    with state.lock:
        is_active = state.streaming
    if not is_active:
        jpg = make_message_frame("Camera is stopped", "Click 'Start Camera' to begin.")
        return Response(jpg, mimetype="image/jpeg")

    return Response(
        generate_video_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/lookup", methods=["POST"])
def api_lookup():
    """Look up words strictly inside config/vocabulary.json."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    text = payload.get("text", "")
    if not isinstance(text, str):
        return jsonify({"error": "'text' must be a string."}), 400

    result = lookup_phrase(text)
    return jsonify(result)


if __name__ == "__main__":
    print("\n--- SYNORA Stage 7: Local Web Interface ---")
    print("Privacy: Runs strictly on localhost (127.0.0.1). No cloud uploads.")
    print("Open in your browser: http://127.0.0.1:5000")
    print("Press Ctrl+C in this terminal to stop the server.\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
