"""
Stage 2 - Hand landmark extraction and normalisation for SYNORA.

What this file does:
- Opens your webcam and runs MediaPipe Hands (maximum 2 hands) on CPU.
- Draws the 21 hand landmarks and connections on the live video.
- Normalises each hand so position and distance from the camera matter less:
    1. Subtract the wrist position (landmark 0) from every landmark.
    2. Divide by hand size (largest distance from the wrist to any landmark).
- Returns a fixed-length vector of 126 numbers (2 hands x 21 landmarks x 3 coords):
    - Indices  0..62  -> Left hand  (63 zeros if missing)
    - Indices 63..125 -> Right hand (63 zeros if missing)
- Shows live FPS (frames per second) and how many hands are detected.

Handedness-safe note:
- MediaPipe assumes a selfie-style mirrored image when deciding Left vs Right.
- We flip the frame horizontally (cv2.flip(frame, 1)) BEFORE calling MediaPipe,
  so your real left hand goes into the Left slot (0..62) and your real right
  hand goes into the Right slot (63..125).

Run from the project root:
    python src/landmarks.py
Or choose a different camera index:
    python src/landmarks.py 1
"""

import sys
import time
import cv2
import mediapipe as mp
import numpy as np

# Fixed layout constants (reused by later stages).
NUM_LANDMARKS_PER_HAND = 21
NUM_COORDS_PER_LANDMARK = 3  # (x, y, z)
VALUES_PER_HAND = NUM_LANDMARKS_PER_HAND * NUM_COORDS_PER_LANDMARK  # 63
FEATURE_VECTOR_SIZE = VALUES_PER_HAND * 2  # 126 (Left + Right)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def create_hand_detector(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
):
    """Create a MediaPipe Hands detector configured for real-time CPU use."""
    return mp_hands.Hands(
        static_image_mode=static_image_mode,
        max_num_hands=max_num_hands,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )


def normalise_hand_landmarks(hand_landmarks):
    """
    Convert 21 MediaPipe landmarks into 63 normalised numbers.

    Steps:
    1. Read the (x, y, z) coordinates into a (21, 3) NumPy array.
    2. Subtract landmark 0 (the wrist) so the hand is centred at (0, 0, 0).
    3. Divide by the largest distance from the wrist to any landmark so a
       hand close to the camera and a hand far away look similar.
    """
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )

    # Shift origin to the wrist.
    wrist = coords[0].copy()
    coords = coords - wrist

    # Calculate hand size as the maximum 3D distance from the wrist.
    distances = np.linalg.norm(coords, axis=1)
    hand_size = float(np.max(distances))

    # Avoid dividing by zero if all points collapse onto the wrist.
    if hand_size > 1e-6:
        coords = coords / hand_size

    return coords.flatten()  # Shape: (63,)


def build_feature_vector(results):
    """
    Build a fixed 126-value vector using a handedness-safe layout.

    Slot 0 (indices  0..62 ): Left hand
    Slot 1 (indices 63..125): Right hand

    If a hand is missing, its 63 values stay as zeros.
    If MediaPipe mistakenly gives both hands the same label, we keep the
    higher-confidence hand in its matching slot and place the other in the
    remaining empty slot so no hand data is lost.
    """
    left_slot = None
    right_slot = None
    left_score = -1.0
    right_score = -1.0
    overflow = []

    if results.multi_hand_landmarks and results.multi_handedness:
        pairs = zip(results.multi_hand_landmarks, results.multi_handedness)
        for hand_landmarks, handedness in pairs:
            label = handedness.classification[0].label  # "Left" or "Right"
            score = float(handedness.classification[0].score)
            features = normalise_hand_landmarks(hand_landmarks)

            if label == "Left":
                if left_slot is None:
                    left_slot, left_score = features, score
                elif score > left_score:
                    overflow.append(left_slot)
                    left_slot, left_score = features, score
                else:
                    overflow.append(features)
            else:  # "Right"
                if right_slot is None:
                    right_slot, right_score = features, score
                elif score > right_score:
                    overflow.append(right_slot)
                    right_slot, right_score = features, score
                else:
                    overflow.append(features)

    # Put any duplicate-label hand into the empty slot (if one is free).
    for extra in overflow:
        if left_slot is None:
            left_slot = extra
        elif right_slot is None:
            right_slot = extra

    if left_slot is None:
        left_slot = np.zeros(VALUES_PER_HAND, dtype=np.float32)
    if right_slot is None:
        right_slot = np.zeros(VALUES_PER_HAND, dtype=np.float32)

    return np.concatenate([left_slot, right_slot])  # Shape: (126,)


def extract_landmarks(frame_bgr, hands):
    """
    Run MediaPipe Hands on a mirrored BGR webcam frame.

    Returns:
        features (np.ndarray): shape (126,), zero-padded for missing hands.
        results: raw MediaPipe results object (used for drawing landmarks).
        hand_count (int): number of hands detected (0, 1, or 2).
    """
    # OpenCV uses BGR colours; MediaPipe expects RGB.
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb.flags.writeable = False  # Small speed boost on CPU.
    results = hands.process(frame_rgb)

    features = build_feature_vector(results)
    hand_count = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
    return features, results, hand_count


def draw_hand_landmarks(frame_bgr, results):
    """Draw detected hand landmarks and connections onto the video frame."""
    if not results.multi_hand_landmarks:
        return

    for hand_landmarks in results.multi_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame_bgr,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style(),
        )


def read_camera_index():
    """Read an optional camera index from the command line (default is 0)."""
    if len(sys.argv) < 2:
        return 0
    try:
        index = int(sys.argv[1])
    except ValueError:
        print(f"Error: '{sys.argv[1]}' is not a valid camera index.")
        print("Try: python src/landmarks.py 0")
        return None
    if index < 0:
        print("Error: Camera index must be 0 or higher.")
        return None
    return index


def open_camera(camera_index):
    """Try opening the webcam using DirectShow first on Windows, then default."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if cap.isOpened():
        return cap
    cap.release()

    cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        return cap
    cap.release()
    return None


def draw_status_overlay(frame, fps, hand_count):
    """Show FPS, detected hands, and vector size on the top-left of the video."""
    status = "No hand detected" if hand_count == 0 else f"Hands: {hand_count}/2"
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | {status}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"Vector size: {FEATURE_VECTOR_SIZE} | Press 'q' to quit",
        (15, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )


def run_landmark_preview(camera_index):
    """Live preview showing hand landmarks, handedness slots, and FPS."""
    cap = open_camera(camera_index)
    if cap is None:
        print(f"Could not open camera index {camera_index}.")
        print("Close other apps using the camera, or try: python src/landmarks.py 1")
        return

    print(f"Camera {camera_index} opened. Starting MediaPipe Hands (max 2 hands)...")
    print("Show one or two hands to the webcam. Press 'q' to quit.")

    window_name = "SYNORA - Stage 2 Hand Landmarks (Press q to quit)"
    prev_time = time.time()

    try:
        with create_hand_detector() as hands:
            while True:
                success, frame = cap.read()
                if not success or frame is None:
                    print("Error: Failed to read a frame from the camera.")
                    break

                # Flip BEFORE MediaPipe so handedness labels match your real hands.
                frame = cv2.flip(frame, 1)

                features, results, hand_count = extract_landmarks(frame, hands)
                draw_hand_landmarks(frame, results)

                # Calculate simple FPS.
                now = time.time()
                elapsed = now - prev_time
                fps = (1.0 / elapsed) if elapsed > 0 else 0.0
                prev_time = now

                # Safety check: feature vector must always be 126 numbers.
                assert features.shape == (FEATURE_VECTOR_SIZE,)
                draw_status_overlay(frame, fps, hand_count)

                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("Quit key 'q' pressed. Closing...")
                    break
    except KeyboardInterrupt:
        print("\nInterrupted from terminal. Closing...")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released and window closed.")


def main():
    camera_index = read_camera_index()
    if camera_index is None:
        return
    run_landmark_preview(camera_index)


if __name__ == "__main__":
    main()
