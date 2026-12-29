"""
Stage 1 - Webcam test for SYNORA.

What this file does:
- Opens your laptop's webcam using OpenCV.
- Shows a live mirrored video window.
- Closes cleanly when you press the 'q' key.

Run from the project root:
    python src/camera_test.py
Or test another camera index (for example, 1):
    python src/camera_test.py 1
"""

import sys
import cv2


def read_camera_index():
    """Read an optional camera index from the command line (default is 0)."""
    if len(sys.argv) < 2:
        return 0

    raw_value = sys.argv[1]
    try:
        index = int(raw_value)
    except ValueError:
        print(f"Error: '{raw_value}' is not a valid camera index number.")
        print("Try running: python src/camera_test.py 0")
        return None

    if index < 0:
        print("Error: Camera index must be 0 or higher (for example: 0, 1, 2).")
        return None

    return index


def print_camera_troubleshooting(camera_index):
    """Print beginner-friendly steps when the webcam cannot be opened."""
    print(f"\nCould not open camera index {camera_index}.")
    print("\nTroubleshooting tips:")
    print("1. Wrong camera index:")
    print("   - Built-in webcams are usually index 0, sometimes 1 or 2.")
    print("   - Try: python src/camera_test.py 1")
    print("   - Or:  python src/camera_test.py 2")
    print("2. Camera is already in use:")
    print("   - Close apps that use the webcam (Zoom, Teams, Discord, browser tabs, Windows Camera).")
    print("   - Check Windows Settings -> Privacy & security -> Camera and make sure")
    print("     desktop apps are allowed to access your camera.")
    print("3. Hardware / driver issue:")
    print("   - Unplug and replug any external webcam, or check if a privacy shutter/key is enabled.")


def open_camera(camera_index):
    """Try to open the webcam on Windows using DirectShow first, then default."""
    # CAP_DSHOW usually starts faster and gives fewer warnings on Windows laptops.
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if cap.isOpened():
        return cap

    # Clean up failed attempt before trying the default backend.
    cap.release()
    cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        return cap

    cap.release()
    return None


def run_camera_test(camera_index):
    """Display live webcam frames until the user presses 'q'."""
    cap = open_camera(camera_index)
    if cap is None:
        print_camera_troubleshooting(camera_index)
        return

    print(f"Camera {camera_index} opened successfully.")
    print("A video window should appear. Press 'q' (with the window selected) to quit.")

    window_name = "SYNORA - Stage 1 Camera Test (Press q to quit)"

    try:
        while True:
            # Read one frame from the webcam.
            success, frame = cap.read()
            if not success or frame is None:
                print("\nError: Camera opened, but failed to read a video frame.")
                print("Another app may have taken over the camera. Close other apps and retry.")
                break

            # Flip horizontally so the preview acts like a mirror.
            frame = cv2.flip(frame, 1)

            # Draw a short text hint at the top-left corner of the video.
            label = f"Camera {camera_index} | Press 'q' to quit"
            cv2.putText(
                frame,
                label,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.imshow(window_name, frame)

            # Wait 1 millisecond for a key press. '& 0xFF' keeps it compatible across systems.
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Quit key 'q' pressed. Closing camera...")
                break
    except KeyboardInterrupt:
        print("\nInterrupted from terminal. Closing camera...")
    finally:
        # Always release the webcam so other apps can use it again.
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released and window closed.")


def main():
    camera_index = read_camera_index()
    if camera_index is None:
        return
    run_camera_test(camera_index)


if __name__ == "__main__":
    main()
