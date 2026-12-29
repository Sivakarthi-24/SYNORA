"""
Stage 5 - Offline text-to-speech helper for SYNORA.

What this file does:
- Speaks predicted words offline using pyttsx3 (no cloud, no paid APIs).
- Runs speech in a separate background thread so the webcam video never freezes.
- Adds a cooldown so the same word is not spoken over and over.
- Checks if a Tamil voice is installed on Windows. If not, falls back to English
  and prints/stores a clear message.
- Keeps the last spoken caption so the UI can show text for all audio output.

Run directly to test speech on your laptop:
    python src/speech.py
"""

import queue
import threading
import time
import pyttsx3


def find_tamil_voice(voices):
    """Return the first installed Tamil voice, or None if none is installed."""
    for voice in voices:
        name = (getattr(voice, "name", "") or "").lower()
        voice_id = (getattr(voice, "id", "") or "").lower()
        languages = getattr(voice, "languages", []) or []
        lang_text = " ".join(str(item).lower() for item in languages)

        if "tamil" in name or "tamil" in voice_id or "ta-in" in lang_text or "ta_in" in lang_text:
            return voice
    return None


def find_english_voice(voices):
    """Return an English voice if available, else the first available voice."""
    for voice in voices:
        name = (getattr(voice, "name", "") or "").lower()
        voice_id = (getattr(voice, "id", "") or "").lower()
        if "english" in name or "en-us" in voice_id or "en-in" in voice_id or "en-gb" in voice_id:
            return voice
    return voices[0] if voices else None


class SpeechEngine:
    """Thread-safe offline speech wrapper with cooldown and Tamil fallback."""

    def __init__(self, cooldown_seconds=3.0, prefer_tamil=True, rate=165):
        self.cooldown_seconds = float(cooldown_seconds)
        self.prefer_tamil = bool(prefer_tamil)
        self.rate = int(rate)

        self._queue = queue.Queue()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._last_word = None
        self._last_spoken_time = 0.0
        self._lock = threading.Lock()

        # Public status values (also displayed as captions in Stage 7).
        self.last_spoken_text = ""
        self.active_language = "unknown"
        self.voice_notice = ""
        self.available = True

        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def _configure_engine(self):
        """Initialise pyttsx3 inside the background thread (required on Windows)."""
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        voices = engine.getProperty("voices") or []

        if self.prefer_tamil:
            tamil_voice = find_tamil_voice(voices)
            if tamil_voice is not None:
                engine.setProperty("voice", tamil_voice.id)
                self.active_language = "Tamil"
                self.voice_notice = f"Using Tamil voice: {tamil_voice.name}"
                print(f"[Speech] {self.voice_notice}")
                return engine

            # No Tamil voice installed -> fall back to English with a clear message.
            english_voice = find_english_voice(voices)
            if english_voice is not None:
                engine.setProperty("voice", english_voice.id)
            self.active_language = "English (fallback)"
            self.voice_notice = (
                "Tamil voice is not installed on this system. "
                "Falling back to English offline voice."
            )
            print(f"[Speech] Notice: {self.voice_notice}")
            return engine

        english_voice = find_english_voice(voices)
        if english_voice is not None:
            engine.setProperty("voice", english_voice.id)
        self.active_language = "English"
        self.voice_notice = "Using English offline voice."
        print(f"[Speech] {self.voice_notice}")
        return engine

    def _worker_loop(self):
        """Background thread loop that speaks queued words without blocking video."""
        try:
            engine = self._configure_engine()
        except Exception as error:
            self.available = False
            self.active_language = "Unavailable (captions only)"
            self.voice_notice = f"Offline speech unavailable: {error}"
            print(f"[Speech] Warning: {self.voice_notice}")
            self._ready_event.set()
            return

        self._ready_event.set()

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if text is None:
                break

            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as error:
                print(f"[Speech] Warning: Could not speak '{text}': {error}")

    def speak(self, text):
        """
        Queue text to be spoken if cooldown has passed for that word.

        Returns True if the word was queued, False if skipped by cooldown or empty.
        """
        cleaned = (text or "").strip()
        if not cleaned or cleaned.lower() == "unknown / no sign":
            return False

        now = time.time()
        with self._lock:
            is_same_word = cleaned == self._last_word
            in_cooldown = (now - self._last_spoken_time) < self.cooldown_seconds
            if is_same_word and in_cooldown:
                return False

            self._last_word = cleaned
            self._last_spoken_time = now
            self.last_spoken_text = cleaned

        if self.available:
            self._queue.put(cleaned)
        return True

    def stop(self):
        """Stop the background speech thread cleanly."""
        self._stop_event.set()
        self._queue.put(None)
        self._thread.join(timeout=2.0)


def main():
    """Quick standalone test for offline speech and Tamil voice check."""
    print("Testing SYNORA offline speech (pyttsx3)...")
    speaker = SpeechEngine(cooldown_seconds=2.0, prefer_tamil=True)
    # Wait up to 5 seconds for Windows pyttsx3 voice check to finish.
    speaker._ready_event.wait(timeout=5.0)
    print(f"Active voice mode: {speaker.active_language}")
    print(f"Notice: {speaker.voice_notice}")

    speaker.speak("SYNORA offline speech test is working.")
    # Give background thread time to finish speaking.
    time.sleep(4.0)
    speaker.stop()
    print("Speech test finished.")


if __name__ == "__main__":
    main()
