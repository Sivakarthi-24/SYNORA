"""
Stage 6 - Text-to-Sign word lookup (realistic version) for SYNORA.

What this file does:
- Lets the user type a word or short phrase.
- Splits the text into individual words and checks ONLY config/vocabulary.json.
- Returns the matching reference image or short video clip from
  static/reference_media/ when available.
- If a word is not in vocabulary.json, returns "not available" and never guesses.
- Always warns when a sign is unverified or when any vocabulary entry is still
  unverified.

IMPORTANT HONEST NOTE:
    This is simple WORD LOOKUP, NOT grammatical ISL translation.
    ISL has its own grammar, word order, and non-manual features.

Run from the project root:
    python src/text_to_sign.py
"""

import json
import os
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
VOCAB_PATH = os.path.join(PROJECT_ROOT, "config", "vocabulary.json")
STATIC_DIR = os.path.join(PROJECT_ROOT, "static")
REFERENCE_MEDIA_DIR = os.path.join(STATIC_DIR, "reference_media")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".webm", ".ogg", ".mov"}

LOOKUP_DISCLAIMER = (
    "Note: This is word lookup only, NOT grammatical ISL translation. "
    "Words not listed in vocabulary.json are shown as 'not available'."
)


def load_vocabulary_entries(vocab_path=VOCAB_PATH):
    """Load sign entries from config/vocabulary.json."""
    if not os.path.exists(vocab_path):
        return [], f"Vocabulary file not found: {vocab_path}"

    try:
        with open(vocab_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError) as error:
        return [], f"Could not read vocabulary.json: {error}"

    signs = data.get("signs", [])
    if not isinstance(signs, list):
        return [], "Invalid vocabulary.json format: 'signs' must be a list."
    return signs, ""


def normalize_word(word):
    """Lowercase and strip surrounding punctuation while keeping underscores."""
    cleaned = word.strip().lower()
    return re.sub(r"^[^a-z0-9_]+|[^a-z0-9_]+$", "", cleaned)


def tokenize_text(text):
    """Split user input into clean words for exact dictionary lookup."""
    if not text or not text.strip():
        return []
    raw_words = text.strip().split()
    return [w for w in (normalize_word(part) for part in raw_words) if w]


def build_lookup_index(signs):
    """
    Build an exact-match dictionary from normalized label -> sign entry.
    Only matches vocabulary.json entries (no guessing or fuzzy matching).
    """
    index = {}
    for sign in signs:
        label = sign.get("label", "")
        key = normalize_word(label)
        if key:
            index[key] = sign
    return index


def detect_media_info(reference_media_value):
    """
    Resolve a reference_media path safely inside static/reference_media/.

    Returns:
        (exists, media_type, static_rel_path, disk_path)
    """
    raw_path = (reference_media_value or "").strip()
    if not raw_path:
        return False, "none", "", ""

    # Accept either "SIGN_01.png", "reference_media/SIGN_01.png",
    # or "static/reference_media/SIGN_01.png".
    cleaned = raw_path.replace("\\", "/")
    if cleaned.startswith("static/reference_media/"):
        filename = cleaned[len("static/reference_media/"):]
    elif cleaned.startswith("reference_media/"):
        filename = cleaned[len("reference_media/"):]
    else:
        filename = cleaned

    # Safety check: prevent leaving static/reference_media/.
    media_root = os.path.abspath(REFERENCE_MEDIA_DIR)
    disk_path = os.path.abspath(os.path.join(media_root, filename))
    if not disk_path.startswith(media_root + os.sep):
        return False, "none", "", ""

    ext = os.path.splitext(disk_path)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        media_type = "image"
    elif ext in VIDEO_EXTENSIONS:
        media_type = "video"
    else:
        media_type = "unknown"

    exists = os.path.isfile(disk_path)
    rel_path = os.path.relpath(disk_path, STATIC_DIR).replace("\\", "/") if exists else ""
    return exists, media_type, rel_path, disk_path


def lookup_phrase(text, vocab_path=VOCAB_PATH):
    """
    Look up each typed word in config/vocabulary.json.

    Returns a dictionary that works for both CLI and Flask (Stage 7).
    """
    signs, error = load_vocabulary_entries(vocab_path)
    if error:
        return {
            "disclaimer": LOOKUP_DISCLAIMER,
            "error": error,
            "unverified_count": None,
            "results": [],
        }

    unverified_count = sum(1 for sign in signs if not sign.get("verified", False))
    index = build_lookup_index(signs)
    words = tokenize_text(text)

    results = []
    for word in words:
        sign = index.get(word)
        if sign is None:
            results.append({
                "word": word,
                "status": "not_available",
                "message": "not available",
                "label": "",
                "display_name": "",
                "verified": False,
                "sign_type": "",
                "media_type": "none",
                "media_url": "",
                "disk_path": "",
            })
            continue

        verified = bool(sign.get("verified", False))
        exists, media_type, rel_path, disk_path = detect_media_info(
            sign.get("reference_media", "")
        )

        if not verified:
            status = "unverified"
            if exists:
                message = "UNVERIFIED entry (pending qualified ISL signer review)."
            else:
                message = "UNVERIFIED entry and no reference media file added yet."
        elif exists and media_type in ("image", "video"):
            status = "available"
            message = "Verified reference media found."
        else:
            status = "missing_media"
            message = "Verified in vocabulary, but reference media file is missing."

        results.append({
            "word": word,
            "status": status,
            "message": message,
            "label": sign.get("label", ""),
            "display_name": sign.get("display_name", sign.get("label", "")),
            "verified": verified,
            "sign_type": sign.get("type", ""),
            "media_type": media_type if exists else "none",
            "media_url": f"/static/{rel_path}" if exists else "",
            "disk_path": disk_path if exists else "",
        })

    return {
        "disclaimer": LOOKUP_DISCLAIMER,
        "error": "",
        "unverified_count": unverified_count,
        "results": results,
    }


def print_lookup_results(response):
    """Display lookup results in clear, beginner-friendly terminal text."""
    print(f"\n{response['disclaimer']}")
    if response["error"]:
        print(f"Error: {response['error']}")
        return

    if response["unverified_count"] and response["unverified_count"] > 0:
        print(
            f"WARNING: {response['unverified_count']} sign(s) in "
            "config/vocabulary.json are UNVERIFIED."
        )

    if not response["results"]:
        print("No words entered. Try typing a label such as: SIGN_01 hello SIGN_11")
        return

    print("\nResults:")
    for item in response["results"]:
        if item["status"] == "not_available":
            print(f"  - '{item['word']}': not available")
        else:
            media_note = item["disk_path"] if item["disk_path"] else "no media file yet"
            print(
                f"  - '{item['word']}' -> {item['label']} "
                f"({item['sign_type']}, verified={item['verified']}) | "
                f"{item['message']} | media: {media_note}"
            )


def main():
    print("\n--- SYNORA Stage 6: Text-to-Sign Word Lookup ---")
    print(LOOKUP_DISCLAIMER)
    print("Type 'quit' to exit.\n")

    while True:
        try:
            user_text = input("Enter a word or phrase: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting text-to-sign lookup.")
            break

        if user_text.lower() == "quit":
            print("Exiting text-to-sign lookup.")
            break

        response = lookup_phrase(user_text)
        print_lookup_results(response)
        print()


if __name__ == "__main__":
    main()
