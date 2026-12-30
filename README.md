# SYNORA

**SYNORA** is a beginner-friendly, CPU-only prototype for **isolated Indian Sign Language (ISL) sign recognition**, offline text-to-speech, and vocabulary-based word lookup — built with free and open-source Python tools.

> **Honest Scope:** SYNORA recognises **isolated signs** one at a time. It is **NOT** full ISL sentence translation.
> **Vocabulary Warning:** `config/vocabulary.json` contains 17 unverified entries (`"verified": false`). Candidate dynamic labels include `THANK_YOU`, `PLEASE`, `SORRY`, `GOODBYE` and `HELP`. Confirm every sign using the official **ISLRTC ISL dictionary** and a **qualified ISL signer** before treating any output as valid.

---

## Folder Structure

```text
SYNORA/
├── app.py                      # Local Flask web server (127.0.0.1:5000 only)
├── config/vocabulary.json      # Sign labels, type (static/dynamic), verified flag, media path
├── data/raw/                   # Local landmark-only CSVs (gitignored)
├── models/                     # Saved joblib models (gitignored)
├── reports/                    # Metrics, confusion matrix PNGs, test_log.md
├── src/
│   ├── camera_test.py          # Stage 1: Webcam test
│   ├── landmarks.py            # Stage 2: MediaPipe Hands (max 2 hands, 126 normalised values)
│   ├── collect_data.py         # Stage 3: Landmark-only collector with signer ID + consent
│   ├── train.py                # Stage 4: RF / SVM / KNN with Leave-One-Signer-Out split
│   ├── evaluate.py             # Stage 4: Per-class precision/recall/F1 + confusion matrices
│   ├── speech.py               # Stage 5: Offline pyttsx3 TTS (threaded, cooldown, Tamil fallback)
│   ├── predict_live.py         # Stage 5: Live smoothing (10 frames) + confidence threshold
│   ├── text_to_sign.py         # Stage 6: Exact word lookup from vocabulary.json
│   └── demo_replay.py          # Stage 8: Fallback demo replay when webcam is unavailable
├── static/
│   ├── css/style.css           # High-contrast, large-text accessible styling
│   ├── js/app.js               # Keyboard-accessible tab controls and API calls
│   └── reference_media/        # User-added verified reference images/clips
├── templates/index.html        # Two-tab web interface
├── requirements.txt            # Pinned compatible versions for Python 3.12 (Windows)
└── README.md
```

---

## Setup Steps (Windows PowerShell, CPU Only)

1. Use **Python 3.10–3.12** (tested with Python 3.12.10 on Windows):
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python --version
   ```
   *(If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*

2. Install pinned free, open-source packages:
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

---

## Stage-by-Stage Commands

| Stage | Command | Purpose |
|---|---|---|
| Stage 1 | `python src/camera_test.py` | Test webcam live view (`q` to quit; try `1` if camera index 0 fails) |
| Stage 2 | `python src/landmarks.py` | Test MediaPipe Hands, normalisation (126 values), and FPS |
| Stage 3 | `python src/collect_data.py` | Record landmark-only CSVs (`n`/`p` sign, `SPACE` record, `q` quit) |
| Stage 4 | `python src/train.py` | Train RF/SVM/KNN using Leave-One-Signer-Out (**requires 3+ signers**) |
| Stage 4 | `python src/evaluate.py` | Print latest measured cross-signer report from `reports/` |
| Stage 5 | `python src/speech.py` | Test offline `pyttsx3` speech and Tamil-to-English fallback |
| Stage 5 | `python src/predict_live.py` | Live isolated-sign prediction with smoothing, cooldown, and captions |
| Stage 6 | `python src/text_to_sign.py` | Word lookup against `config/vocabulary.json` (`quit` to exit) |
| Stage 7 | `python app.py` | Open local web UI at `http://127.0.0.1:5000` (localhost only) |
| Stage 8 | `python src/demo_replay.py` | Fallback demo mode: replay a recorded CSV without a webcam |

---

## Testing Checklist

Use [reports/test_log.md](reports/test_log.md) to record actual observed tests under:
1. Unseen signer
2. Different lighting
3. Different distance
4. Different background

Report only measured results from `reports/metrics_summary.txt`.

---

## Ethics & Privacy

- **Consent first:** `src/collect_data.py` asks for an anonymous signer ID (`S01`, `S02`, `S03`) and explicit `yes` consent before recording.
- **No video or images stored:** Only normalised hand landmark numbers (126 floats per frame) are saved in `data/raw/*.csv`.
- **Local only:** No cloud services, no paid APIs, and the Flask server binds strictly to `127.0.0.1`.
- **Community verification:** Signs must be sourced from the ISLRTC ISL dictionary and verified by a qualified ISL signer before setting `"verified": true`.

---

## Limitations

- Single-frame baseline models (`RandomForest`, `SVM`, `KNN`) evaluate **static** isolated signs only; recorded dynamic 30-frame sequences are stored by Stage 3 and skipped by Stage 4 baselines.
- Training is refused with fewer than **3 distinct signers** to prevent dishonest, signer-leaked scores.
- Performance depends heavily on lighting, camera distance, background clutter, and hand visibility.
- Offline Tamil speech requires a Tamil voice installed on Windows; otherwise SYNORA falls back to English with a visible notice.
- No accuracy numbers are claimed in this README because accuracy depends strictly on measured cross-signer evaluation runs.

---

## What This Does NOT Do

- It does **NOT** perform full ISL sentence translation or handle ISL grammar/word order.
- It does **NOT** capture facial expressions or non-manual features.
- It does **NOT** invent ISL signs or guess meanings for words missing from `config/vocabulary.json`.
- It does **NOT** upload webcam video, audio, or landmark data to the internet.
- It does **NOT** use any paid API or cloud service.
