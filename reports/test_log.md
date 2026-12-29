# SYNORA — Test Checklist & Evaluation Log

> **Honest scope:** Isolated-sign recognition prototype — **NOT** full ISL sentence translation.
> Record only **measured** observations below. Do **not** hardcode or estimate accuracy numbers.

## Environment
- Date:
- Laptop / CPU: Windows, Intel Core 5 210H, 16 GB RAM, CPU only
- Python version (in `.venv`):
- Camera index used:
- Model file (`models/best_model.joblib`): Yes / No
- Model name (from `reports/metrics_summary.json`):
- Signers used in training:
- Vocabulary status: Unverified placeholders / ISLRTC draft (pending qualified signer review) / Verified by qualified ISL signer

---

## Pre-Test Checklist

- [ ] Stage 1: `python src/camera_test.py` opens live mirrored video and quits on `q`.
- [ ] Stage 2: `python src/landmarks.py` detects 1 and 2 hands, draws 21 landmarks, shows FPS and vector size `126`.
- [ ] Stage 3: `python src/collect_data.py` asks for signer ID + `yes` consent, warns about unverified signs, saves landmark-only CSVs.
- [ ] Stage 4: `python src/train.py` refuses with `< 3` signers; with `3+` signers saves `reports/metrics_summary.json` and confusion matrices.
- [ ] Stage 5: `python src/speech.py` speaks offline in a separate thread and shows Tamil fallback notice if Tamil voice is missing.
- [ ] Stage 6: `python src/text_to_sign.py` matches only `config/vocabulary.json` and prints `not available` for unknown words.
- [ ] Stage 7: `python app.py` serves on `127.0.0.1:5000`, supports keyboard tab navigation, shows captions, unverified warning, and privacy notice.
- [ ] Stage 8: `python src/demo_replay.py` replays a recorded landmark CSV without needing a webcam.

---

## Real-World Condition Test Log

Fill in each row using actual observed runs. Keep failed or `"unknown / no sign"` results honest.

| Test ID | Condition | Signer ID (unseen?) | Sign label tested | Trials | Correct | Incorrect | Unknown / no sign | Notes (lag, hand lost, lighting, etc.) |
|---|---|---|---|---:|---:|---:|---:|---|
| T01 | **Unseen signer** (normal room) | | | | | | | |
| T02 | **Different lighting** (brighter / dimmer / side light) | | | | | | | |
| T03 | **Different distance** (closer ~30 cm / farther ~80 cm) | | | | | | | |
| T04 | **Different background** (busy / textured / plain wall) | | | | | | | |

---

## Measured Cross-Signer Summary (Copy from `reports/metrics_summary.txt`)

- Number of signers evaluated:
- Split method: Leave-One-Signer-Out (`Group` split by `signer_id`)
- Best baseline model:
- Mean accuracy across unseen signers:
- Std / min–max accuracy across unseen signers:
- Mean macro-F1 across unseen signers:
- Confusion matrix saved at: `reports/confusion_matrix_best.png`

---

## Issues Found & Next Steps

1.
2.
3.
