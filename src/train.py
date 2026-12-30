"""
Stage 4 - Train baseline models with honest signer-independent evaluation.

What this file does:
- Loads all landmark CSV files from data/raw/.
- Refuses to run if there are fewer than 3 unique signers.
- Trains 3 beginner-friendly baseline models on CPU:
    1. Random Forest
    2. SVM (with StandardScaler)
    3. KNN (with StandardScaler)
- Evaluates every model using Leave-One-Signer-Out cross-validation
  (never a random frame split!).
- Saves confusion matrix PNGs and measured metrics into reports/.
- Saves the best model (by mean held-out signer macro-F1) with joblib
  to models/best_model.joblib.

WHY WE NEVER SPLIT BY RANDOM FRAME (Data Leakage Explained):
    When you record 20 frames of a sign in one sitting, consecutive frames
    from the same person look almost identical (same hand size, lighting,
    camera angle, and background). If you split frames randomly into train
    and test sets, the model sees nearly identical copies of the test frames
    during training and simply memorises the signer instead of learning the
    sign. That causes fake, inflated test scores ("data leakage").
    By splitting by SIGNER (Leave-One-Signer-Out), the test signer is 100%
    unseen during training, giving an honest measure of real-world behaviour.

Run from the project root:
    python src/train.py
"""

import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Allow importing src/evaluate.py and src/landmarks.py when run directly.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from evaluate import (  # noqa: E402
    REPORTS_DIR,
    compute_per_class_report,
    save_confusion_matrix,
    save_metrics_report,
    summarize_signer_scores,
)
from landmarks import FEATURE_VECTOR_SIZE  # noqa: E402

RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")
VOCAB_PATH = os.path.join(PROJECT_ROOT, "config", "vocabulary.json")

FEATURE_COLUMNS = [f"f{i}" for i in range(FEATURE_VECTOR_SIZE)]
REQUIRED_COLUMNS = ["signer_id", "label", "sign_type"] + FEATURE_COLUMNS
MIN_SIGNERS = 3


def count_unverified_signs(vocab_path=VOCAB_PATH):
    """Return how many signs in vocabulary.json are still unverified."""
    if not os.path.exists(vocab_path):
        return None
    try:
        with open(vocab_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        signs = data.get("signs", [])
        return sum(1 for sign in signs if not sign.get("verified", False))
    except (json.JSONDecodeError, OSError):
        return None


def load_landmark_data(raw_dir=RAW_DATA_DIR):
    """Load static landmark frames from all CSV files in data/raw/."""
    if not os.path.isdir(raw_dir):
        print(f"Error: Data folder not found: {raw_dir}")
        return None, None, None

    csv_files = sorted(
        os.path.join(raw_dir, name)
        for name in os.listdir(raw_dir)
        if name.endswith(".csv")
    )
    if not csv_files:
        print(f"Error: No CSV files found in {raw_dir}.")
        print("Collect data first using: python src/collect_data.py")
        return None, None, None

    frames = []
    for path in csv_files:
        try:
            df = pd.read_csv(
                path,
                dtype={"signer_id": str, "label": str, "sign_type": str},
            )
        except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
            print(f"Warning: Could not read {path}: {error}")
            continue

        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            print(f"Warning: Skipping {os.path.basename(path)} (missing columns: {missing[:5]})")
            continue

        if df.empty:
            print(f"Skipping empty CSV (no recorded rows): {os.path.basename(path)}")
            continue

        frames.append(df)

    if not frames:
        print("Error: No valid landmark CSV files with recorded rows could be loaded.")
        return None, None, None

    data = pd.concat(frames, ignore_index=True)

    # Keep metadata as clean text: zero-padded IDs like "01" must not become
    # integers, and signer IDs must match case-insensitively (S01 == s01).
    data["signer_id"] = data["signer_id"].fillna("").astype(str).str.strip().str.upper()
    data["label"] = data["label"].fillna("").astype(str).str.strip()
    data["sign_type"] = data["sign_type"].fillna("").astype(str).str.strip().str.lower()
    data = data[(data["signer_id"] != "") & (data["label"] != "")].copy()
    if data.empty:
        print("Error: No landmark rows with a signer_id and label were found.")
        return None, None, None

    # Note: Baseline single-frame classifiers (RF, SVM, KNN) use static signs.
    dynamic_count = int((data["sign_type"] == "dynamic").sum())
    if dynamic_count > 0:
        print(
            f"Note: Skipping {dynamic_count} dynamic-sequence frame row(s). "
            "Stage 4 baseline models train on static single-frame signs only."
        )
    data = data[data["sign_type"] == "static"].copy()
    if data.empty:
        print("Error: No static landmark rows found (dynamic rows are not trained in Stage 4).")
        return None, None, None

    # Remove any rows with non-numeric, NaN, or infinite feature values.
    features = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    valid_rows = features.notna().all(axis=1)
    dropped = int((~valid_rows).sum())
    if dropped:
        print(f"Warning: Skipping {dropped} row(s) with missing or invalid landmark values.")
    data = data.loc[valid_rows].copy()
    data[FEATURE_COLUMNS] = features.loc[valid_rows]
    if data.empty:
        print("Error: No valid static landmark rows found after cleaning.")
        print("Record the configured static signs from config/vocabulary.json with: python src/collect_data.py")
        return None, None, None

    X = data[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = data["label"].to_numpy()
    groups = data["signer_id"].to_numpy()
    return X, y, groups


def check_dataset_requirements(y, groups, min_signers=MIN_SIGNERS):
    """Refuse to train if fewer than 3 signers or fewer than 2 classes exist."""
    unique_signers = sorted(set(groups.tolist()))
    if len(unique_signers) < min_signers:
        print("\nWARNING: Training refused!")
        print(
            f"Found only {len(unique_signers)} signer(s): {unique_signers or 'none'}. "
            f"At least {min_signers} distinct signers are required for honest "
            "signer-independent evaluation (Leave-One-Signer-Out)."
        )
        print("Collect landmark CSVs from more signers using: python src/collect_data.py")
        return False

    unique_labels = sorted(set(y.tolist()))
    if len(unique_labels) < 2:
        print("\nWARNING: Training refused!")
        print(
            f"Found only {len(unique_labels)} sign label(s): {unique_labels}. "
            "At least 2 different sign labels are required to train a classifier."
        )
        return False

    # Every Leave-One-Signer-Out fold must leave at least 2 labels in training.
    for held_out in unique_signers:
        other_labels = sorted(set(y[groups != held_out].tolist()))
        if len(other_labels) < 2:
            print("\nWARNING: Training refused!")
            print(
                f"When signer '{held_out}' is held out, the remaining signers have "
                f"only {len(other_labels)} sign label(s): {other_labels}. "
                "Each evaluation fold needs at least 2 labels to train a classifier."
            )
            print(
                "Record another distinct sign from the other signers using: "
                "python src/collect_data.py"
            )
            return False

    return True


def build_baseline_models():
    """Create the three baseline CPU-friendly models."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", probability=True, random_state=42)),
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ]),
    }


def evaluate_model_loso(model_name, model, X, y, groups, labels):
    """
    Evaluate one model using Leave-One-Signer-Out cross-validation.

    Each fold holds out ALL frames from one signer as the test set and trains
    only on the remaining signers. This avoids signer-level data leakage.
    """
    splitter = LeaveOneGroupOut()
    all_true = []
    all_pred = []
    signer_accuracies = []
    signer_macro_f1s = []
    per_signer_folds = []

    for train_idx, test_idx in splitter.split(X, y, groups):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        held_out_signer = str(groups[test_idx][0])

        fold_model = clone(model)
        fold_model.fit(X_train, y_train)
        y_pred = fold_model.predict(X_test)

        fold_acc = float(accuracy_score(y_test, y_pred))
        fold_f1 = float(
            f1_score(y_test, y_pred, average="macro", labels=labels, zero_division=0)
        )

        all_true.extend(y_test.tolist())
        all_pred.extend(y_pred.tolist())
        signer_accuracies.append(fold_acc)
        signer_macro_f1s.append(fold_f1)
        per_signer_folds.append({
            "signer": held_out_signer,
            "samples": int(len(test_idx)),
            "accuracy": fold_acc,
            "macro_f1": fold_f1,
        })

    report_dict, report_text = compute_per_class_report(all_true, all_pred, labels)

    # Save confusion matrix PNG for this model.
    cm_path = os.path.join(REPORTS_DIR, f"confusion_matrix_{model_name.lower()}.png")
    save_confusion_matrix(
        all_true,
        all_pred,
        labels,
        cm_path,
        title=f"{model_name} - Unseen Signers (Leave-One-Signer-Out)",
    )

    return {
        "y_true": all_true,
        "y_pred": all_pred,
        "signer_accuracy": summarize_signer_scores(signer_accuracies),
        "signer_macro_f1": summarize_signer_scores(signer_macro_f1s),
        "per_signer_folds": per_signer_folds,
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix_path": cm_path,
    }


def save_best_model(best_name, best_estimator, X, y, labels, signers, unverified_count):
    """
    Fit the winning baseline on all available signer data for Stage 5 live use
    and save it with joblib. Training accuracy is intentionally NOT saved.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    final_model = clone(best_estimator)
    final_model.fit(X, y)

    artifact = {
        "model": final_model,
        "model_name": best_name,
        "labels": labels,
        "feature_columns": FEATURE_COLUMNS,
        "feature_size": FEATURE_VECTOR_SIZE,
        "signers": signers,
        "unverified_signs_at_training": unverified_count,
    }
    joblib.dump(artifact, BEST_MODEL_PATH)
    return BEST_MODEL_PATH


def main():
    print("\n--- SYNORA Stage 4: Training & Honest Evaluation ---")

    unverified_count = count_unverified_signs()
    if unverified_count is not None and unverified_count > 0:
        print(
            f"WARNING: {unverified_count} sign(s) in config/vocabulary.json are UNVERIFIED. "
            "Results on unverified placeholders are only pipeline tests."
        )

    X, y, groups = load_landmark_data()
    if X is None:
        return

    if not check_dataset_requirements(y, groups, min_signers=MIN_SIGNERS):
        return

    labels = sorted(set(y.tolist()))
    signers = sorted(set(groups.tolist()))
    print(f"Loaded {len(X)} static frames across {len(signers)} signers: {signers}")
    print(f"Sign labels ({len(labels)}): {labels}\n")

    models = build_baseline_models()
    model_results = {}
    best_name = None
    best_macro_f1 = -1.0

    for name, model in models.items():
        print(f"Evaluating {name} with Leave-One-Signer-Out...")
        result = evaluate_model_loso(name, model, X, y, groups, labels)
        mean_f1 = result["signer_macro_f1"]["mean"]

        # Remove raw prediction lists before saving JSON summary.
        model_results[name] = {
            "signer_accuracy": result["signer_accuracy"],
            "signer_macro_f1": result["signer_macro_f1"],
            "per_signer_folds": result["per_signer_folds"],
            "classification_report": result["classification_report"],
            "classification_report_text": result["classification_report_text"],
            "confusion_matrix_path": result["confusion_matrix_path"],
        }

        if mean_f1 > best_macro_f1:
            best_macro_f1 = mean_f1
            best_name = name
            best_y_true = result["y_true"]
            best_y_pred = result["y_pred"]

    # Save a convenient confusion matrix image for the winning model.
    best_cm_path = os.path.join(REPORTS_DIR, "confusion_matrix_best.png")
    save_confusion_matrix(
        best_y_true,
        best_y_pred,
        labels,
        best_cm_path,
        title=f"Best Model ({best_name}) - Leave-One-Signer-Out",
    )

    summary = {
        "split_method": "Leave-One-Signer-Out (Group split by signer_id)",
        "signers": signers,
        "labels": labels,
        "total_samples": int(len(X)),
        "best_model": best_name,
        "best_confusion_matrix_path": best_cm_path,
        "models": model_results,
    }

    report_text = save_metrics_report(summary)
    print("\n" + report_text)

    saved_path = save_best_model(
        best_name=best_name,
        best_estimator=models[best_name],
        X=X,
        y=y,
        labels=labels,
        signers=signers,
        unverified_count=unverified_count,
    )
    print(f"\nSaved best model ({best_name}) to: {saved_path}")
    print(f"Saved reports and confusion matrices to: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
