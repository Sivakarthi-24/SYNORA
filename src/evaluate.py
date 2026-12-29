"""
Stage 4 - Honest evaluation helpers for SYNORA.

What this file does:
- Calculates per-class precision, recall, and F1 from out-of-fold predictions.
- Calculates the mean and spread (std, min, max) across held-out signers.
- Saves confusion matrix images to reports/ using matplotlib (no popup window).
- Saves measured metrics to reports/metrics_summary.json and metrics_summary.txt.
- When run directly, prints the latest saved evaluation report.

Important note:
- This script reports ONLY measured results from unseen signers.
- It never uses training accuracy as the real accuracy.

Run from the project root (after running src/train.py):
    python src/evaluate.py
"""

import json
import os
import matplotlib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

# Use non-interactive backend so saving PNGs works smoothly without GUI windows.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
METRICS_JSON_PATH = os.path.join(REPORTS_DIR, "metrics_summary.json")
METRICS_TXT_PATH = os.path.join(REPORTS_DIR, "metrics_summary.txt")


def compute_per_class_report(y_true, y_pred, labels):
    """Return both dict and readable text versions of precision, recall, and F1."""
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    return report_dict, report_text


def summarize_signer_scores(scores):
    """Compute mean, standard deviation, min, and max across held-out signers."""
    values = np.array(scores, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def save_confusion_matrix(y_true, y_pred, labels, output_path, title):
    """Save a labelled confusion matrix image (PNG) to reports/."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    size = max(6, int(len(labels) * 0.7) + 2)
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    # Print exact count inside each cell so info is not shown by colour alone.
    threshold = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            value = int(cm[row, col])
            text_color = "white" if value > threshold else "black"
            ax.text(col, row, str(value), ha="center", va="center", color=text_color)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def format_metrics_text(summary):
    """Format measured cross-signer metrics into a beginner-friendly text report."""
    lines = [
        "SYNORA - Honest Signer-Independent Evaluation Report",
        "====================================================",
        "Scope: Isolated-sign recognition (NOT full ISL sentence translation).",
        f"Split method: {summary['split_method']}",
        f"Signers evaluated ({len(summary['signers'])}): {', '.join(summary['signers'])}",
        f"Total static frames evaluated: {summary['total_samples']}",
        f"Best baseline model (by mean macro-F1): {summary['best_model']}",
        "",
        "Model comparison across unseen signers:",
        "---------------------------------------",
    ]

    for model_name, data in summary["models"].items():
        acc = data["signer_accuracy"]
        f1 = data["signer_macro_f1"]
        lines.append(
            f"- {model_name}: "
            f"accuracy mean={acc['mean']:.3f} (std={acc['std']:.3f}, "
            f"min={acc['min']:.3f}, max={acc['max']:.3f}) | "
            f"macro-F1 mean={f1['mean']:.3f} (std={f1['std']:.3f})"
        )

    best_name = summary["best_model"]
    best_data = summary["models"][best_name]
    lines.extend([
        "",
        f"Per-signer breakdown ({best_name}):",
        "----------------------------------",
    ])
    for fold in best_data["per_signer_folds"]:
        lines.append(
            f"- Held-out signer {fold['signer']}: "
            f"frames={fold['samples']}, "
            f"accuracy={fold['accuracy']:.3f}, "
            f"macro-F1={fold['macro_f1']:.3f}"
        )

    lines.extend([
        "",
        f"Per-class precision / recall / F1 ({best_name}, out-of-fold):",
        "------------------------------------------------------------",
        best_data["classification_report_text"],
        "Note: Training accuracy is intentionally NOT reported as real accuracy.",
        "Only out-of-fold predictions on unseen signers are shown above.",
    ])
    return "\n".join(lines)


def save_metrics_report(summary, json_path=METRICS_JSON_PATH, txt_path=METRICS_TXT_PATH):
    """Write measured results to JSON and human-readable TXT files in reports/."""
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    text = format_metrics_text(summary)
    with open(txt_path, "w", encoding="utf-8") as file:
        file.write(text + "\n")
    return text


def main():
    """Print the latest saved evaluation summary from reports/."""
    if not os.path.exists(METRICS_JSON_PATH):
        print(f"No evaluation report found at: {METRICS_JSON_PATH}")
        print("Collect data from at least 3 signers first, then run:")
        print("    python src/train.py")
        return

    with open(METRICS_JSON_PATH, "r", encoding="utf-8") as file:
        summary = json.load(file)

    print(format_metrics_text(summary))


if __name__ == "__main__":
    main()
