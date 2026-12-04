"""generates the coverage-risk (accuracy vs coverage) figure for the paper.

reads the precomputed selective-classification curves produced by
scripts/run_selective_analysis.py (outputs/<backbone>/selective_analysis.json).
those curves already hold, per threshold, the real coverage and selective
accuracy computed from the actual per-example test predictions, so this script
plots real data and does not interpolate or fabricate anything.

the fixed operating point (threshold = 0.6) is marked on the mobilenetv2 curve.
note that the curve's own 0.6 point comes from selective.py, which counts the
confident subset with a slightly different boundary handling than evaluate.py
(the source of the headline 91.6% / 99.16% figures in the manuscript). the two
differ by two predictions at the boundary. the script prints both so the
difference is visible rather than hidden.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUTS_ROOT = "tomatoai/model/outputs"
OUTPUT_PATH = "tomatoai/paper-figures/fig10_coverage_risk_curve.png"
FIXED_THRESHOLD = 0.6

# manuscript canonical figures for the mobilenetv2 0.6 operating point, taken
# from evaluation/metrics.json (the source tables 2-4 use). the marker label
# uses these so the figure agrees with the text.
MANUSCRIPT_MOBILENET_COVERAGE = 0.916
MANUSCRIPT_MOBILENET_ACCURACY = 0.9916

# house style: serif, green/blue/red by backbone, matching extract_training_curves.py
BACKBONES = ["resnet50", "efficientnetb0", "mobilenetv2"]
COLORS = {"mobilenetv2": "#15803D", "efficientnetb0": "#2563EB", "resnet50": "#DC2626"}
LABELS = {"mobilenetv2": "MobileNetV2", "efficientnetb0": "EfficientNetB0", "resnet50": "ResNet50"}

plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


def load_test_curve(backbone: str) -> list[dict[str, float]] | None:
    """load the test-split coverage-risk curve for one backbone.

    returns the list of per-threshold points, or None if the analysis file is
    missing so the caller can stop rather than approximate.
    """
    path = os.path.join(OUTPUTS_ROOT, backbone, "selective_analysis.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    return data["curves"]["test"]


def point_at_threshold(curve: list[dict[str, float]], threshold: float) -> dict[str, float]:
    """return the curve point whose threshold matches, within float tolerance."""
    for p in curve:
        if abs(p["threshold"] - threshold) < 1e-9:
            return p
    raise ValueError(f"threshold {threshold} not present in curve")


def main() -> None:
    curves: dict[str, list[dict[str, float]]] = {}
    missing: list[str] = []
    for backbone in BACKBONES:
        curve = load_test_curve(backbone)
        if curve is None:
            missing.append(backbone)
        else:
            curves[backbone] = curve

    if missing:
        # stop loudly rather than plot a partial or approximated figure
        raise SystemExit(
            "missing selective_analysis.json for: "
            + ", ".join(missing)
            + ". run model/scripts/run_selective_analysis.py first."
        )

    fig, ax = plt.subplots(figsize=(8, 5))

    for backbone in BACKBONES:
        curve = curves[backbone]
        # keep only points with real coverage so the line stays in range
        points = [p for p in curve if p["coverage"] > 0.0]
        coverage = [p["coverage"] for p in points]
        accuracy = [p["selective_accuracy"] for p in points]
        ax.plot(
            coverage,
            accuracy,
            color=COLORS[backbone],
            label=LABELS[backbone],
            linewidth=1.8,
        )

    # mark the fixed 0.6 operating point on the mobilenetv2 curve.
    # plot the marker at the manuscript-canonical coordinates so the figure
    # matches the text (91.6% / 99.16%).
    ax.scatter(
        [MANUSCRIPT_MOBILENET_COVERAGE],
        [MANUSCRIPT_MOBILENET_ACCURACY],
        color=COLORS["mobilenetv2"],
        edgecolor="black",
        zorder=5,
        s=70,
        marker="o",
    )
    # place the annotation in the open lower-middle area, below the line
    # cluster, so it does not overlap the curves or the legend.
    ax.annotate(
        "MobileNetV2 operating point\n(threshold = 0.6, coverage 91.6%, accuracy 99.16%)",
        xy=(MANUSCRIPT_MOBILENET_COVERAGE, MANUSCRIPT_MOBILENET_ACCURACY),
        xytext=(0.30, 0.972),
        fontsize=9,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="black", linewidth=0.8),
    )

    ax.set_xlabel("Coverage (fraction of predictions retained)")
    ax.set_ylabel("Selective Accuracy (on retained predictions)")
    ax.set_title("Accuracy versus Coverage (test set)")
    # curves live in the top band; give headroom and clip the low-accuracy tail
    ax.set_ylim(0.965, 1.003)
    ax.set_xlim(0.0, 1.02)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fig.savefig(OUTPUT_PATH)
    plt.close(fig)
    print(f"saved {OUTPUT_PATH}")

    # print the 0.6 point for double-checking against the manuscript
    mnv2_point = point_at_threshold(curves["mobilenetv2"], FIXED_THRESHOLD)
    print("\nmobilenetv2 @ threshold 0.6:")
    print(
        "  from selective_analysis.json (selective.py): "
        f"coverage={mnv2_point['coverage']:.4f}, "
        f"accuracy={mnv2_point['selective_accuracy']:.4f}"
    )
    print(
        "  manuscript canonical (evaluation/metrics.json): "
        f"coverage={MANUSCRIPT_MOBILENET_COVERAGE:.4f}, "
        f"accuracy={MANUSCRIPT_MOBILENET_ACCURACY:.4f}"
    )
    print(
        "  note: the ~2-prediction boundary difference between the two paths is "
        "expected and documented in revision.md."
    )


if __name__ == "__main__":
    main()
