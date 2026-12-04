"""generates publication-ready figures for the tomatoai paper."""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

# anchor output to the repo root so the script runs from any cwd.
# this file lives in <repo>/paper, so the repo root is one level up.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(REPO_ROOT, "paper-figures")


def fig3_backbone_comparison():
    """backbone comparison: accuracy vs model size vs latency."""
    backbones = ["MobileNetV2", "EfficientNetB0", "ResNet50"]
    accuracy = [99.16, 99.38, 99.85]
    size_mb = [2.77, 4.86, 23.39]
    latency_ms = [13.61, 18.02, 93.26]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    x = np.arange(len(backbones))
    width = 0.35

    # accuracy bars
    bars1 = ax1.bar(x - width/2, accuracy, width, label='Test Accuracy (%)',
                    color='#15803D', alpha=0.85)
    ax1.set_ylabel('Test Accuracy (%)', color='#15803D')
    ax1.set_ylim(98.5, 100.1)
    ax1.tick_params(axis='y', labelcolor='#15803D')

    # latency on secondary axis
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, latency_ms, width, label='Avg Latency (ms)',
                    color='#D97706', alpha=0.85)
    ax2.set_ylabel('Avg Latency (ms)', color='#D97706')
    ax2.tick_params(axis='y', labelcolor='#D97706')

    # model size as annotation on bars
    for i, (s, bar) in enumerate(zip(size_mb, bars1)):
        ax1.annotate(f'{s:.1f} MB', xy=(bar.get_x() + bar.get_width()/2, accuracy[i]),
                     xytext=(0, 8), textcoords='offset points',
                     ha='center', fontsize=9, color='#374151')

    ax1.set_xlabel('Backbone Architecture')
    ax1.set_xticks(x)
    ax1.set_xticklabels(backbones)
    ax1.set_title('Backbone Comparison: Accuracy vs. Inference Latency\n(INT8 quantized models, model size annotated)')

    # combined legend
    handles = [bars1, bars2]
    labels = ['Test Accuracy (%)', 'Avg Latency (ms)']
    ax1.legend(handles, labels, loc='upper left')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig3_backbone_comparison.png')
    plt.close()
    print("saved fig3_backbone_comparison.png")


def fig4_class_distribution():
    """class distribution bar chart showing dataset imbalance."""
    classes = [
        "Bacterial\nSpot", "Early\nBlight", "Healthy", "Late\nBlight",
        "Leaf\nMold", "Septoria\nLeaf Spot", "Spider\nMites",
        "Target\nSpot", "Tomato\nMosaic", "TYLCV"
    ]
    counts = [2132, 998, 1592, 1911, 954, 1774, 1676, 1401, 5350, 372]

    fig, ax = plt.subplots(figsize=(10, 5))

    colors_list = ['#15803D' if c > 1500 else '#D97706' if c > 800 else '#DC2626'
                   for c in counts]

    bars = ax.bar(classes, counts, color=colors_list, alpha=0.85, edgecolor='white')

    # add count labels on bars
    for bar, count in zip(bars, counts):
        pct = count / 18160 * 100
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
                f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=8)

    ax.set_ylabel('Number of Images')
    ax.set_xlabel('Disease Class')
    ax.set_title('PlantVillage Tomato Subset: Class Distribution (N=18,160)')
    ax.axhline(y=18160/10, color='gray', linestyle='--', alpha=0.5, label='Balanced baseline (1,816)')
    ax.legend(fontsize=9)
    ax.set_ylim(0, 6200)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig4_class_distribution.png')
    plt.close()
    print("saved fig4_class_distribution.png")


def fig5_confidence_threshold():
    """confidence threshold breakdown: confident vs uncertain predictions."""
    # mobilenetv2 data
    total = 2736
    confident = total - 229
    uncertain = 229

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    # pie chart
    sizes = [confident, uncertain]
    labels_pie = [f'Confident\n(n={confident}, {confident/total*100:.1f}%)',
                  f'Uncertain\n(n={uncertain}, {uncertain/total*100:.1f}%)']
    colors_pie = ['#15803D', '#DC2626']
    explode = (0, 0.05)

    ax1.pie(sizes, explode=explode, labels=labels_pie, colors=colors_pie,
            autopct='', startangle=90, textprops={'fontsize': 10})
    ax1.set_title('Prediction Confidence Split\n(threshold = 0.6)')

    # accuracy comparison
    categories = ['All Predictions\n(unfiltered)', 'Confident Only\n(filtered)']
    acc_values = [96.75, 99.16]
    f1_values = [95.66, 98.71]

    x = np.arange(len(categories))
    width = 0.35

    bars1 = ax2.bar(x - width/2, acc_values, width, label='Accuracy (%)',
                    color='#15803D', alpha=0.85)
    bars2 = ax2.bar(x + width/2, f1_values, width, label='Macro F1 (%)',
                    color='#2563EB', alpha=0.85)

    ax2.set_ylabel('Score (%)')
    ax2.set_title('Effect of Confidence Filtering\n(MobileNetV2)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.set_ylim(93, 100.5)
    ax2.legend(loc='lower right')

    # add value labels
    for bar in bars1:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f'{bar.get_height():.2f}', ha='center', fontsize=9)
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f'{bar.get_height():.2f}', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig5_confidence_threshold.png')
    plt.close()
    print("saved fig5_confidence_threshold.png")


def fig6_system_architecture():
    """system pipeline architecture diagram."""
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.5)
    ax.axis('off')

    # pipeline boxes
    boxes = [
        (0.3, 1.2, "Image\nCapture", "#E5E7EB"),
        (2.1, 1.2, "Resize\n224x224", "#DBEAFE"),
        (3.9, 1.2, "JPEG Decode\n(RGB uint8)", "#DBEAFE"),
        (5.7, 1.2, "TFLite\nInference", "#D1FAE5"),
        (7.5, 1.2, "Confidence\nFilter", "#FEF3C7"),
        (9.3, 1.2, "Treatment\nLookup", "#FCE7F3"),
        (11.1, 1.2, "Result\nUI", "#E5E7EB"),
    ]

    for x, y, text, color in boxes:
        rect = mpatches.FancyBboxPatch((x, y), 1.5, 1.2,
                                        boxstyle="round,pad=0.1",
                                        facecolor=color, edgecolor='#374151',
                                        linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + 0.75, y + 0.6, text, ha='center', va='center',
                fontsize=8.5, fontweight='bold', color='#1F2937')

    # arrows
    arrow_xs = [1.8, 3.6, 5.4, 7.2, 9.0, 10.8]
    for ax_x in arrow_xs:
        ax.annotate('', xy=(ax_x + 0.3, 1.8), xytext=(ax_x, 1.8),
                    arrowprops=dict(arrowstyle='->', color='#6B7280', lw=1.5))

    # labels below
    labels_below = [
        (0.3 + 0.75, 0.8, "Camera /\nGallery"),
        (2.1 + 0.75, 0.8, "ImageResizer"),
        (3.9 + 0.75, 0.8, "jpeg-js"),
        (5.7 + 0.75, 0.8, "react-native-\nfast-tflite"),
        (7.5 + 0.75, 0.8, "threshold\n>= 0.6"),
        (9.3 + 0.75, 0.8, "treatment_\nrules.json"),
        (11.1 + 0.75, 0.8, "React Native\nUI"),
    ]
    for x, y, text in labels_below:
        ax.text(x, y, text, ha='center', va='top', fontsize=7,
                color='#6B7280', style='italic')

    # title
    ax.text(6, 3.1, 'TomatoAI System Pipeline (On-Device)', ha='center',
            fontsize=12, fontweight='bold', color='#111827')

    # section labels
    ax.text(1.05, 2.7, 'Input', ha='center', fontsize=9, color='#6B7280')
    ax.text(3.75, 2.7, 'Preprocessing', ha='center', fontsize=9, color='#6B7280')
    ax.text(6.45, 2.7, 'Inference', ha='center', fontsize=9, color='#6B7280')
    ax.text(9.3, 2.7, 'Post-processing', ha='center', fontsize=9, color='#6B7280')
    ax.text(11.1 + 0.75, 2.7, 'Output', ha='center', fontsize=9, color='#6B7280')

    plt.savefig(f'{OUTPUT_DIR}/fig6_system_architecture.png')
    plt.close()
    print("saved fig6_system_architecture.png")


if __name__ == "__main__":
    fig3_backbone_comparison()
    fig4_class_distribution()
    fig5_confidence_threshold()
    fig6_system_architecture()
    print("\nall figures saved to paper-figures/")
