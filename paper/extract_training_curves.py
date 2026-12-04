"""extracts training curves from tensorboard event files and plots them."""

import os
import matplotlib.pyplot as plt
import numpy as np

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

OUTPUT_DIR = "paper-figures"
BACKBONES = {
    "mobilenetv2": "tomatoai/model/outputs/mobilenetv2/logs",
    "efficientnetb0": "tomatoai/model/outputs/efficientnetb0/logs",
    "resnet50": "tomatoai/model/outputs/resnet50/logs",
}

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
})


def extract_tensor_scalars(log_dir, tag):
    """extract tensor-type scalar values from event files."""
    if not os.path.exists(log_dir):
        return []

    ea = EventAccumulator(log_dir)
    ea.Reload()

    tensors = ea.Tags().get('tensors', [])
    if tag not in tensors:
        return []

    events = ea.Tensors(tag)
    values = []
    for e in events:
        # tensor events store the value in tensor_proto
        val = float(e.tensor_proto.float_val[0]) if e.tensor_proto.float_val else 0.0
        values.append(val)
    return values


def plot_training_curves():
    """plot validation accuracy and loss curves for all backbones."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = {'mobilenetv2': '#15803D', 'efficientnetb0': '#2563EB', 'resnet50': '#DC2626'}
    labels = {'mobilenetv2': 'MobileNetV2', 'efficientnetb0': 'EfficientNetB0', 'resnet50': 'ResNet50'}

    has_data = False

    for backbone, log_base in BACKBONES.items():
        val_dir = os.path.join(log_base, "validation")

        vals_acc = extract_tensor_scalars(val_dir, "epoch_accuracy")
        vals_loss = extract_tensor_scalars(val_dir, "epoch_loss")

        if vals_acc:
            has_data = True
            epochs = list(range(1, len(vals_acc) + 1))
            axes[0].plot(epochs, vals_acc, color=colors[backbone],
                        label=labels[backbone], linewidth=1.8, marker='o', markersize=3)

        if vals_loss:
            epochs = list(range(1, len(vals_loss) + 1))
            axes[1].plot(epochs, vals_loss, color=colors[backbone],
                        label=labels[backbone], linewidth=1.8, marker='o', markersize=3)

    if not has_data:
        print("no training curve data found")
        plt.close()
        return

    # accuracy subplot
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Validation Accuracy')
    axes[0].set_title('Validation Accuracy vs. Epoch')
    axes[0].legend(loc='lower right')
    axes[0].axvline(x=5.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    axes[0].text(5.7, axes[0].get_ylim()[0] + 0.01, 'Phase 2', fontsize=8, color='gray')
    axes[0].grid(alpha=0.3)

    # loss subplot
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Validation Loss')
    axes[1].set_title('Validation Loss vs. Epoch')
    axes[1].legend(loc='upper right')
    axes[1].axvline(x=5.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    axes[1].grid(alpha=0.3)

    plt.suptitle('Training Curves (Phase 1: head-only, Phase 2: fine-tuning top 30 layers)', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig8_training_curves.png')
    plt.close()
    print("saved fig8_training_curves.png")


if __name__ == "__main__":
    plot_training_curves()
