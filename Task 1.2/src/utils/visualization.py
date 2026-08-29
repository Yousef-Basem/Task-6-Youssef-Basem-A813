import os
from typing import Any, Dict, List, Optional
import matplotlib.pyplot as plt
from PIL import Image


def plot_training_curves(
    history: Dict[str, List[float]],
    output_path: str = "outputs/training_curves.png",
) -> None:
    """Plot and save training and validation loss curves."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color = "tab:blue"
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Cross Entropy Loss", color=color, fontsize=12)
    l1 = ax1.plot(epochs, history["train_loss"], label="Train Loss", color="tab:blue", marker="o", linewidth=2)
    l2 = ax1.plot(epochs, history["val_loss"], label="Val Loss", color="tab:orange", marker="s", linewidth=2)
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Learning rate on twin axis if available
    if "learning_rate" in history and history["learning_rate"]:
        ax2 = ax1.twinx()
        color = "tab:green"
        ax2.set_ylabel("Learning Rate", color=color, fontsize=12)
        l3 = ax2.plot(epochs, history["learning_rate"], label="Learning Rate", color="tab:green", linestyle="--")
        ax2.tick_params(axis="y", labelcolor=color)
        lines = l1 + l2 + l3
    else:
        lines = l1 + l2

    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True)

    plt.title("Image Captioning Training & Validation Performance", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved training curves to: {output_path}")


def plot_qualitative_samples(
    sample_records: List[Dict[str, Any]],
    images_dir: str,
    output_path: str = "outputs/qualitative_samples.png",
    max_samples: int = 4,
) -> None:
    """
    Plot and save qualitative prediction examples comparing image, generated caption, and references.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    samples = sample_records[:max_samples]
    if not samples:
        return

    n_samples = len(samples)
    fig, axes = plt.subplots(n_samples, 1, figsize=(10, 4.5 * n_samples))
    if n_samples == 1:
        axes = [axes]

    for i, sample in enumerate(samples):
        img_name = sample["image_name"]
        img_path = os.path.join(images_dir, img_name)

        if os.path.exists(img_path):
            img = Image.open(img_path).convert("RGB")
            axes[i].imshow(img)
        else:
            axes[i].text(0.5, 0.5, f"Image not found:\n{img_name}", ha="center", va="center")

        axes[i].axis("off")

        greedy_caption = sample.get("generated_caption_greedy", "")
        beam_caption = sample.get("generated_caption_beam", "")
        references = sample.get("reference_captions", [])
        ref_text = "\n  • ".join(references[:3])

        caption_info = (
            f"Image: {img_name}\n"
            f"Generated (Greedy): \"{greedy_caption}\"\n"
            f"Generated (Beam):   \"{beam_caption}\"\n"
            f"Ground Truth References:\n  • {ref_text}"
        )

        axes[i].set_title(caption_info, loc="left", fontsize=10, family="monospace", pad=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved qualitative samples visualization to: {output_path}")
