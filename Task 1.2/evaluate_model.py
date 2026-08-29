import argparse
import os
import sys
import torch

# Ensure local package can be imported
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.data.dataset import Flickr8kEvalDataset
from src.data.feature_extractor import extract_and_cache_features
from src.data.preprocessor import TextPreprocessor, Vocabulary
from src.evaluation.evaluate import evaluate_test_set
from src.models.captioner import ImageCaptioner
from src.utils.helpers import get_device, load_config, setup_logger
from src.utils.visualization import plot_qualitative_samples
from train import resolve_dataset_dir


def main():
    parser = argparse.ArgumentParser(description="Evaluate Image Captioning Model on Test Set")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt", help="Path to checkpoint")
    parser.add_argument("--beam-width", type=int, default=3, help="Beam width for beam search")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory to save evaluation results")
    args = parser.parse_args()

    config = load_config(args.config)
    logger = setup_logger("EvalPipeline")
    device = get_device()
    logger.info(f"Using device: {device}")

    # 1. Dataset Resolution & Paths
    dataset_dir = resolve_dataset_dir(config["data"].get("dataset_dir", ""))
    images_dir = os.path.join(dataset_dir, config["data"]["images_dir"])
    captions_file = os.path.join(dataset_dir, config["data"]["captions_file"])

    if not os.path.exists(captions_file):
        for alt in ["captions.txt", "Flickr8k.token.txt", "results.csv"]:
            alt_path = os.path.join(dataset_dir, alt)
            if os.path.exists(alt_path):
                captions_file = alt_path
                break

    # 2. Vocabulary
    vocab_path = config["data"]["vocab_path"]
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Vocabulary not found at: {vocab_path}. Run training first.")
    vocab = Vocabulary.load(vocab_path)
    logger.info(f"Loaded vocabulary with {len(vocab)} tokens.")

    # 3. Features & Test Split
    image_to_captions = TextPreprocessor.parse_captions(captions_file)
    _, _, test_dict = TextPreprocessor.split_dataset(
        image_to_captions,
        train_ratio=config["data"].get("train_split", 0.8),
        val_ratio=config["data"].get("val_split", 0.1),
        test_ratio=config["data"].get("test_split", 0.1),
        seed=config["data"].get("seed", 42),
    )

    features_cache = config["data"]["features_cache"]
    features_dict = extract_and_cache_features(
        images_dir=images_dir,
        cache_path=features_cache,
        device=device,
    )

    test_eval_dataset = Flickr8kEvalDataset(
        image_to_captions=test_dict,
        features_dict=features_dict,
    )

    # 4. Load Model
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found at: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    cfg = checkpoint.get("model_config", config["model"])

    model = ImageCaptioner(
        feature_dim=cfg["feature_dim"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        vocab_size=len(vocab),
        num_layers=cfg["num_layers"],
        dropout=config["model"]["dropout"],
        decoder_type=cfg.get("decoder_type", "lstm"),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # 5. Evaluate
    summary, sample_records = evaluate_test_set(
        model=model,
        test_eval_dataset=test_eval_dataset,
        vocabulary=vocab,
        output_dir=args.output_dir,
        beam_width=args.beam_width,
        max_length=config["data"]["max_seq_length"],
        device=device,
        logger=logger,
    )

    # 6. Qualitative Plot
    plot_qualitative_samples(
        sample_records=sample_records,
        images_dir=images_dir,
        output_path=os.path.join(args.output_dir, "qualitative_samples.png"),
        max_samples=4,
    )


if __name__ == "__main__":
    main()
