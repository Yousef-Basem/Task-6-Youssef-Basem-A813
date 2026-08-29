import argparse
import os
import sys
import torch

# Ensure local package can be imported
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.data.dataset import create_data_loaders
from src.data.feature_extractor import extract_and_cache_features
from src.data.preprocessor import TextPreprocessor, Vocabulary
from src.evaluation.evaluate import evaluate_test_set
from src.models.captioner import ImageCaptioner
from src.training.trainer import CaptionTrainer
from src.utils.helpers import get_device, load_config, set_seed, setup_logger
from src.utils.visualization import plot_qualitative_samples, plot_training_curves


def resolve_dataset_dir(configured_dir: str) -> str:
    """Resolve dataset directory, downloading via kagglehub if needed."""
    if configured_dir and os.path.exists(configured_dir):
        return configured_dir

    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass

    import kagglehub
    print("Resolving Flickr8k dataset via kagglehub...")
    dataset_path = kagglehub.dataset_download("adityajn105/flickr8k")
    print(f"Dataset resolved at: {dataset_path}")
    return dataset_path


def main():
    parser = argparse.ArgumentParser(description="Train Image Captioning Model")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["data"].get("seed", 42))

    logger = setup_logger("TrainPipeline", os.path.join(config["training"]["output_dir"], "train.log"))
    device = get_device()
    logger.info(f"Using device: {device}")

    # 1. Dataset Resolution & Paths
    dataset_dir = resolve_dataset_dir(config["data"].get("dataset_dir", ""))
    images_dir = os.path.join(dataset_dir, config["data"]["images_dir"])
    captions_file = os.path.join(dataset_dir, config["data"]["captions_file"])

    if not os.path.exists(captions_file):
        # Check alternative common names
        for alt in ["captions.txt", "Flickr8k.token.txt", "results.csv"]:
            alt_path = os.path.join(dataset_dir, alt)
            if os.path.exists(alt_path):
                captions_file = alt_path
                break

    logger.info(f"Dataset dir: {dataset_dir}")
    logger.info(f"Images dir: {images_dir}")
    logger.info(f"Captions file: {captions_file}")

    # 2. Text Preprocessing & Dataset Splitting
    logger.info("Parsing captions and splitting dataset...")
    image_to_captions = TextPreprocessor.parse_captions(captions_file)
    logger.info(f"Loaded {len(image_to_captions)} unique images with captions.")

    train_dict, val_dict, test_dict = TextPreprocessor.split_dataset(
        image_to_captions,
        train_ratio=config["data"].get("train_split", 0.8),
        val_ratio=config["data"].get("val_split", 0.1),
        test_ratio=config["data"].get("test_split", 0.1),
        seed=config["data"].get("seed", 42),
    )
    logger.info(f"Dataset split: Train={len(train_dict)}, Val={len(val_dict)}, Test={len(test_dict)} images")

    # 3. Vocabulary Construction (strictly from Train set)
    vocab_path = config["data"]["vocab_path"]
    logger.info(f"Building vocabulary (min_freq={config['data']['min_word_freq']})...")
    vocab = TextPreprocessor.build_vocabulary_from_train(
        train_dict,
        min_freq=config["data"]["min_word_freq"],
    )
    vocab.save(vocab_path)
    logger.info(f"Vocabulary constructed: {len(vocab)} unique tokens (saved to {vocab_path})")

    # 4. Feature Extraction / Caching
    features_cache = config["data"]["features_cache"]
    features_dict = extract_and_cache_features(
        images_dir=images_dir,
        cache_path=features_cache,
        batch_size=config["training"].get("batch_size", 64),
        device=device,
    )

    # 5. DataLoaders
    batch_size = args.batch_size or config["training"]["batch_size"]
    train_loader, val_loader, test_loader, test_eval_dataset = create_data_loaders(
        train_dict=train_dict,
        val_dict=val_dict,
        test_dict=test_dict,
        features_dict=features_dict,
        vocabulary=vocab,
        batch_size=batch_size,
        max_seq_length=config["data"]["max_seq_length"],
    )

    # 6. Model Initialization
    m_cfg = config["model"]
    model = ImageCaptioner(
        feature_dim=m_cfg["feature_dim"],
        embed_dim=m_cfg["embed_dim"],
        hidden_dim=m_cfg["hidden_dim"],
        vocab_size=len(vocab),
        num_layers=m_cfg["num_layers"],
        dropout=m_cfg["dropout"],
        decoder_type=m_cfg["decoder_type"],
    )
    logger.info(f"Model Architecture:\n{model}")

    # 7. Training
    num_epochs = args.epochs or config["training"]["num_epochs"]
    learning_rate = args.lr or config["training"]["learning_rate"]
    trainer = CaptionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate,
        weight_decay=config["training"]["weight_decay"],
        grad_clip=config["training"]["grad_clip"],
        patience=config["training"]["patience"],
        checkpoint_dir=config["training"]["checkpoint_dir"],
        device=device,
        logger=logger,
    )

    history = trainer.fit(num_epochs=num_epochs)

    # 8. Visualization
    output_dir = config["training"]["output_dir"]
    plot_training_curves(history, output_path=os.path.join(output_dir, "training_curves.png"))

    # 9. Test Set Evaluation
    logger.info("Running evaluation on unseen test set...")
    # Load best weights
    best_checkpoint = torch.load(os.path.join(config["training"]["checkpoint_dir"], "best_model.pt"), map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    summary, sample_records = evaluate_test_set(
        model=model,
        test_eval_dataset=test_eval_dataset,
        vocabulary=vocab,
        output_dir=output_dir,
        beam_width=3,
        max_length=config["data"]["max_seq_length"],
        device=device,
        logger=logger,
    )

    # 10. Qualitative Plots
    plot_qualitative_samples(
        sample_records=sample_records,
        images_dir=images_dir,
        output_path=os.path.join(output_dir, "qualitative_samples.png"),
        max_samples=4,
    )

    logger.info("Training and evaluation completed successfully!")


if __name__ == "__main__":
    main()
