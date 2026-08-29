import logging
import os
from typing import Any, Dict, List, Optional, Tuple
import torch
from tqdm import tqdm

from ..data.dataset import Flickr8kEvalDataset
from ..data.preprocessor import Vocabulary
from ..models.captioner import ImageCaptioner
from ..utils.helpers import save_json
from .metrics import CaptionEvaluator


def evaluate_test_set(
    model: ImageCaptioner,
    test_eval_dataset: Flickr8kEvalDataset,
    vocabulary: Vocabulary,
    output_dir: str = "outputs",
    beam_width: int = 3,
    max_length: int = 30,
    device: Optional[torch.device] = None,
    logger: Optional[logging.Logger] = None,
    num_samples_to_log: int = 8,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Run comprehensive evaluation on the test set.
    """
    if device is None:
        device = next(model.parameters()).device
    logger = logger or logging.getLogger(__name__)

    model.eval()
    evaluator = CaptionEvaluator()

    references_all: List[List[str]] = []
    greedy_predictions: List[str] = []
    beam_predictions: List[str] = []
    sample_records: List[Dict[str, Any]] = []

    logger.info(f"Evaluating {len(test_eval_dataset)} test images (Greedy & Beam Search k={beam_width})...")

    for i in tqdm(range(len(test_eval_dataset)), desc="Evaluating Test Set"):
        feature, img_name, refs = test_eval_dataset[i]
        references_all.append(refs)

        # Generate greedy caption
        greedy_cap = model.generate_greedy(
            feature=feature,
            vocabulary=vocabulary,
            max_length=max_length,
            device=device,
        )
        greedy_predictions.append(greedy_cap)

        # Generate beam search caption
        beam_cap = model.generate_beam_search(
            feature=feature,
            vocabulary=vocabulary,
            beam_width=beam_width,
            max_length=max_length,
            device=device,
        )
        beam_predictions.append(beam_cap)

        if len(sample_records) < num_samples_to_log:
            sample_records.append({
                "image_name": img_name,
                "generated_caption_greedy": greedy_cap,
                "generated_caption_beam": beam_cap,
                "reference_captions": refs,
            })

    # Compute metrics for greedy
    greedy_metrics = evaluator.evaluate_corpus(references_all, greedy_predictions)
    # Compute metrics for beam search
    beam_metrics = evaluator.evaluate_corpus(references_all, beam_predictions)

    summary = {
        "num_test_images": len(test_eval_dataset),
        "greedy_search_metrics": greedy_metrics,
        "beam_search_metrics": beam_metrics,
        "beam_width": beam_width,
    }

    # Save to outputs
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, "metrics_summary.json")
    samples_path = os.path.join(output_dir, "qualitative_samples.json")

    save_json(summary, metrics_path)
    save_json(sample_records, samples_path)

    # Log results
    logger.info("=" * 65)
    logger.info("                   EVALUATION RESULTS                   ")
    logger.info("=" * 65)
    logger.info(f"{'Metric':<12} | {'Greedy Search':<18} | {'Beam Search (k=' + str(beam_width) + ')':<18}")
    logger.info("-" * 65)
    for m in ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "METEOR"]:
        logger.info(f"{m:<12} | {greedy_metrics[m]:<18.2f} | {beam_metrics[m]:<18.2f}")
    logger.info("=" * 65)

    return summary, sample_records
