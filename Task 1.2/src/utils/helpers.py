import json
import logging
import os
import random
from typing import Any, Dict, Optional
import numpy as np
import torch
import yaml


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load configuration from a YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best working available computing device."""
    if torch.cuda.is_available():
        try:
            # Perform a test tensor allocation to verify driver/CUDA runtime compatibility
            test_tensor = torch.zeros(1, device="cuda")
            del test_tensor
            return torch.device("cuda")
        except Exception:
            # Disable CUDA and accelerator flags so PyTorch optimizer doesn't query CUDA streams on CPU
            torch.cuda.is_available = lambda: False
            if hasattr(torch, "accelerator"):
                torch.accelerator.is_available = lambda: False
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")




def setup_logger(name: str = "ImageCaptioning", log_file: Optional[str] = None) -> logging.Logger:
    """Set up structured logger for training and evaluation."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def save_checkpoint(
    state_dict: Dict[str, Any],
    checkpoint_dir: str,
    filename: str = "best_model.pt",
) -> str:
    """Save model checkpoint to disk."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    filepath = os.path.join(checkpoint_dir, filename)
    torch.save(state_dict, filepath)
    return filepath


def load_checkpoint(
    filepath: str,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load model checkpoint from disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found at: {filepath}")
    if device is None:
        device = get_device()
    checkpoint = torch.load(filepath, map_location=device)
    return checkpoint


def save_json(data: Any, filepath: str) -> None:
    """Save data as formatted JSON."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: str) -> Any:
    """Load data from JSON file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"JSON file not found at: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
