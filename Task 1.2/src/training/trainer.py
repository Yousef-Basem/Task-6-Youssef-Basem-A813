import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.captioner import ImageCaptioner
from ..utils.helpers import save_checkpoint
from .loss import MaskedCrossEntropyLoss


class CaptionTrainer:
    """
    Handles end-to-end training, validation, early stopping, and checkpointing for Image Captioner.
    """

    def __init__(
        self,
        model: ImageCaptioner,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: Optional[nn.Module] = None,
        learning_rate: float = 0.0005,
        weight_decay: float = 1e-5,
        grad_clip: float = 5.0,
        patience: int = 4,
        checkpoint_dir: str = "checkpoints",
        device: Optional[torch.device] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.grad_clip = grad_clip
        self.patience = patience
        self.checkpoint_dir = checkpoint_dir
        self.logger = logger or logging.getLogger(__name__)

        pad_idx = getattr(train_loader.dataset, "vocabulary", None)
        pad_idx_val = pad_idx.pad_idx if pad_idx else 0
        self.criterion = criterion or MaskedCrossEntropyLoss(ignore_index=pad_idx_val)

        # Optimizer & Scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=2,
        )


        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
        }

    def train_epoch(self, epoch: int) -> float:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)

        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch:02d} [Train]",
            leave=False,
        )

        for batch_idx, (features, captions, _, _) in enumerate(progress_bar):
            features = features.to(self.device)
            captions = captions.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass: logits [B, T, V]
            logits = self.model(features, captions)

            # Targets are captions [B, T]
            loss = self.criterion(logits, captions)

            loss.backward()

            # Gradient clipping to prevent exploding gradients in recurrent networks
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / num_batches

    @torch.no_grad()
    def validate(self, epoch: int) -> float:
        """Run validation loop."""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_loader)

        progress_bar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch:02d} [Val]",
            leave=False,
        )

        for features, captions, _, _ in progress_bar:
            features = features.to(self.device)
            captions = captions.to(self.device)

            logits = self.model(features, captions)
            loss = self.criterion(logits, captions)

            total_loss += loss.item()
            progress_bar.set_postfix({"val_loss": f"{loss.item():.4f}"})

        return total_loss / num_batches

    def fit(self, num_epochs: int = 15) -> Dict[str, List[float]]:
        """Run full training routine with early stopping and best model saving."""
        best_val_loss = float("inf")
        patience_counter = 0

        self.logger.info(f"Starting training for {num_epochs} epochs on device: {self.device}")

        for epoch in range(1, num_epochs + 1):
            start_time = time.time()

            train_loss = self.train_epoch(epoch)
            val_loss = self.validate(epoch)

            curr_lr = self.optimizer.param_groups[0]["lr"]
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["learning_rate"].append(curr_lr)

            self.scheduler.step(val_loss)
            elapsed = time.time() - start_time

            self.logger.info(
                f"Epoch {epoch:02d}/{num_epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"LR: {curr_lr:.6f} | "
                f"Time: {elapsed:.1f}s"
            )

            # Checkpoint best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                checkpoint_data = {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                    "model_config": {
                        "feature_dim": self.model.feature_dim,
                        "embed_dim": self.model.embed_dim,
                        "hidden_dim": self.model.hidden_dim,
                        "vocab_size": self.model.vocab_size,
                        "num_layers": self.model.num_layers,
                        "decoder_type": self.model.decoder_type,
                    },
                }
                save_checkpoint(
                    checkpoint_data,
                    self.checkpoint_dir,
                    filename="best_model.pt",
                )
                self.logger.info(f"==> Saved new best model checkpoint (Val Loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                self.logger.info(f"EarlyStopping counter: {patience_counter} of {self.patience}")
                if patience_counter >= self.patience:
                    self.logger.info(f"Early stopping triggered after {epoch} epochs.")
                    break

        return self.history
