import torch
import torch.nn as nn


class MaskedCrossEntropyLoss(nn.Module):
    """
    CrossEntropyLoss ignoring the <pad> token to avoid penalizing padding positions.
    """

    def __init__(self, ignore_index: int = 0):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute masked cross-entropy loss.
        Args:
            logits: Predicted logits [batch_size, seq_len, vocab_size]
            targets: Target token IDs [batch_size, seq_len]
        Returns:
            Scalar loss tensor
        """
        # Reshape to [batch_size * seq_len, vocab_size] and [batch_size * seq_len]
        batch_size, seq_len, vocab_size = logits.size()
        loss = self.criterion(
            logits.view(-1, vocab_size),
            targets.view(-1),
        )
        return loss
