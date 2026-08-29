import torch
import torch.nn as nn


class EncoderCNN(nn.Module):
    """
    Encoder module projecting pretrained CNN features (2048-dim) into the multimodal embedding space.
    """

    def __init__(
        self,
        feature_dim: int = 2048,
        embed_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.embed_dim = embed_dim

        self.projection = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.BatchNorm1d(embed_dim, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            features: Tensor of shape [batch_size, feature_dim]
        Returns:
            Projected features of shape [batch_size, embed_dim]
        """
        if features.dim() == 1:
            features = features.unsqueeze(0)
        return self.projection(features)
