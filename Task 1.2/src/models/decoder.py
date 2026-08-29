from typing import Optional, Tuple, Union
import torch
import torch.nn as nn


class DecoderRNN(nn.Module):
    """
    Recurrent Decoder module (LSTM / GRU) generating caption sequences conditioned on image features.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        vocab_size: int = 5000,
        num_layers: int = 1,
        dropout: float = 0.3,
        decoder_type: str = "lstm",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.decoder_type = decoder_type.lower()

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(p=dropout)

        if self.decoder_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=embed_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
        elif self.decoder_type == "gru":
            self.rnn = nn.GRU(
                input_size=embed_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
        else:
            raise ValueError(f"Unsupported decoder_type: {decoder_type}. Choose 'lstm' or 'gru'.")

        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        features: torch.Tensor,
        captions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass for training.
        Args:
            features: Projected image features [batch_size, embed_dim]
            captions: Caption token indices [batch_size, seq_len]
        Returns:
            Logits of shape [batch_size, seq_len, vocab_size]
        """
        # Exclude <end> token from caption inputs for teacher forcing
        # embeddings: [batch_size, seq_len - 1, embed_dim]
        embeds = self.dropout(self.embedding(captions[:, :-1]))

        # Prepend image feature as time step 0: [batch_size, 1, embed_dim]
        image_embed = features.unsqueeze(1)
        inputs = torch.cat((image_embed, embeds), dim=1)  # [batch_size, seq_len, embed_dim]

        # Pass through RNN: [batch_size, seq_len, hidden_dim]
        rnn_outputs, _ = self.rnn(inputs)
        rnn_outputs = self.dropout(rnn_outputs)

        # Compute vocabulary logits: [batch_size, seq_len, vocab_size]
        logits = self.fc(rnn_outputs)
        return logits

    def forward_step(
        self,
        input_tensor: torch.Tensor,
        hidden_state: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Single recurrent step for autoregressive inference.
        Args:
            input_tensor: [batch_size, 1, embed_dim]
            hidden_state: Hidden state (and cell state if LSTM)
        Returns:
            logits: [batch_size, 1, vocab_size]
            hidden_state: Updated hidden state
        """
        rnn_output, hidden_state = self.rnn(input_tensor, hidden_state)
        logits = self.fc(rnn_output)
        return logits, hidden_state
