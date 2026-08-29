from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
from .decoder import DecoderRNN
from .encoder import EncoderCNN
from ..data.preprocessor import Vocabulary


class ImageCaptioner(nn.Module):
    """
    End-to-End Image Captioning System combining CNN Encoder projection and RNN Decoder.
    """

    def __init__(
        self,
        feature_dim: int = 2048,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        vocab_size: int = 5000,
        num_layers: int = 1,
        dropout: float = 0.3,
        decoder_type: str = "lstm",
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.decoder_type = decoder_type

        self.encoder = EncoderCNN(
            feature_dim=feature_dim,
            embed_dim=embed_dim,
            dropout=dropout,
        )
        self.decoder = DecoderRNN(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            num_layers=num_layers,
            dropout=dropout,
            decoder_type=decoder_type,
        )

    def forward(self, features: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for training.
        Args:
            features: [batch_size, feature_dim]
            captions: [batch_size, seq_len]
        Returns:
            Logits: [batch_size, seq_len, vocab_size]
        """
        projected_features = self.encoder(features)
        logits = self.decoder(projected_features, captions)
        return logits

    @torch.no_grad()
    def generate_greedy(
        self,
        feature: torch.Tensor,
        vocabulary: Vocabulary,
        max_length: int = 30,
        device: Optional[torch.device] = None,
    ) -> str:
        """
        Generate caption using Greedy Search decoding.
        Args:
            feature: Image feature tensor [feature_dim] or [1, feature_dim]
            vocabulary: Vocabulary instance
            max_length: Maximum caption length
            device: Computing device
        Returns:
            Generated caption text
        """
        self.eval()
        if device is None:
            device = next(self.parameters()).device

        if feature.dim() == 1:
            feature = feature.unsqueeze(0)
        feature = feature.to(device)

        # Step 0: Image projection input
        proj_feature = self.encoder(feature).unsqueeze(1)  # [1, 1, embed_dim]
        _, hidden_state = self.decoder.forward_step(proj_feature, None)

        generated_ids: List[int] = []
        current_input = torch.tensor([[vocabulary.start_idx]], device=device)

        for _ in range(max_length):
            # Embed current token
            embed_token = self.decoder.embedding(current_input)  # [1, 1, embed_dim]
            logits, hidden_state = self.decoder.forward_step(embed_token, hidden_state)

            predicted_id = logits.squeeze().argmax(dim=-1).item()

            if predicted_id == vocabulary.end_idx:
                break

            generated_ids.append(predicted_id)
            current_input = torch.tensor([[predicted_id]], device=device)

        return vocabulary.decode(generated_ids, remove_special_tokens=True)

    @torch.no_grad()
    def generate_beam_search(
        self,
        feature: torch.Tensor,
        vocabulary: Vocabulary,
        beam_width: int = 3,
        max_length: int = 30,
        device: Optional[torch.device] = None,
    ) -> str:
        """
        Generate caption using Beam Search decoding.
        Args:
            feature: Image feature tensor [feature_dim] or [1, feature_dim]
            vocabulary: Vocabulary instance
            beam_width: Number of active candidate hypotheses
            max_length: Maximum caption length
            device: Computing device
        Returns:
            Best generated caption text
        """
        self.eval()
        if device is None:
            device = next(self.parameters()).device

        if feature.dim() == 1:
            feature = feature.unsqueeze(0)
        feature = feature.to(device)

        # Step 0: Initial image projection
        proj_feature = self.encoder(feature).unsqueeze(1)
        _, init_hidden = self.decoder.forward_step(proj_feature, None)

        # Each beam candidate: (cumulative_log_prob, token_list, hidden_state)
        # Initialize with <start> token
        start_embed = self.decoder.embedding(torch.tensor([[vocabulary.start_idx]], device=device))
        init_logits, next_hidden = self.decoder.forward_step(start_embed, init_hidden)
        log_probs = torch.log_softmax(init_logits.squeeze(1), dim=-1)  # [1, vocab_size]

        top_log_probs, top_indices = torch.topk(log_probs, beam_width, dim=-1)

        beams: List[Tuple[float, List[int], Any]] = []
        for i in range(beam_width):
            token = top_indices[0, i].item()
            score = top_log_probs[0, i].item()
            beams.append((score, [token], next_hidden))

        completed_beams: List[Tuple[float, List[int]]] = []

        for _ in range(max_length - 1):
            new_candidates: List[Tuple[float, List[int], Any]] = []

            for score, tokens, hidden in beams:
                last_token = tokens[-1]
                if last_token == vocabulary.end_idx:
                    completed_beams.append((score / (len(tokens) ** 0.7), tokens))
                    continue

                curr_in = torch.tensor([[last_token]], device=device)
                curr_embed = self.decoder.embedding(curr_in)
                logits, next_h = self.decoder.forward_step(curr_embed, hidden)
                l_probs = torch.log_softmax(logits.squeeze(1), dim=-1)

                sub_probs, sub_indices = torch.topk(l_probs, beam_width, dim=-1)

                for k in range(beam_width):
                    cand_token = sub_indices[0, k].item()
                    cand_score = score + sub_probs[0, k].item()
                    new_candidates.append((cand_score, tokens + [cand_token], next_h))

            if not new_candidates:
                break

            # Sort and select top beam_width candidates
            new_candidates.sort(key=lambda x: x[0] / (len(x[1]) ** 0.7), reverse=True)
            beams = new_candidates[:beam_width]

            # If all candidates end with <end>, stop early
            if all(b[1][-1] == vocabulary.end_idx for b in beams):
                for score, tokens, _ in beams:
                    completed_beams.append((score / (len(tokens) ** 0.7), tokens))
                break

        # Pick best hypothesis
        if completed_beams:
            completed_beams.sort(key=lambda x: x[0], reverse=True)
            best_tokens = completed_beams[0][1]
        else:
            beams.sort(key=lambda x: x[0] / (len(x[1]) ** 0.7), reverse=True)
            best_tokens = beams[0][1]

        return vocabulary.decode(best_tokens, remove_special_tokens=True)
