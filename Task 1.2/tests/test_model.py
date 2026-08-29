import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.preprocessor import Vocabulary
from src.models.captioner import ImageCaptioner
from src.models.decoder import DecoderRNN
from src.models.encoder import EncoderCNN


def test_encoder_forward():
    encoder = EncoderCNN(feature_dim=2048, embed_dim=256, dropout=0.1)
    x = torch.randn(4, 2048)
    out = encoder(x)
    assert out.shape == (4, 256)


def test_decoder_forward():
    vocab_size = 100
    decoder = DecoderRNN(
        embed_dim=256,
        hidden_dim=512,
        vocab_size=vocab_size,
        num_layers=1,
        dropout=0.1,
        decoder_type="lstm",
    )

    batch_size = 4
    seq_len = 15
    projected_feats = torch.randn(batch_size, 256)
    captions = torch.randint(0, vocab_size, (batch_size, seq_len))

    logits = decoder(projected_feats, captions)
    assert logits.shape == (batch_size, seq_len, vocab_size)


def test_captioner_greedy_and_beam():
    vocab = Vocabulary(min_freq=1)
    vocab.add_sentence("a brown dog is running in the grass")
    vocab.build_vocabulary()

    model = ImageCaptioner(
        feature_dim=2048,
        embed_dim=128,
        hidden_dim=256,
        vocab_size=len(vocab),
        num_layers=1,
        dropout=0.1,
        decoder_type="lstm",
    )

    dummy_feature = torch.randn(2048)

    greedy_cap = model.generate_greedy(dummy_feature, vocab, max_length=10)
    assert isinstance(greedy_cap, str)

    beam_cap = model.generate_beam_search(dummy_feature, vocab, beam_width=3, max_length=10)
    assert isinstance(beam_cap, str)
