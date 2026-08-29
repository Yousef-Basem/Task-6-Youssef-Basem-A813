import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset import Flickr8kDataset, collate_fn
from src.data.preprocessor import TextPreprocessor, Vocabulary


def test_vocabulary_mapping():
    vocab = Vocabulary(min_freq=2)
    vocab.add_sentence("a dog runs on the grass")
    vocab.add_sentence("a cat plays on the grass")
    vocab.build_vocabulary()

    assert vocab.pad_idx == 0
    assert vocab.start_idx == 1
    assert vocab.end_idx == 2
    assert vocab.unk_idx == 3

    assert "a" in vocab.word2idx
    assert "grass" in vocab.word2idx
    # "dog" appears only once, so min_freq=2 filters it out to <unk>
    assert "dog" not in vocab.word2idx


def test_numericalize_and_decode():
    vocab = Vocabulary(min_freq=1)
    vocab.add_sentence("two dogs playing in snow")
    vocab.build_vocabulary()

    sentence = "two dogs playing in snow"
    token_ids = vocab.numericalize(sentence, max_length=10)
    assert token_ids[0] == vocab.start_idx
    assert token_ids[-1] == vocab.pad_idx

    decoded = vocab.decode(token_ids)
    assert decoded == sentence


def test_text_cleaning():
    raw_text = "  A child in a pink dress is climbing up stairs, happily! 123  "
    cleaned = TextPreprocessor.clean_text(raw_text)
    assert cleaned == "a child in a pink dress is climbing up stairs happily 123"


def test_dataset_split_no_leakage():
    fake_captions = {f"img_{i}.jpg": [f"caption {j}" for j in range(5)] for i in range(100)}
    train_dict, val_dict, test_dict = TextPreprocessor.split_dataset(
        fake_captions,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
    )

    assert len(train_dict) == 80
    assert len(val_dict) == 10
    assert len(test_dict) == 10

    train_keys = set(train_dict.keys())
    val_keys = set(val_dict.keys())
    test_keys = set(test_dict.keys())

    # Verify zero overlap (no data leakage)
    assert len(train_keys.intersection(val_keys)) == 0
    assert len(train_keys.intersection(test_keys)) == 0
    assert len(val_keys.intersection(test_keys)) == 0


def test_collate_fn():
    vocab = Vocabulary(min_freq=1)
    vocab.add_sentence("a white dog")
    vocab.add_sentence("a black and white dog running fast")
    vocab.build_vocabulary()

    fake_features = {
        "img1.jpg": torch.randn(2048),
        "img2.jpg": torch.randn(2048),
    }
    fake_dict = {
        "img1.jpg": ["a white dog"],
        "img2.jpg": ["a black and white dog running fast"],
    }

    dataset = Flickr8kDataset(
        image_to_captions=fake_dict,
        features_dict=fake_features,
        vocabulary=vocab,
        max_seq_length=20,
    )

    batch = [dataset[0], dataset[1]]
    feats, padded_tokens, img_names, captions = collate_fn(batch, pad_idx=vocab.pad_idx)

    assert feats.shape == (2, 2048)
    assert padded_tokens.shape[0] == 2
    assert padded_tokens.dim() == 2
