from typing import Dict, List, Optional, Tuple, Union
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from .preprocessor import Vocabulary


class Flickr8kDataset(Dataset):
    """
    PyTorch Dataset for Flickr8k with cached CNN features and tokenized captions.
    """

    def __init__(
        self,
        image_to_captions: Dict[str, List[str]],
        features_dict: Dict[str, torch.Tensor],
        vocabulary: Vocabulary,
        max_seq_length: int = 35,
        is_train: bool = True,
    ):
        self.vocabulary = vocabulary
        self.max_seq_length = max_seq_length
        self.is_train = is_train
        self.features_dict = features_dict
        self.samples: List[Tuple[str, str]] = []
        self.image_references: Dict[str, List[str]] = {}

        for img_name, captions in image_to_captions.items():
            if img_name in features_dict:
                self.image_references[img_name] = captions
                for caption in captions:
                    self.samples.append((img_name, caption))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        img_name, caption = self.samples[idx]
        feature = self.features_dict[img_name]

        # Convert caption text to token IDs
        token_ids = self.vocabulary.numericalize(caption, max_length=self.max_seq_length)
        tokens_tensor = torch.tensor(token_ids, dtype=torch.long)

        return feature, tokens_tensor, img_name, caption


class Flickr8kEvalDataset(Dataset):
    """
    Evaluation Dataset yielding unique images with all their reference captions.
    """

    def __init__(
        self,
        image_to_captions: Dict[str, List[str]],
        features_dict: Dict[str, torch.Tensor],
    ):
        self.samples = [
            (img_name, captions)
            for img_name, captions in image_to_captions.items()
            if img_name in features_dict
        ]
        self.features_dict = features_dict

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, List[str]]:
        img_name, captions = self.samples[idx]
        feature = self.features_dict[img_name]
        return feature, img_name, captions


def collate_fn(batch, pad_idx: int = 0):
    """
    Collate function to batch features and pad caption sequences.
    """
    features, tokens_list, img_names, captions = zip(*batch)
    features_tensor = torch.stack(features, dim=0)

    # Pad tokens to batch maximum length
    padded_tokens = pad_sequence(tokens_list, batch_first=True, padding_value=pad_idx)

    return features_tensor, padded_tokens, list(img_names), list(captions)


def create_data_loaders(
    train_dict: Dict[str, List[str]],
    val_dict: Dict[str, List[str]],
    test_dict: Dict[str, List[str]],
    features_dict: Dict[str, torch.Tensor],
    vocabulary: Vocabulary,
    batch_size: int = 64,
    max_seq_length: int = 35,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Flickr8kEvalDataset]:
    """
    Create PyTorch DataLoaders for train, validation, and test splits.
    """
    train_dataset = Flickr8kDataset(
        image_to_captions=train_dict,
        features_dict=features_dict,
        vocabulary=vocabulary,
        max_seq_length=max_seq_length,
        is_train=True,
    )

    val_dataset = Flickr8kDataset(
        image_to_captions=val_dict,
        features_dict=features_dict,
        vocabulary=vocabulary,
        max_seq_length=max_seq_length,
        is_train=False,
    )

    test_dataset = Flickr8kDataset(
        image_to_captions=test_dict,
        features_dict=features_dict,
        vocabulary=vocabulary,
        max_seq_length=max_seq_length,
        is_train=False,
    )

    test_eval_dataset = Flickr8kEvalDataset(
        image_to_captions=test_dict,
        features_dict=features_dict,
    )

    pad_idx = vocabulary.pad_idx

    from ..utils.helpers import get_device
    device = get_device()
    use_pin = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_idx=pad_idx),
        num_workers=num_workers,
        pin_memory=use_pin,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_idx=pad_idx),
        num_workers=num_workers,
        pin_memory=use_pin,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, pad_idx=pad_idx),
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader, test_eval_dataset
