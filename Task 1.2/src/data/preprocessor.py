import collections
import json
import os
import re
from typing import Dict, List, Optional, Set, Tuple


class Vocabulary:
    """Vocabulary manager mapping tokens to integer indices and vice-versa."""

    PAD_TOKEN = "<pad>"
    START_TOKEN = "<start>"
    END_TOKEN = "<end>"
    UNK_TOKEN = "<unk>"

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.word_counts: collections.Counter = collections.Counter()
        self._initialize_special_tokens()

    def _initialize_special_tokens(self) -> None:
        """Initialize reserved special tokens."""
        special_tokens = [self.PAD_TOKEN, self.START_TOKEN, self.END_TOKEN, self.UNK_TOKEN]
        for idx, token in enumerate(special_tokens):
            self.word2idx[token] = idx
            self.idx2word[idx] = token

    @property
    def pad_idx(self) -> int:
        return self.word2idx[self.PAD_TOKEN]

    @property
    def start_idx(self) -> int:
        return self.word2idx[self.START_TOKEN]

    @property
    def end_idx(self) -> int:
        return self.word2idx[self.END_TOKEN]

    @property
    def unk_idx(self) -> int:
        return self.word2idx[self.UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.word2idx)

    def add_sentence(self, sentence: str) -> None:
        """Update token frequencies with tokens from a tokenized sentence."""
        tokens = sentence.strip().split()
        self.word_counts.update(tokens)

    def build_vocabulary(self) -> None:
        """Construct vocabulary from words meeting the minimum frequency threshold."""
        for word, count in self.word_counts.items():
            if count >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def numericalize(self, text: str, max_length: Optional[int] = None) -> List[int]:
        """Convert a sentence into a sequence of token IDs flanked by start and end tokens."""
        tokens = text.strip().split()
        token_ids = [self.start_idx]
        for token in tokens:
            token_ids.append(self.word2idx.get(token, self.unk_idx))
        token_ids.append(self.end_idx)

        if max_length is not None:
            if len(token_ids) > max_length:
                token_ids = token_ids[: max_length - 1] + [self.end_idx]
            else:
                token_ids = token_ids + [self.pad_idx] * (max_length - len(token_ids))

        return token_ids

    def decode(self, token_ids: List[int], remove_special_tokens: bool = True) -> str:
        """Convert a list of token IDs back into a human-readable string."""
        words = []
        for idx in token_ids:
            word = self.idx2word.get(int(idx), self.UNK_TOKEN)
            if remove_special_tokens:
                if word == self.END_TOKEN:
                    break
                if word in [self.PAD_TOKEN, self.START_TOKEN]:
                    continue
            words.append(word)
        return " ".join(words)

    def save(self, filepath: str) -> None:
        """Save vocabulary to a JSON file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            "min_freq": self.min_freq,
            "word2idx": self.word2idx,
            "idx2word": {str(k): v for k, v in self.idx2word.items()},
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str) -> "Vocabulary":
        """Load vocabulary from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = cls(min_freq=data["min_freq"])
        vocab.word2idx = data["word2idx"]
        vocab.idx2word = {int(k): v for k, v in data["idx2word"].items()}
        return vocab


class TextPreprocessor:
    """Handles text cleaning, dataset parsing, and train/val/test splitting."""

    @staticmethod
    def clean_text(text: str) -> str:
        """Clean caption text: lowercase, remove punctuation, strip extra whitespace."""
        text = text.lower().strip()
        # Remove punctuation while keeping alphanumerics and spaces
        text = re.sub(r"[^\w\s]", "", text)
        # Collapse multiple spaces
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @classmethod
    def parse_captions(cls, captions_path: str) -> Dict[str, List[str]]:
        """
        Parse Flickr8k captions file into mapping: {image_name: [caption_1, ..., caption_5]}.
        Handles both CSV (image,caption) and space/tab delimited formats.
        """
        if not os.path.exists(captions_path):
            raise FileNotFoundError(f"Captions file not found at: {captions_path}")

        image_to_captions: Dict[str, List[str]] = collections.defaultdict(list)

        with open(captions_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()

        # Check if first line is header
        start_idx = 0
        if lines and ("image" in lines[0].lower() or "caption" in lines[0].lower()):
            start_idx = 1

        for line in lines[start_idx:]:
            line = line.strip()
            if not line:
                continue

            # Check comma-separated
            if "," in line:
                parts = line.split(",", 1)
                img_name = parts[0].strip()
                caption = parts[1].strip() if len(parts) > 1 else ""
            elif "\t" in line:
                parts = line.split("\t", 1)
                img_name = parts[0].split("#")[0].strip()
                caption = parts[1].strip() if len(parts) > 1 else ""
            else:
                parts = line.split(" ", 1)
                img_name = parts[0].split("#")[0].strip()
                caption = parts[1].strip() if len(parts) > 1 else ""

            # Standardize image filename extension
            if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                img_name = img_name + ".jpg"

            cleaned_caption = cls.clean_text(caption)
            if cleaned_caption:
                image_to_captions[img_name].append(cleaned_caption)

        return dict(image_to_captions)

    @classmethod
    def split_dataset(
        cls,
        image_to_captions: Dict[str, List[str]],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
    ) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, List[str]]]:
        """
        Split image dataset into train, val, and test subsets by image ID
        to ensure zero data leakage across reference captions.
        """
        import random

        image_ids = sorted(list(image_to_captions.keys()))
        rng = random.Random(seed)
        rng.shuffle(image_ids)

        total = len(image_ids)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)

        train_ids = set(image_ids[:train_end])
        val_ids = set(image_ids[train_end:val_end])
        test_ids = set(image_ids[val_end:])

        train_dict = {k: image_to_captions[k] for k in train_ids}
        val_dict = {k: image_to_captions[k] for k in val_ids}
        test_dict = {k: image_to_captions[k] for k in test_ids}

        return train_dict, val_dict, test_dict

    @classmethod
    def build_vocabulary_from_train(
        cls,
        train_dict: Dict[str, List[str]],
        min_freq: int = 2,
    ) -> Vocabulary:
        """Build vocabulary strictly from training set captions."""
        vocab = Vocabulary(min_freq=min_freq)
        for captions in train_dict.values():
            for cap in captions:
                vocab.add_sentence(cap)
        vocab.build_vocabulary()
        return vocab
