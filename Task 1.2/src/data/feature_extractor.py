import os
from typing import Dict, List, Optional, Tuple
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from tqdm import tqdm


class ImageFeatureExtractor:
    """Pretrained CNN Feature Extractor (ResNet-50) using Transfer Learning."""

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        self.model = self._build_model()

    def _build_model(self) -> nn.Module:
        """Load pretrained ResNet-50 and remove final classification FC layer."""
        try:
            weights = models.ResNet50_Weights.DEFAULT
            model = models.resnet50(weights=weights)
        except Exception:
            model = models.resnet50(pretrained=True)

        # Replace classification layer with Identity to output 2048-dim feature vector
        model.fc = nn.Identity()
        model = model.to(self.device)
        model.eval()

        # Freeze all backbone parameters
        for param in model.parameters():
            param.requires_grad = False

        return model

    def preprocess_image(self, image_path_or_pil) -> torch.Tensor:
        """Load and transform image to tensor [1, 3, 224, 224]."""
        if isinstance(image_path_or_pil, str):
            image = Image.open(image_path_or_pil).convert("RGB")
        else:
            image = image_path_or_pil.convert("RGB")
        return self.transform(image).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def extract_single(self, image_path_or_pil) -> torch.Tensor:
        """Extract 2048-dim feature vector for a single image."""
        tensor = self.preprocess_image(image_path_or_pil)
        feature = self.model(tensor)
        return feature.squeeze(0).cpu()

    @torch.no_grad()
    def extract_batch(self, image_paths: List[str], batch_size: int = 64) -> Dict[str, torch.Tensor]:
        """Extract features for a list of image filepaths in batches."""
        features_dict: Dict[str, torch.Tensor] = {}

        for i in tqdm(range(0, len(image_paths), batch_size), desc="Extracting CNN Features"):
            batch_paths = image_paths[i : i + batch_size]
            batch_tensors = []
            valid_paths = []

            for path in batch_paths:
                if not os.path.exists(path):
                    continue
                try:
                    img = Image.open(path).convert("RGB")
                    tensor = self.transform(img)
                    batch_tensors.append(tensor)
                    valid_paths.append(os.path.basename(path))
                except Exception as e:
                    print(f"Warning: could not load image {path}: {e}")

            if batch_tensors:
                batch_tensor = torch.stack(batch_tensors).to(self.device)
                batch_feats = self.model(batch_tensor).cpu()
                for path_name, feat in zip(valid_paths, batch_feats):
                    features_dict[path_name] = feat

        return features_dict


def extract_and_cache_features(
    images_dir: str,
    cache_path: str,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
    force_recompute: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Extract or load cached ResNet-50 feature representations for all images.
    Returns dictionary: {image_filename: Tensor[2048]}.
    """
    if os.path.exists(cache_path) and not force_recompute:
        print(f"Loading cached image features from: {cache_path}")
        return torch.load(cache_path, map_location="cpu")

    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"Images directory not found at: {images_dir}")

    image_files = [
        os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(f"Extracting features for {len(image_files)} images using ResNet-50...")
    extractor = ImageFeatureExtractor(device=device)
    features_dict = extractor.extract_batch(image_files, batch_size=batch_size)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(features_dict, cache_path)
    print(f"Successfully cached {len(features_dict)} image features to: {cache_path}")
    return features_dict
