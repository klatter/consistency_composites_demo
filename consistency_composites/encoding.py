from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


GENDER_LABELS = ["a photo of a woman", "a photo of a man"]
HAIR_LABELS = [
    "a person with short hair",
    "a person with medium-length hair",
    "a person with long hair",
]
GLASSES_LABELS = ["a person with glasses", "a person without glasses"]


@dataclass
class ClipAttributeEncoder:
    model_name: str

    def __post_init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_name)

    def get_embedding(self, image: Image.Image) -> torch.Tensor:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feats = self.model.get_image_features(**inputs)
        return F.normalize(feats, dim=-1)

    def clip_zero_shot_scores(self, image: Image.Image, text_labels: List[str]) -> torch.Tensor:
        inputs = self.processor(text=text_labels, images=image, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
            probs = out.logits_per_image.softmax(-1)
        return probs[0]

    def extract_attributes(self, image: Image.Image) -> Dict[str, Any]:
        gender_probs = self.clip_zero_shot_scores(image, GENDER_LABELS)
        hair_probs = self.clip_zero_shot_scores(image, HAIR_LABELS)
        glasses_probs = self.clip_zero_shot_scores(image, GLASSES_LABELS)
        gender_idx = int(gender_probs.argmax().item())
        hair_idx = int(hair_probs.argmax().item())
        glasses_idx = int(glasses_probs.argmax().item())
        return {
            "gender_pred": GENDER_LABELS[gender_idx],
            "gender_probs": gender_probs.cpu().tolist(),
            "hair_pred": HAIR_LABELS[hair_idx],
            "hair_probs": hair_probs.cpu().tolist(),
            "glasses_pred": GLASSES_LABELS[glasses_idx],
            "glasses_probs": glasses_probs.cpu().tolist(),
        }


def cosine_similarity(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
    return F.cosine_similarity(emb1, emb2).mean().item()


class DummyEncoder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_embedding(self, image: Image.Image) -> torch.Tensor:  # type: ignore[override]
        vec = torch.randn(1, self.dim, device=self.device)
        return F.normalize(vec, dim=-1)

    def extract_attributes(self, image: Image.Image) -> Dict[str, Any]:  # type: ignore[override]
        return {
            "gender_pred": "dummy",
            "gender_probs": [0.5, 0.5],
            "hair_pred": "dummy",
            "hair_probs": [0.34, 0.33, 0.33],
            "glasses_pred": "dummy",
            "glasses_probs": [0.5, 0.5],
        }
