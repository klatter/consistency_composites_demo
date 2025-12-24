from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from PIL import Image
from torchvision import transforms

try:
    import lpips  # type: ignore

    _lpips_available = True
except ImportError:
    _lpips_available = False


def mse(img_a: torch.Tensor, img_b: torch.Tensor) -> float:
    return torch.mean((img_a - img_b) ** 2).item()


def _to_tensor(image: Image.Image, image_size: int) -> torch.Tensor:
    tfm = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])
    return tfm(image).unsqueeze(0)


def lpips_distance(img_a: Image.Image, img_b: Image.Image, image_size: int = 512) -> Optional[float]:
    if not _lpips_available:
        return None
    lpips_fn = lpips.LPIPS(net="vgg")
    t1 = _to_tensor(img_a, image_size) * 2 - 1
    t2 = _to_tensor(img_b, image_size) * 2 - 1
    with torch.no_grad():
        val = lpips_fn(t1, t2).mean().item()
    return float(val)


def attribute_consistency(attr_before: Dict[str, Any], attr_after: Dict[str, Any]) -> Dict[str, float]:
    def eq(key: str) -> float:
        return float(attr_before.get(key) == attr_after.get(key))

    return {
        "gender_consistent": eq("gender_pred"),
        "hair_consistent": eq("hair_pred"),
        "glasses_consistent": eq("glasses_pred"),
    }
