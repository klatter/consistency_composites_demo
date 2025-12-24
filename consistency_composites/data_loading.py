from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from PIL import Image
from torchvision import transforms


def list_images(root: Path, exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> List[Path]:
    return sorted([p for p in root.rglob("*") if p.suffix.lower() in exts])


def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def image_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
