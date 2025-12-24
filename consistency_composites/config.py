from __future__ import annotations

"""Experiment configuration helpers."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Config:
    """All tunable settings for the edit and evaluation pipeline."""

    cufs_root: Path = Path("data/CUFS/cropped_sketches")
    generated_root: Path = Path("data/generated_faces")
    results_root: Path = Path("results")
    num_cufs: int = 2
    num_generated: int = 2
    num_orders_per_face: int = 2
    edit_orders: Optional[List[List[str]]] = None
    face_encoder_name: str = "openai/clip-vit-base-patch32"
    edit_model_name: str = "timbrooks/instruct-pix2pix"
    inpaint_model_name: str = "stabilityai/stable-diffusion-2-inpainting"
    controlnet_name: Optional[str] = None
    controlnet_base_model: str = "runwayml/stable-diffusion-v1-5"
    default_edit_mode: str = "instruction"
    image_size: int = 512
    debug_limit: Optional[int] = 4
    save_intermediates: bool = True


def save_config(config: Config, path: Path) -> None:
    """Persist a config to disk as JSON, creating parent dirs if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2, default=str)


def load_config(path: Path) -> Config:
    """Load a config from JSON and coerce path-like fields back to Path."""
    with open(path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)
    data["cufs_root"] = Path(data["cufs_root"])
    data["generated_root"] = Path(data["generated_root"])
    data["results_root"] = Path(data["results_root"])
    return Config(**data)
