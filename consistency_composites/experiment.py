from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

from .config import Config
from .data_loading import list_images, load_image
from .editing import EditPipeline
from .edits import EDIT_PROMPTS, default_edit_orders
from .encoding import ClipAttributeEncoder, DummyEncoder
from .utils import ensure_dir


@dataclass
class EditRun:
    original_path: str
    is_cufs: bool
    order: List[str]
    step_images: List[str]
    final_image: str
    attributes_before: Dict[str, any]
    attributes_after: Dict[str, any]


@dataclass
class ExperimentResult:
    config: Dict[str, any]
    edit_runs: List[EditRun]


def run_edits_for_image(
    img_path: Path,
    is_cufs: bool,
    orders: List[List[str]],
    config: Config,
    edit_pipe: EditPipeline,
    encoder: ClipAttributeEncoder,
) -> List[EditRun]:
    image = load_image(img_path)
    attributes_before = encoder.extract_attributes(image)
    runs: List[EditRun] = []
    for order_idx, order in enumerate(orders):
        order_dir = config.results_root / ("cufs" if is_cufs else "generated") / img_path.stem / f"order_{order_idx:02d}"
        ensure_dir(order_dir)
        current = image
        step_paths: List[str] = []
        for step_idx, edit_key in enumerate(order):
            instruction = EDIT_PROMPTS[edit_key]
            edited = edit_pipe.edit_image(current, instruction, mode=config.default_edit_mode)
            step_path = order_dir / f"step_{step_idx:02d}_{edit_key}.png"
            if config.save_intermediates:
                edited.save(step_path)
                step_paths.append(str(step_path))
            current = edited
        final_path = order_dir / "final.png"
        current.save(final_path)
        attributes_after = encoder.extract_attributes(current)
        runs.append(
            EditRun(
                original_path=str(img_path),
                is_cufs=is_cufs,
                order=order,
                step_images=step_paths,
                final_image=str(final_path),
                attributes_before=attributes_before,
                attributes_after=attributes_after,
            )
        )
    return runs


def main_experiment(config: Optional[Config] = None, use_dummy_encoder: bool = False) -> ExperimentResult:
    cfg = config or Config()
    orders = cfg.edit_orders or default_edit_orders(cfg.num_orders_per_face)
    encoder = DummyEncoder() if use_dummy_encoder else ClipAttributeEncoder(cfg.face_encoder_name)
    edit_pipe = EditPipeline(
        cfg.edit_model_name,
        cfg.inpaint_model_name,
        controlnet_name=cfg.controlnet_name,
        controlnet_base_model=cfg.controlnet_base_model,
        default_mode=cfg.default_edit_mode,
    )

    cufs_paths = list_images(cfg.cufs_root)
    gen_paths = list_images(cfg.generated_root)
    if cfg.debug_limit:
        cufs_paths = cufs_paths[: cfg.debug_limit]
        gen_paths = gen_paths[: cfg.debug_limit]

    all_runs: List[EditRun] = []
    for p in cufs_paths:
        all_runs.extend(run_edits_for_image(p, True, orders, cfg, edit_pipe, encoder))
    for p in gen_paths:
        all_runs.extend(run_edits_for_image(p, False, orders, cfg, edit_pipe, encoder))

    return ExperimentResult(config=asdict(cfg), edit_runs=all_runs)
