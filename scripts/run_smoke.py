from __future__ import annotations

from pathlib import Path
from typing import List

from PIL import Image

from consistency_composites.config import Config
from consistency_composites.data_loading import list_images
from consistency_composites.edits import default_edit_orders
from consistency_composites.encoding import DummyEncoder
from consistency_composites.experiment import run_edits_for_image
from consistency_composites.analysis import results_to_dataframe
from consistency_composites.utils import save_json


class DummyEditPipeline:
    """Simple edit pipeline that returns the input image unchanged (fast smoke test)."""

    def edit_image(self, image: Image.Image, instruction: str, **kwargs) -> Image.Image:
        return image.copy()


def main() -> None:
    # Configure a small run: 2 CUFS + 2 generated images -> 4 images total
    cfg = Config(num_cufs=2, num_generated=2, num_orders_per_face=1, debug_limit=2, save_intermediates=False)
    orders = cfg.edit_orders or default_edit_orders(cfg.num_orders_per_face)
    print("[run_smoke] Starting smoke test with", len(orders), "order(s) per image")

    encoder = DummyEncoder()
    edit_pipe = DummyEditPipeline()

    cufs_paths = list_images(cfg.cufs_root)[: cfg.debug_limit]
    gen_paths = list_images(cfg.generated_root)[: cfg.debug_limit]
    print(f"[run_smoke] Found {len(cufs_paths)} CUFS and {len(gen_paths)} generated images")

    all_runs = []
    for p in cufs_paths:
        all_runs.extend(run_edits_for_image(p, True, orders, cfg, edit_pipe, encoder))
        print(f"[run_smoke] Processed CUFS image {p.name}")
    for p in gen_paths:
        all_runs.extend(run_edits_for_image(p, False, orders, cfg, edit_pipe, encoder))
        print(f"[run_smoke] Processed generated image {p.name}")

    result = {"config": {}, "edit_runs": [r.__dict__ for r in all_runs]}
    out_json = Path("results/edit_results_smoke.json")
    save_json(result, out_json)

    # also save CSV
    df = results_to_dataframe(type("R", (), {"edit_runs": all_runs}))
    df.to_csv(Path("results/edit_results_smoke.csv"), index=False)

    print(f"[run_smoke] Complete — processed {len(all_runs)} runs. Saved to {out_json}")


if __name__ == "__main__":
    main()
