"""Interactive prompt-based image editing using the unified EditPipeline."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from PIL import Image

from consistency_composites.config import Config
from consistency_composites.data_loading import load_image
from consistency_composites.editing import EditMode, EditPipeline


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactively edit an image with prompts")
    parser.add_argument("--image", type=Path, required=True, help="Input image to edit")
    parser.add_argument("--mask", type=Path, default=None, help="Optional mask for inpainting")
    parser.add_argument("--control-image", type=Path, default=None, help="Optional control image for ControlNet")
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "instruction", "inpaint", "controlnet"],
                        help="Edit mode (auto picks based on mask/control)")
    parser.add_argument("--steps", type=int, default=30, help="Number of diffusion steps")
    parser.add_argument("--guidance-scale", type=float, default=9.0, help="Classifier-free guidance scale")
    parser.add_argument("--image-guidance-scale", type=float, default=2.5, help="Image guidance scale (instruction mode)")
    parser.add_argument("--controlnet-scale", type=float, default=1.0, help="ControlNet conditioning scale")
    parser.add_argument("--negative-prompt", type=str,
                        default="deformed, text, watermark, extra limbs, lowres, blurry, change identity, alter proportions",
                        help="Negative prompt to avoid artifacts")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for reproducibility")
    parser.add_argument("--output-dir", type=Path, default=Path("results/interactive"), help="Where to save edited images")
    parser.add_argument("--prefix", type=str, default="edit", help="Filename prefix for saved outputs")
    return parser


def load_optional_image(path: Optional[Path]) -> Optional[Image.Image]:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return load_image(path)


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = Config()

    print(f"[interactive_edit] Loading image: {args.image}")
    image = load_image(args.image)
    mask_image = load_optional_image(args.mask)
    control_image = load_optional_image(args.control_image)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[interactive_edit] Init pipeline: mode={args.mode}, edit_model={cfg.edit_model_name}, "
        f"inpaint_model={cfg.inpaint_model_name}, controlnet={cfg.controlnet_name or 'None'}"
    )
    edit_pipe = EditPipeline(
        cfg.edit_model_name,
        cfg.inpaint_model_name,
        controlnet_name=cfg.controlnet_name,
        controlnet_base_model=cfg.controlnet_base_model,
        default_mode=args.mode,  # allow overriding default for the session
    )

    counter = 0
    while True:
        raw_prompt = input("Enter edit prompt (or 'q' to quit): ").strip()
        if raw_prompt.lower() in {"q", "quit", "exit"}:
            print("[interactive_edit] Exiting.")
            break
        if not raw_prompt:
            print("[interactive_edit] Empty prompt, try again.")
            continue

        mode_input = input(f"Mode [press Enter for {args.mode}]: ").strip()
        selected_mode: EditMode = mode_input if mode_input else args.mode  # type: ignore[assignment]

        print(
            f"[interactive_edit] Running edit #{counter} with mode={selected_mode}, steps={args.steps}, "
            f"guidance_scale={args.guidance_scale}"
        )
        edited = edit_pipe.edit_image(
            image=image,
            instruction=raw_prompt,
            mask=mask_image,
            control_image=control_image,
            mode=selected_mode,
            num_inference_steps=args.steps,
            image_guidance_scale=args.image_guidance_scale,
            guidance_scale=args.guidance_scale,
            controlnet_conditioning_scale=args.controlnet_scale,
            negative_prompt=args.negative_prompt,
            seed=args.seed,
        )

        save_path = out_dir / f"{args.prefix}_{counter:04d}.png"
        edited.save(save_path)
        print(f"[interactive_edit] Saved to {save_path}")
        counter += 1


if __name__ == "__main__":
    main()
