"""Generate face images for the dataset using a Stable Diffusion text-to-image model."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch
from diffusers import StableDiffusionPipeline

from consistency_composites.config import Config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate faces with Stable Diffusion")
    parser.add_argument("--prompt", type=str, default="portrait drawing of a person, neutral expression",
                        help="Positive prompt to guide generation")
    parser.add_argument("--negative-prompt", type=str,
                        default="low quality, deformed, extra limbs, text, watermark, photorealistic",
                        help="Negative prompt to avoid artifacts")
    parser.add_argument("--model", type=str, default="runwayml/stable-diffusion-v1-5",
                        help="Hugging Face model id for text-to-image")
    parser.add_argument("--num-images", type=int, default=10,
                        help="Number of images to generate")
    parser.add_argument("--height", type=int, default=512, help="Output image height")
    parser.add_argument("--width", type=int, default=512, help="Output image width")
    parser.add_argument("--steps", type=int, default=30, help="Number of diffusion steps")
    parser.add_argument("--guidance-scale", type=float, default=7.5, help="Classifier-free guidance scale")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for reproducibility")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory to save images (defaults to Config.generated_root)")
    parser.add_argument("--prefix", type=str, default="gen_face",
                        help="Filename prefix for saved images")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Batch size for generation (duplicates prompt per batch)")
    return parser


def load_pipeline(model_id: str, device: torch.device, torch_dtype: torch.dtype) -> StableDiffusionPipeline:
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    if device.type == "cuda":
        pipe.enable_attention_slicing()
    return pipe


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = Config()

    out_dir: Path = args.output_dir or cfg.generated_root
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[generate_faces] Starting generation: num_images={args.num_images}, model={args.model}, "
        f"prompt='{args.prompt}', output_dir={out_dir}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"[generate_faces] Loading pipeline on {device} with dtype={torch_dtype}")
    pipe = load_pipeline(args.model, device, torch_dtype)

    generator: Optional[torch.Generator] = None
    if args.seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed)
        print(f"[generate_faces] Using seed {args.seed}")

    remaining = args.num_images
    batch_idx = 0
    while remaining > 0:
        current_batch = min(args.batch_size, remaining)
        prompts = [args.prompt] * current_batch
        negative_prompts = [args.negative_prompt] * current_batch
        print(f"[generate_faces] Batch {batch_idx}: generating {current_batch} (remaining after batch: {remaining - current_batch})")
        result = pipe(
            prompt=prompts,
            negative_prompt=negative_prompts,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        )
        for i, img in enumerate(result.images):
            global_idx = args.num_images - remaining + i
            img_path = out_dir / f"{args.prefix}_{global_idx:05d}.png"
            img.save(img_path)
        print(f"[generate_faces] Saved batch {batch_idx} images to {out_dir}")
        remaining -= current_batch
        batch_idx += 1

    print(f"[generate_faces] Done. Saved {args.num_images} images to {out_dir}")


if __name__ == "__main__":
    main()
