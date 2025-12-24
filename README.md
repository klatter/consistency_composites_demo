# Consistency Composites

Evaluate how well different diffusion-based editors preserve and modify facial composites. The pipeline compares CUFS sketches against AI-generated faces using CLIP-based attributes and three editing modes:

- InstructPix2Pix (instruction-guided, image-to-image)
- Stable Diffusion Inpainting (prompt + mask)
- ControlNet (sketch/control guidance + prompt)

## Environment setup

Create/activate your environment (example with conda) and install deps:

```bash
conda activate genai  # or your env name
pip install -r requirements.txt
```

## Data layout

- Place CUFS sketches under `data/CUFS/cropped_sketches` (default expected).
- Place generated faces under `data/generated_faces`.
- Outputs are written under `results/` (JSON/CSV plus intermediate images when enabled).

## Generate faces (optional)

Create a small set of generated faces before running the experiment:

```bash
conda activate genai
python -m scripts.generate_faces --num-images 20 --prompt "portrait drawing of a person, neutral expression" --output-dir data/generated_faces
```

Key flags:
- `--prompt` / `--negative-prompt`: text guidance (defaults favor a drawn/non-photorealistic look).
- `--model`: Stable Diffusion text-to-image model id (default `runwayml/stable-diffusion-v1-5`).
- `--num-images`, `--batch-size`, `--steps`, `--guidance-scale`, `--seed`: generation controls.
- `--output-dir`: where PNGs are written (defaults to `Config.generated_root`).

## Run the experiment

```bash
conda activate genai
python -m scripts.run_experiment
```

What happens:
- Loads CUFS and generated images.
- Builds edit orders (randomized by `default_edit_orders` or supplied via `Config.edit_orders`).
- Runs edits per image using the configured edit mode (instruction, inpaint with mask, or ControlNet with control image), saving intermediates if requested.
- Encodes attributes with CLIP before/after edits and stores results at `results/edit_results.json` and `results/edit_results.csv`.

How many runs:

$$(\text{runs})=(\min(\text{num\_cufs},\text{debug\_limit})+\min(\text{num\_generated},\text{debug\_limit}))\times\text{num\_orders\_per\_face}.$$

## Analyze results

```bash
conda activate genai
python -m scripts.analyze_results
```

- Loads saved JSON/CSV results, converts to a DataFrame, computes consistency metrics (gender, hair, glasses), and prints summaries. Use the notebook for plotting.

## Notebook

```bash
conda activate genai
jupyter notebook notebooks/consistency_composites.ipynb
```

## Interactive prompt testing

Try edits manually on a single image (supports instruction, inpaint with mask, and ControlNet when provided):

```bash
conda activate genai
python -m scripts.interactive_edit --image path/to/input.png --mode auto \
	--mask optional_mask.png --control-image optional_control.png
```

You’ll be prompted for a text instruction each iteration; outputs save to `results/interactive/` by default.

## Configuration

Main options live in `consistency_composites/config.py` (or `results/config.json` if present):
- `cufs_root`, `generated_root`, `results_root`: data and output locations.
- `num_cufs`, `num_generated`, `num_orders_per_face`: workload sizing; `debug_limit` caps per-dataset counts for quick runs.
- `edit_orders`: optional explicit edit sequences; otherwise `default_edit_orders` shuffles the five edits.
- Model knobs: `edit_model_name` (InstructPix2Pix), `inpaint_model_name`, `controlnet_name`, `controlnet_base_model`, `default_edit_mode`.
- Storage: `save_intermediates` toggles per-step PNG outputs.

Edit-time parameters are passed in `consistency_composites/editing.py` when calling `edit_image`:
- `num_inference_steps`, `guidance_scale`, `image_guidance_scale` (instruction), `controlnet_conditioning_scale` (ControlNet), `negative_prompt`, `seed`.

## Prompting for sketches

Prompts in `consistency_composites/edits.py` explicitly say to preserve sketch lines, stroke quality, proportions, and identity, and to avoid photorealistic conversion. Use masks (inpaint) or control images (ControlNet) when you need stricter structure preservation.

## Tips

- Prefer higher `image_guidance_scale` (instruction mode) or moderate `controlnet_conditioning_scale` (ControlNet) to better follow the sketch.
- Provide masks for localized edits; keep them tight to the region.
- Set `seed` for reproducibility when comparing runs.

