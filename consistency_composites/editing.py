from __future__ import annotations

"""Editing pipelines for instruction, inpainting, and ControlNet workflows."""

from typing import Literal, Optional

import torch
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionInstructPix2PixPipeline,
)
from PIL import Image


EditMode = Literal["instruction", "inpaint", "controlnet", "auto"]


class EditPipeline:
    """Lazy-loaded, multi-mode editing wrapper for diffusers models.

    This class consolidates three editing approaches:
    - InstructPix2Pix (instruction-driven image-to-image edits)
    - Stable Diffusion Inpainting (masked edits)
    - ControlNet-guided edits (structure-preserving via control images)

    Pipes are loaded on first use to reduce startup cost. `mode="auto"`
    picks ControlNet if a control image is provided, otherwise Inpainting
    when a mask is supplied, and falls back to instruction mode.
    """
    def __init__(
        self,
        instruct_model_name: str,
        inpaint_model_name: str,
        controlnet_name: Optional[str] = None,
        controlnet_base_model: Optional[str] = None,
        default_mode: EditMode = "instruction",
    ):
        """Initialize pipeline handles without loading weights immediately."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.instruct_model_name = instruct_model_name
        self.inpaint_model_name = inpaint_model_name
        self.controlnet_name = controlnet_name
        self.controlnet_base_model = controlnet_base_model or "runwayml/stable-diffusion-v1-5"
        self.default_mode = default_mode
        self._instruct_pipe: Optional[StableDiffusionInstructPix2PixPipeline] = None
        self._inpaint_pipe: Optional[StableDiffusionInpaintPipeline] = None
        self._controlnet_pipe: Optional[StableDiffusionControlNetPipeline] = None

    def _resolve_mode(self, mode: Optional[EditMode], mask: Optional[Image.Image], control_image: Optional[Image.Image]) -> EditMode:
        """Choose an edit mode based on requested mode and provided inputs."""
        requested = mode or self.default_mode
        if requested == "auto":
            if control_image is not None and self.controlnet_name:
                return "controlnet"
            if mask is not None:
                return "inpaint"
            return "instruction"
        return requested

    def _get_generator(self, seed: Optional[int]) -> Optional[torch.Generator]:
        """Create a reproducible generator when a seed is provided."""
        if seed is None:
            return None
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        return generator

    def _ensure_instruct_pipe(self) -> StableDiffusionInstructPix2PixPipeline:
        """Load the InstructPix2Pix pipeline on first use."""
        if self._instruct_pipe is None:
            self._instruct_pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                self.instruct_model_name,
                torch_dtype=self.torch_dtype,
                safety_checker=None,
                requires_safety_checker=False,
            ).to(self.device)
        return self._instruct_pipe

    def _ensure_inpaint_pipe(self) -> StableDiffusionInpaintPipeline:
        """Load the inpainting pipeline on first use."""
        if self._inpaint_pipe is None:
            self._inpaint_pipe = StableDiffusionInpaintPipeline.from_pretrained(
                self.inpaint_model_name,
                torch_dtype=self.torch_dtype,
                safety_checker=None,
                requires_safety_checker=False,
            ).to(self.device)
        return self._inpaint_pipe

    def _ensure_controlnet_pipe(self) -> StableDiffusionControlNetPipeline:
        """Load the ControlNet pipeline on first use; requires controlnet_name."""
        if self.controlnet_name is None:
            raise ValueError("controlnet_name must be set to use ControlNet edits.")
        if self._controlnet_pipe is None:
            controlnet = ControlNetModel.from_pretrained(self.controlnet_name, torch_dtype=self.torch_dtype)
            self._controlnet_pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.controlnet_base_model,
                controlnet=controlnet,
                torch_dtype=self.torch_dtype,
                safety_checker=None,
                requires_safety_checker=False,
            ).to(self.device)
        return self._controlnet_pipe

    def edit_image(
        self,
        image: Image.Image,
        instruction: str,
        mask: Optional[Image.Image] = None,
        control_image: Optional[Image.Image] = None,
        mode: Optional[EditMode] = None,
        num_inference_steps: int = 30,
        image_guidance_scale: float = 1.8,
        guidance_scale: float = 9.0,
        controlnet_conditioning_scale: float = 1.0,
        negative_prompt: Optional[str] = "deformed, text, watermark, extra limbs, lowres, blurry",
        seed: Optional[int] = None,
    ) -> Image.Image:
        """Run a single edit using the requested pipeline and settings.

        Args:
            image: Input image to edit.
            instruction: Text prompt guiding the edit.
            mask: Binary/soft mask for inpainting edits.
            control_image: Control signal (e.g., sketch) for ControlNet.
            mode: Explicit edit mode or "auto" to infer from inputs.
            num_inference_steps: Diffusion steps to run.
            image_guidance_scale: Strength of image guidance (instruction mode).
            guidance_scale: Classifier-free guidance scale.
            controlnet_conditioning_scale: Control strength for ControlNet.
            negative_prompt: Text to discourage unwanted artifacts.
            seed: Optional RNG seed for reproducibility.
        """
        selected_mode = self._resolve_mode(mode, mask, control_image)
        generator = self._get_generator(seed)

        if selected_mode == "instruction":
            pipe = self._ensure_instruct_pipe()
            result = pipe(
                prompt=instruction,
                negative_prompt=negative_prompt,
                image=image,
                num_inference_steps=num_inference_steps,
                image_guidance_scale=image_guidance_scale,
                guidance_scale=guidance_scale,
                generator=generator,
            )
            return result.images[0]

        if selected_mode == "inpaint":
            if mask is None:
                raise ValueError("mask is required for inpainting mode.")
            pipe = self._ensure_inpaint_pipe()
            mask_image = mask.convert("RGB").resize(image.size)
            result = pipe(
                prompt=instruction,
                negative_prompt=negative_prompt,
                image=image,
                mask_image=mask_image,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )
            return result.images[0]

        if selected_mode == "controlnet":
            if control_image is None:
                raise ValueError("control_image is required for ControlNet mode.")
            pipe = self._ensure_controlnet_pipe()
            control_resized = control_image.resize(image.size)
            result = pipe(
                prompt=instruction,
                negative_prompt=negative_prompt,
                image=image,
                control_image=control_resized,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
                generator=generator,
            )
            return result.images[0]

        raise ValueError(f"Unsupported edit mode: {selected_mode}")
