#!/usr/bin/env python
"""
Gradio UI for the Tongyi‑MAI Z-Image Turbo text‑to‑image model.

Requirements
------------
pip install torch diffusers[torch] gradio pillow

The script automatically picks the best device that your machine supports:
    * Apple Silicon (MPS)
    * CUDA GPU
    * CPU (fallback)

If you run on a platform that does **not** support `bfloat16` (e.g. older GPUs),
replace `torch_dtype=torch.bfloat16` with `torch.float16` or simply remove the argument.

Author: ChatGPT – 2025
"""

# ------------------------------------------------------------
# Imports & device handling
# ------------------------------------------------------------
import os
import sys
from typing import Optional

import torch
from diffusers import ZImagePipeline
import gradio as gr
from PIL import Image
import random
import string

def generate_random_string(length):
    # Combine desired character sets (e.g., letters and digits)
    characters = string.ascii_letters + string.digits
    # Use random.choices to pick 'length' characters with replacement
    random_string = ''.join(random.choices(characters, k=length))
    return random_string

def _detect_device() -> str:
    """Return the best available device string for torch."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"


DEVICE = _detect_device()
print(f"[INFO] Using device: {DEVICE}")

# ------------------------------------------------------------
# Load the model (once, at import time)
# ------------------------------------------------------------
try:
    pipe = ZImagePipeline.from_pretrained(
        "Tongyi-MAI/Z-Image-Turbo",
        torch_dtype=torch.bfloat16,          # change to float16 if you hit dtype errors
        low_cpu_mem_usage=False,
    )
except Exception as e:
    print("[ERROR] Failed to load the pipeline:", e)
    sys.exit(1)

pipe.to(DEVICE)


# ------------------------------------------------------------
# Generation function – this is what Gradio calls
# ------------------------------------------------------------
def generate_image(
    prompt: str,
    height: int = 1024,
    width: int = 1024,
    steps: int = 10,
    guidance_scale: float = 0.0,
    seed: Optional[float] = None,   # Gradio passes numbers as floats
) -> Image.Image:
    """
    Generate a single image from a text prompt using Z-Image Turbo.

    Parameters
    ----------
    prompt : str
        Text description of the desired picture.
    height / width : int
        Output resolution (must be multiples of 8 for most diffusion models).
    steps : int
        Number of denoising steps – fewer = faster, lower quality.
    guidance_scale : float
        Classifier‑free guidance weight. ``0`` disables guidance.
    seed : Optional[float]
        Random seed for reproducibility; if omitted a random seed is used.

    Returns
    -------
    PIL.Image.Image
        The generated image.
    """
    # -----------------------------------------------------------------
    # Prepare the torch generator (seed handling)
    # -----------------------------------------------------------------
    generator = torch.Generator(device=DEVICE)
    if seed is not None:
        # Gradio gives us a float; convert to int safely
        try:
            seed_int = int(seed)
        except Exception as exc:
            raise ValueError(f"Seed must be an integer, got {seed!r}") from exc
        generator.manual_seed(seed_int)

    # -----------------------------------------------------------------
    # Run the diffusion pipeline
    # -----------------------------------------------------------------
    output = pipe(
        prompt=prompt,
        height=height,
        width=width,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        callback_on_step_end=return_progress,
        generator=generator,
    )

    image: Image.Image = output.images[0]  # The pipeline returns a list of PIL images

    random_str = generate_random_string(10)

    image.save(f"folder/image_{random_str}.png")

    return image


def return_progress(pipe, step_index, timestep, callback_kwargs):
    print(step_index + 1)

    return callback_kwargs

defualtPrompt="""

a guy with handsome face, nice hair.
a guy in mech army suit in white color theme.
there's a energy core in chest of the armor.

full-body composition.

standing in front of camera.
the character is stretching both hands out left and right to the max with spread fingers apart widely

white background, sharp focus, cinematic lighting. full body composition. high detail. photo realistic. 

"""

# ------------------------------------------------------------
# Gradio UI definition
# ------------------------------------------------------------
with gr.Blocks(title="Z-Image Turbo Demo") as demo:
    gr.Markdown(
        """
        # 🎨 Z-Image Turbo (Tongyi-MAI) – Text‑to‑Image Demo
        
        This demo runs the **Z-Image Turbo** model from 🤗 Diffusers.  
        Adjust the parameters on the left, press **Generate**, and watch the image appear.
        """
    )

    with gr.Row():
        # -----------------------------------------------------------------
        # Left column – inputs
        # -----------------------------------------------------------------
        with gr.Column(scale=2):
            prompt_txt = gr.Textbox(
                label="Prompt",
                placeholder="e.g. \"apple orange banana\"",
                lines=10,
                value=defualtPrompt,
            )
            height_slider = gr.Slider(
                minimum=256,
                maximum=2048,
                step=64,
                label="Height (px)",
                value=768,
                info="Must be a multiple of 8 for best results.",
            )
            width_slider = gr.Slider(
                minimum=256,
                maximum=2048,
                step=64,
                label="Width (px)",
                value=768,
                info="Must be a multiple of 8 for best results.",
            )
            steps_slider = gr.Slider(
                minimum=1,
                maximum=50,
                step=1,
                label="Inference Steps",
                value=7,
                info="Lower = faster but lower fidelity.",
            )
            guidance_slider = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                step=0.01,
                label="Guidance Scale",
                value=0.0,
                info="0 disables classifier‑free guidance.",
            )
            seed_input = gr.Number(
                label="Seed (optional)",
                placeholder="Leave empty for a random seed",
                precision=0,
                value=None,
                interactive=True,
            )
            generate_btn = gr.Button("Generate", variant="primary")

        # -----------------------------------------------------------------
        # Right column – output image
        # -----------------------------------------------------------------
        with gr.Column(scale=3):
            result_img = gr.Image(
                label="Generated Image",
                type="pil",
                format="png",
                image_mode="RGBA",
                show_label=False,
                interactive=False,
            )

    # -----------------------------------------------------------------
    # Interaction wiring
    # -----------------------------------------------------------------
    generate_btn.click(
        fn=generate_image,
        inputs=[
            prompt_txt,
            height_slider,
            width_slider,
            steps_slider,
            guidance_slider,
            seed_input,
        ],
        outputs=[result_img],
    )


# ------------------------------------------------------------
# Launch the app
# ------------------------------------------------------------
if __name__ == "__main__":
    # `queue()` enables handling of multiple simultaneous requests.
    demo.queue().launch(
        server_name="0.0.0.0",   # listen on all interfaces (change to "127.0.0.1" if you prefer)
        server_port=7860,
        debug=True,             # set False for production
        share=False,           # uncomment to get a public URL via Gradio's tunneling service
    )
