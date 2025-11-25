import os
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

# Create output folder
os.makedirs("outputs/rotations", exist_ok=True)

print("🚀 Loading Stable Diffusion model on CPU (first time may take 1–2 minutes)...")

pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float32
).to("cpu")

pipe.enable_attention_slicing()
pipe.enable_vae_tiling()

print("\n✅ Model loaded successfully!")
prompt = input("Enter a text prompt for rotational 3D image: ")

# number of rotation angles
num_views = 4  # 8 = every 45 degrees
print(f"🎨 Generating {num_views} views for '{prompt}' ...")

for i in range(num_views):
    angle = i * (360 // num_views)
    view_prompt = f"{prompt}, viewed from {angle} degrees"
    print(f"🌀 Generating view {i+1}/{num_views} ({angle}°)...")
    image = pipe(view_prompt, num_inference_steps=20, height=384, width=384).images[0]
    image.save(f"outputs/rotations/view_{i:02d}.png")

print("\n✅ All views saved in outputs/rotations/")
print("🧩 Now creating rotating GIF...")

# Create rotational GIF
frames = [Image.open(f"outputs/rotations/view_{i:02d}.png") for i in range(num_views)]
frames[0].save(
    "outputs/rotations/rotation.gif",
    save_all=True,
    append_images=frames[1:],
    duration=300,
    loop=0
)
print("🎬 Done! Rotation GIF saved at: outputs/rotations/rotation.gif")
