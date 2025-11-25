import os
import cv2
import torch
import numpy as np
import streamlit as st
from diffusers import StableDiffusionPipeline
from PIL import Image

# Setup
st.set_page_config(page_title="Text to 3D", page_icon="🌀", layout="centered")
st.title("Text-to-3D Generator")
st.markdown("Generate a **2D image** from your prompt and simulate a **3D-style rotating effect**.")

os.makedirs("outputs", exist_ok=True)

# Load diffusion model (cached to prevent reloading)
@st.cache_resource
def load_model():
    pipe = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float32
    ).to("cpu")
    pipe.enable_attention_slicing()
    return pipe

pipe = load_model()

def create_perspective_rotation(image_path, out_path="outputs/fake3d.gif", frames=30):
    img = cv2.imread(image_path)
    h, w, _ = img.shape

    images = []
    max_shift = 30  # simulate 3D tilt

    for i in range(frames):
        shift = int(max_shift * np.sin(2 * np.pi * i / frames))  # horizontal movement
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        pts2 = np.float32([[shift, 0], [w - shift, 0], [0, h], [w, h]])
        matrix = cv2.getPerspectiveTransform(pts1, pts2)
        warped = cv2.warpPerspective(img, matrix, (w, h))
        images.append(Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)))

    images[0].save(out_path, save_all=True, append_images=images[1:], duration=80, loop=0)
    return out_path

# User UI
prompt = st.text_input("Enter your prompt:", "a futuristic wooden chair made of metal and glass")

if st.button("Generate 3D-Stylt image"):
    with st.spinner("Generating high-quality image (may take 1–2 mins)..."):
        image = pipe(prompt, num_inference_steps=20, height=512, width=512).images[0]
        img_path = f"outputs/generated_{prompt.replace(' ', '_').lower()}.png"
        image.save(img_path)

    with st.spinner("Simulating 3D rotation effect..."):
        gif_path = f"outputs/rotation_{prompt.replace(' ', '_').lower()}.gif"
        gif_path = create_perspective_rotation(img_path, gif_path)

    st.success("✔ Generated successfully!")
    st.image(gif_path, caption=f"Simulated 3D rotation for: {prompt}", use_container_width=True)

    with open(gif_path, "rb") as f:
        st.download_button("⬇ Download 3D Image (GIF)", f, file_name="fake3d_rotation.gif", mime="image/gif")
